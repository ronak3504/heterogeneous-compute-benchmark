#!/usr/bin/env python3
"""Local web server for the benchmark inspector. Standard library only.

GET  /                 the single-page UI
GET  /api/config       whether runs may be started from the page
GET  /api/runs         summaries of saved runs, newest first
GET  /api/runs/<id>    one full JSON report
POST /api/run          start a bounded quick benchmark (only with --allow-run)
"""

import argparse
import json
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_ID = re.compile(r"run_[0-9]{8}_[0-9]{6}_[0-9]{3}")
DEVICES = ("default", "cpu", "gpu")
WORKLOADS = ("all", "matmul", "conv1d", "conv2d", "reduction")
MAX_BODY = 4096


class BadRequest(ValueError):
    pass


def build_command(binary, results, body):
    """Validate a run request and turn it into an argument list (no shell)."""
    if not isinstance(body, dict) or set(body) - {"device", "workload", "reps"}:
        raise BadRequest("expected an object with device, workload and reps")
    device = body.get("device", "default")
    workload = body.get("workload", "all")
    reps = body.get("reps", 3)
    if device not in DEVICES:
        raise BadRequest("device must be one of " + ", ".join(DEVICES))
    if workload not in WORKLOADS:
        raise BadRequest("workload must be one of " + ", ".join(WORKLOADS))
    if type(reps) is not int or not 1 <= reps <= 10:
        raise BadRequest("reps must be an integer from 1 to 10")
    return [str(binary), "--quick", "--device", device, "--workload", workload,
            "--reps", str(reps), "--kernels", str(ROOT / "kernels"), "--out", str(results)]


def load_runs(results):
    """Summaries of readable reports; damaged files are skipped."""
    runs = []
    for path in sorted(results.glob("run_*.json"), reverse=True):
        if not RUN_ID.fullmatch(path.stem):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            runs.append({
                "id": path.stem,
                "timestamp": data["timestamp"],
                "device": data["device"]["name"],
                "workloads": list(dict.fromkeys(r["workload"] for r in data["results"])),
                "points": len(data["results"]),
                "all_passed": data["all_passed"],
            })
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return runs


class Handler(BaseHTTPRequestHandler):
    server_version = "hcbench"
    timeout = 30

    def reply(self, status, body, content_type="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "connect-src 'self'; img-src data:; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def host_allowed(self):
        """Reject foreign Host headers so DNS rebinding cannot reach the API."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        return host in ("localhost", "127.0.0.1")

    def do_GET(self):
        if not self.host_allowed():
            return self.reply(403, {"error": "unexpected Host header"})
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            page = (ROOT / "web" / "index.html").read_bytes()
            return self.reply(200, page, "text/html; charset=utf-8")
        if path == "/api/config":
            return self.reply(200, {"allow_run": self.server.allow_run,
                                    "devices": DEVICES, "workloads": WORKLOADS})
        if path == "/api/runs":
            return self.reply(200, load_runs(self.server.results))
        if path.startswith("/api/runs/"):
            run_id = path[len("/api/runs/"):]
            if RUN_ID.fullmatch(run_id):
                try:
                    return self.reply(200, (self.server.results / (run_id + ".json")).read_bytes())
                except OSError:
                    pass
            return self.reply(404, {"error": "no such run"})
        return self.reply(404, {"error": "not found"})

    def do_POST(self):
        # The body may be left unread on early errors, so never reuse the connection.
        self.close_connection = True
        if not self.host_allowed():
            return self.reply(403, {"error": "unexpected Host header"})
        if self.path != "/api/run":
            return self.reply(404, {"error": "not found"})
        if not self.server.allow_run:
            return self.reply(403, {"error": "start the server with --allow-run to enable runs"})
        # A JSON content type forces a CORS preflight, which this server never
        # approves, so other sites cannot start runs from a visitor's browser.
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Content-Type must be application/json"})
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 <= length <= MAX_BODY:
                raise BadRequest("request body too large")
            body = json.loads(self.rfile.read(length))
            command = build_command(self.server.binary, self.server.results, body)
        except ValueError as error:  # includes BadRequest and JSON errors
            return self.reply(400, {"error": str(error)})

        if not self.server.run_lock.acquire(blocking=False):
            return self.reply(409, {"error": "a benchmark is already running"})
        try:
            done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                  timeout=self.server.run_timeout, check=False)
        except subprocess.TimeoutExpired:
            return self.reply(504, {"error": f"benchmark exceeded {self.server.run_timeout} s"})
        except OSError as error:
            return self.reply(500, {"error": f"cannot start benchmark: {error}"})
        finally:
            self.server.run_lock.release()

        saved = RUN_ID.search(done.stdout)
        if done.returncode not in (0, 1) or not saved:
            return self.reply(500, {"error": done.stderr[-4000:] or "benchmark failed"})
        return self.reply(200, {"id": saved.group(0), "all_passed": done.returncode == 0})


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, results, binary, allow_run=False, run_timeout=120):
        super().__init__(("127.0.0.1", port), Handler)
        self.results = Path(results)
        self.binary = Path(binary)
        self.allow_run = allow_run
        self.run_timeout = run_timeout
        self.run_lock = threading.Lock()


def main():
    parser = argparse.ArgumentParser(description="Serve the benchmark inspector on localhost.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "hcbench")
    parser.add_argument("--allow-run", action="store_true",
                        help="let the page start quick benchmark runs")
    parser.add_argument("--run-timeout", type=int, default=120, metavar="SECONDS")
    args = parser.parse_args()
    server = Server(args.port, args.results.resolve(), args.binary.resolve(),
                    args.allow_run, args.run_timeout)
    print(f"Inspector: http://localhost:{server.server_port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
