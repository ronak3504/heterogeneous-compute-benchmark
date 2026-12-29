"""Tests for web/server.py, including one real quick benchmark run."""

import http.client
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "web"))
sys.dont_write_bytecode = True
import server  # noqa: E402

server.Handler.log_message = lambda *args: None  # keep test output readable

JSON = {"Content-Type": "application/json"}


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.results.mkdir()
        self.server = server.Server(0, self.results, ROOT / "build" / "hcbench", allow_run=True)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=150)
        conn.request(method, path, body, headers or {})
        response = conn.getresponse()
        data = response.read()
        conn.close()
        is_json = response.headers.get_content_type() == "application/json"
        return response.status, json.loads(data) if is_json else data

    def run_with(self, body, headers=JSON):
        return self.request("POST", "/api/run", json.dumps(body), headers)

    def test_page_and_empty_list(self):
        status, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"<!DOCTYPE html>", page)
        self.assertEqual(self.request("GET", "/api/runs"), (200, []))

    def test_damaged_reports_are_skipped(self):
        (self.results / "run_20260101_000000_000.json").write_text("{broken")
        (self.results / "run_20260101_000000_001.json").write_text("[]")
        self.assertEqual(self.request("GET", "/api/runs"), (200, []))

    def test_paths_cannot_escape(self):
        (Path(self.tmp.name) / "secret.json").write_text("{}")
        for path in ("/api/runs/../secret", "/api/runs/%2e%2e%2fsecret", "/../Makefile",
                     "/api/runs/run_20260101_000000_000"):
            self.assertEqual(self.request("GET", path)[0], 404, path)

    def test_foreign_host_is_rejected(self):
        self.assertEqual(self.request("GET", "/api/runs", headers={"Host": "evil.example"})[0], 403)

    def test_bad_run_requests(self):
        for body in ([], {"device": "tpu"}, {"workload": "--out"}, {"reps": 11}, {"reps": True},
                     {"device": ["cpu"]}, {"extra": 1}):
            self.assertEqual(self.run_with(body)[0], 400, body)
        self.assertEqual(self.request("POST", "/api/run", "{", JSON)[0], 400)
        self.assertEqual(self.run_with({}, {"Content-Type": "text/plain"})[0], 415)

    def test_runs_can_be_disabled_and_do_not_overlap(self):
        with self.server.run_lock:
            self.assertEqual(self.run_with({})[0], 409)
        self.server.allow_run = False
        self.assertEqual(self.run_with({})[0], 403)

    def test_timeout_is_reported(self):
        self.server.run_timeout = 0.01
        self.assertEqual(self.run_with({"reps": 1})[0], 504)

    def test_real_run(self):
        # Requesting a GPU also covers the fallback path on machines without one.
        status, reply = self.run_with({"workload": "reduction", "device": "gpu", "reps": 1})
        self.assertEqual(status, 200, reply)
        self.assertTrue(reply["all_passed"])
        status, report = self.request("GET", "/api/runs/" + reply["id"])
        self.assertEqual(status, 200)
        self.assertEqual({r["variant"] for r in report["results"]}, {"naive", "local"})
        self.assertIn("reduction.cl", {p["file"] for p in report["programs"]})
        self.assertTrue(report["device"]["type"] == "GPU" or "fell back" in report["note"])
        self.assertEqual([r["id"] for r in self.request("GET", "/api/runs")[1]], [reply["id"]])


if __name__ == "__main__":
    unittest.main()
