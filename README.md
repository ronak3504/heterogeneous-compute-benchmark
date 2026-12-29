# Heterogeneous Compute & Profiling Benchmark Suite

OpenCL kernels in naive and local-memory versions, a C++17 harness that verifies and profiles them, and a small web page that shows where the time went and why.

| Workload | Naive kernel | Local-memory kernel |
|---|---|---|
| Matrix multiply | Every operand read from global memory | Tiled; each work-group shares local copies of one block of A and B (`--tile`) |
| 1D and 2D convolution | Every filter tap reads global memory | Work-group loads its tile plus a halo into local memory once |
| Reduction (sum) | One global pass per halving, log2(n) launches | Private sums, then a tree reduction in local memory, two launches |

Every result is compared with a single-threaded CPU reference, and a run fails if any error exceeds its rounding-based tolerance.

## Quick start

```sh
sudo apt install g++ make python3 ocl-icd-opencl-dev opencl-headers pocl-opencl-icd
make            # build/hcbench
make test       # unit and kernel correctness tests
make quick      # short sweep, a few seconds
make bench      # full sweep, under a minute on the machine below
make web        # inspector at http://localhost:8080
```

PoCL runs OpenCL on the CPU, so no GPU is needed. On a machine with a GPU, install its vendor's OpenCL driver as well.

Other targets: `make sanitize` (ASan, UBSan and leak checks), `make test-web` (server tests), `make clean`. Set `PORT=9000` to move the web server.

## Command line

```sh
./build/hcbench --list-devices
./build/hcbench --device gpu --workload matmul --sizes 256,512 --tile 32
./build/hcbench --help
```

If the requested device type is missing, the run continues on another device, prints a warning and records it in the report. A kernel that does not compile prints the OpenCL build log. Exit status is 0 for success, 1 for a failed correctness check and 2 for usage or OpenCL errors.

Each run writes `results/run_<UTC time>.json` and `.csv`. The JSON also holds the device details, settings, kernel source, build logs and explanations.

## How to read the numbers

- **H2D, kernel, D2H** are sums of OpenCL event durations (`START` to `END`) on the device clock.
- **Total** is host wall time from the first enqueue until the queue is empty. **Overhead** is the total minus the three phases. Buffer allocation and kernel compilation are excluded.
- Each point has one discarded warm-up run. The repetition with the median total is reported, so its phases belong together; minimum and maximum are saved too.
- **Speedup** is relative to the CPU reference, which is one thread of plain C++ at `-O3`. It is not a tuned BLAS, so do not read it as "OpenCL versus the best CPU code".
- **GB/s** counts the bytes the kernel source asks for in global memory. Caches can serve these, so it can exceed the memory bandwidth.
- **Arithmetic intensity** is floating-point operations per requested byte. The report also gives the value for perfect caching, which counts each distinct byte once. Filter weights are not counted.

### Compute-bound or memory-bound

Each run first measures peak arithmetic rate and memory bandwidth. Their ratio is the machine balance.

1. Below the balance even with perfect caching: memory-bound.
2. At or above the balance with no caching: compute-bound.
3. In between: compute-bound if the data fits the cache, or if the kernel consumes data faster than memory can supply it. Otherwise memory-bound.

This names the *nearer* limit. A kernel can be far from both, and the explanation says so when that happens. The verdicts and explanations are rules applied to timings, not hardware counter readings.

## Example results

AMD Ryzen 7 5700U under WSL2, PoCL 6.0, 16 compute units, no GPU. Largest size of each default sweep:

| Workload | CPU reference | Naive kernel | Local-memory kernel | Local, with transfers |
|---|---:|---:|---:|---:|
| Matmul 1024x1024 | 215 ms | 1053 ms | 249 ms | 252 ms |
| 1D convolution, 16Mi, 33 taps | 429 ms | 64.2 ms | 47.6 ms | 63.6 ms |
| 2D convolution, 2048x2048, 7x7 | 183 ms | 33.9 ms | 24.3 ms | 30.1 ms |
| Reduction, 16Mi | 13.3 ms | 11.5 ms | 3.03 ms | 10.4 ms |

- PoCL reports local memory as ordinary RAM, so these gains come from better access patterns and fewer launches. A GPU with dedicated local memory will behave differently.
- Local memory does not always win: up to 256x256, tiled matmul is slower than naive.
- The CPU reference beats both matmul kernels here. Its loop order streams through memory, while the kernels compute one dot product per work-item.
- Small problems lose to launch overhead, and small timings vary noticeably between runs.

## Web inspector

`web/server.py` uses only the Python standard library and `web/index.html` has no dependencies. The page shows the device summary, phase breakdown, scaling chart, explanations, differences between two runs, and the kernel source.

The server listens on localhost only. `make web` passes `--allow-run`, which lets the page start a quick benchmark: one at a time, from a fixed list of options, stopped after 120 seconds. Run `python3 web/server.py` without that flag for a read-only page.

## Layout

```
kernels/   OpenCL C sources, including the calibration kernels
src/       cl_runtime (RAII, profiling), workloads, reference, analysis, suite, report
tests/     C++ tests and web server tests
web/       server and page
```

## License

MIT, see [LICENSE](LICENSE).
