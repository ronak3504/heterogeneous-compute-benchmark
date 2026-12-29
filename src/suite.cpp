#include "suite.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace hcb {
namespace {

const std::vector<std::string> kWorkloads = {"matmul", "conv1d", "conv2d", "reduction"};

std::size_t parse_number(const std::string& flag, const std::string& text, std::size_t lo,
                         std::size_t hi) {
    std::size_t v = 0;
    const bool digits = !text.empty() && text.size() <= 12 &&
                        std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
    if (digits) v = std::stoull(text);
    if (!digits || v < lo || v > hi) {
        throw std::invalid_argument(flag + " expects an integer from " + std::to_string(lo) + " to " +
                                    std::to_string(hi) + ", got '" + text + "'");
    }
    return v;
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string part; std::getline(ss, part, ',');) out.push_back(part);
    return out;
}

// Keeps host and device memory use within a few hundred MiB.
std::size_t max_size(const std::string& workload) {
    if (workload == "matmul") return 4096;
    if (workload == "conv2d") return 8192;
    return std::size_t{1} << 26;
}

std::string size_label(const std::string& workload, std::size_t n) {
    if (workload == "matmul" || workload == "conv2d") {
        return std::to_string(n) + "x" + std::to_string(n);
    }
    if (n >= (1u << 20) && n % (1u << 20) == 0) return std::to_string(n >> 20) + "Mi";
    if (n >= (1u << 10) && n % (1u << 10) == 0) return std::to_string(n >> 10) + "Ki";
    return std::to_string(n);
}

std::string host_cpu_name() {
    std::ifstream in("/proc/cpuinfo");
    for (std::string line; std::getline(in, line);) {
        if (line.rfind("model name", 0) == 0) {
            const auto colon = line.find(": ");
            if (colon != std::string::npos) return line.substr(colon + 2);
        }
    }
    return "unknown";
}

std::string utc_now(const char* format) {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&now, &tm);
    char buf[40];
    std::strftime(buf, sizeof(buf), format, &tm);
    return buf;
}

struct TimedReference {
    std::vector<float> output;
    double ms = 0.0;
};

// Median of up to three runs; the reference is slow at the largest sizes.
TimedReference time_reference(int reps, const std::function<std::vector<float>()>& body) {
    using Clock = std::chrono::steady_clock;
    TimedReference r;
    std::vector<double> ms;
    for (int i = 0; i < std::min(reps, 3); ++i) {
        const auto start = Clock::now();
        r.output = body();
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    std::sort(ms.begin(), ms.end());
    r.ms = ms[(ms.size() - 1) / 2];
    return r;
}

}  // namespace

const char* device_kind_name(DeviceKind k) {
    switch (k) {
        case DeviceKind::Cpu: return "cpu";
        case DeviceKind::Gpu: return "gpu";
        case DeviceKind::Default: break;
    }
    return "default";
}

std::string usage() {
    return R"(Usage: hcbench [options]

  --device default|cpu|gpu   OpenCL device type; falls back with a warning if absent
  --list-devices             print every OpenCL device and exit
  --workload LIST            all, or a comma list of matmul,conv1d,conv2d,reduction
  --quick                    small sweep that finishes in a few seconds
  --sizes LIST               comma list of sizes; requires exactly one workload
  --reps N                   measured repetitions per point, 1-50 (default 5)
  --tile N                   matmul tile side, 1-128 (default 16)
  --conv1d-group N           1D convolution work-group size, 1-4096 (default 256)
  --conv2d-tile N            2D convolution work-group side, 1-128 (default 32)
  --reduce-group N           reduction work-group size, 1-4096, rounded down to a
                             power of two (default 256)
  --radius1d N               1D filter radius, 0-256 (default 16, i.e. 33 taps)
  --radius2d N               2D filter radius, 0-16 (default 3, i.e. 7x7)
  --seed N                   input data seed (default 42)
  --kernels DIR              kernel source directory (default kernels)
  --out DIR                  directory for the JSON and CSV reports (default results)
  --no-save                  print tables only
  --help                     show this text

Exit status: 0 success, 1 a result failed verification, 2 usage or OpenCL error.
)";
}

Config parse_args(const std::vector<std::string>& args) {
    Config c;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& flag = args[i];
        const auto next = [&]() -> const std::string& {
            if (i + 1 >= args.size()) throw std::invalid_argument(flag + " needs a value");
            return args[++i];
        };
        const auto number = [&](std::size_t lo, std::size_t hi) {
            return parse_number(flag, next(), lo, hi);
        };
        if (flag == "--help" || flag == "-h") {
            c.help = true;
        } else if (flag == "--list-devices") {
            c.list_devices = true;
        } else if (flag == "--quick") {
            c.quick = true;
        } else if (flag == "--no-save") {
            c.save = false;
        } else if (flag == "--device") {
            const std::string& v = next();
            if (v == "default") c.device = DeviceKind::Default;
            else if (v == "cpu") c.device = DeviceKind::Cpu;
            else if (v == "gpu") c.device = DeviceKind::Gpu;
            else throw std::invalid_argument("--device expects default, cpu or gpu, got '" + v + "'");
        } else if (flag == "--workload") {
            const std::string& v = next();
            if (v == "all") {
                c.workloads = kWorkloads;
                continue;
            }
            c.workloads.clear();
            for (const std::string& w : split(v)) {
                if (std::find(kWorkloads.begin(), kWorkloads.end(), w) == kWorkloads.end()) {
                    throw std::invalid_argument("unknown workload '" + w + "'");
                }
                if (std::find(c.workloads.begin(), c.workloads.end(), w) == c.workloads.end()) {
                    c.workloads.push_back(w);
                }
            }
            if (c.workloads.empty()) throw std::invalid_argument("--workload needs a value");
        } else if (flag == "--sizes") {
            c.sizes.clear();
            for (const std::string& s : split(next())) {
                c.sizes.push_back(parse_number(flag, s, 1, std::size_t{1} << 26));
            }
            std::sort(c.sizes.begin(), c.sizes.end());
            c.sizes.erase(std::unique(c.sizes.begin(), c.sizes.end()), c.sizes.end());
            if (c.sizes.empty()) throw std::invalid_argument("--sizes needs a value");
        } else if (flag == "--reps") {
            c.tuning.reps = static_cast<int>(number(1, 50));
        } else if (flag == "--tile") {
            c.tuning.matmul_tile = number(1, 128);
        } else if (flag == "--conv1d-group") {
            c.tuning.conv1d_group = number(1, 4096);
        } else if (flag == "--conv2d-tile") {
            c.tuning.conv2d_tile = number(1, 128);
        } else if (flag == "--reduce-group") {
            c.tuning.reduce_group = number(1, 4096);
        } else if (flag == "--radius1d") {
            c.radius1d = number(0, 256);
        } else if (flag == "--radius2d") {
            c.radius2d = number(0, 16);
        } else if (flag == "--seed") {
            c.seed = static_cast<std::uint32_t>(number(0, 0xffffffffu));
        } else if (flag == "--kernels") {
            c.kernel_dir = next();
        } else if (flag == "--out") {
            c.out_dir = next();
        } else {
            throw std::invalid_argument("unknown option '" + flag + "'");
        }
    }
    if (!c.sizes.empty()) {
        if (c.workloads.size() != 1) {
            throw std::invalid_argument("--sizes requires exactly one --workload");
        }
        const std::size_t limit = max_size(c.workloads.front());
        if (c.sizes.back() > limit) {
            throw std::invalid_argument("--sizes for " + c.workloads.front() + " must not exceed " +
                                        std::to_string(limit));
        }
    }
    return c;
}

std::vector<std::size_t> sweep_sizes(const Config& cfg, const std::string& workload) {
    if (!cfg.sizes.empty()) return cfg.sizes;
    const auto k = [](std::size_t n) { return n << 10; };
    if (workload == "matmul") {
        return cfg.quick ? std::vector<std::size_t>{64, 128, 256}
                         : std::vector<std::size_t>{64, 128, 256, 512, 1024};
    }
    if (workload == "conv2d") {
        return cfg.quick ? std::vector<std::size_t>{128, 256, 512}
                         : std::vector<std::size_t>{128, 256, 512, 1024, 2048};
    }
    return cfg.quick ? std::vector<std::size_t>{k(16), k(64), k(256), k(1024)}
                     : std::vector<std::size_t>{k(16), k(64), k(256), k(1024), k(4096), k(16384)};
}

std::vector<float> random_vector(std::size_t n, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::vector<float> v(n);
    // Scaled by hand: std distributions are not reproducible across libraries.
    for (float& x : v) x = 0.1f + static_cast<float>(gen() >> 8) * (1.0f / 16777216.0f);
    return v;
}

std::vector<float> random_filter(std::size_t n, std::uint32_t seed) {
    std::vector<float> w = random_vector(n, seed);
    const float sum = std::accumulate(w.begin(), w.end(), 0.0f);
    for (float& x : w) x /= sum;
    return w;
}

bool RunReport::all_passed() const {
    return std::all_of(results.begin(), results.end(), [](const Result& r) { return r.passed; });
}

RunReport run_suite(Runtime& rt, const Config& cfg,
                    const std::function<void(const std::string&)>& progress) {
    RunReport report;
    report.timestamp = utc_now("%Y-%m-%dT%H:%M:%SZ");
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count() % 1000;
    const std::string frac = std::to_string(1000 + ms).substr(1);
    report.run_id = "run_" + utc_now("%Y%m%d_%H%M%S") + "_" + frac;
    report.host_cpu = host_cpu_name();
    report.note = rt.note();
    report.device = rt.info();

    progress("calibrating roofline (memory bandwidth, peak arithmetic)");
    report.calibration = calibrate(rt);
    const Tuning& t = cfg.tuning;

    for (const std::string& workload : cfg.workloads) {
        for (const std::size_t n : sweep_sizes(cfg, workload)) {
            const std::string label = size_label(workload, n);
            progress(workload + " " + label);

            std::function<std::vector<float>()> ref;
            std::function<Measurement(Variant)> run;
            std::vector<float> a;
            std::vector<float> b;
            if (workload == "matmul") {
                a = random_vector(n * n, cfg.seed);
                b = random_vector(n * n, cfg.seed + 1);
                ref = [&] { return reference::matmul(a, b, n); };
                run = [&](Variant v) { return run_matmul(rt, v, a, b, n, t); };
            } else if (workload == "conv1d") {
                a = random_vector(n, cfg.seed);
                b = random_filter(2 * cfg.radius1d + 1, cfg.seed + 1);
                ref = [&] { return reference::conv1d(a, b); };
                run = [&](Variant v) { return run_conv1d(rt, v, a, b, t); };
            } else if (workload == "conv2d") {
                const std::size_t d = 2 * cfg.radius2d + 1;
                a = random_vector(n * n, cfg.seed);
                b = random_filter(d * d, cfg.seed + 1);
                ref = [&] { return reference::conv2d(a, n, n, b, cfg.radius2d); };
                run = [&](Variant v) { return run_conv2d(rt, v, a, n, n, b, cfg.radius2d, t); };
            } else {
                a = random_vector(n, cfg.seed);
                ref = [&] { return std::vector<float>{reference::reduce_sum(a)}; };
                run = [&](Variant v) { return run_reduction(rt, v, a, t); };
            }

            const TimedReference want = time_reference(t.reps, ref);
            for (const Variant v : {Variant::Naive, Variant::Local}) {
                const Measurement m = run(v);
                Result r;
                r.workload = workload;
                r.variant = v == Variant::Naive ? "naive" : "local";
                r.size = n;
                r.size_label = label;
                derive(r, m, reference::compare(m.output, want.output), want.ms, report.calibration,
                       report.device);
                report.results.push_back(std::move(r));
            }
        }
    }
    explain(report.results, report.device);
    report.programs = rt.programs();
    return report;
}

}  // namespace hcb
