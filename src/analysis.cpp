#include "analysis.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <numeric>
#include <stdexcept>

namespace hcb {
namespace {

std::string num(double v, int digits = 3) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.*g", digits, v);
    // %g switches to exponents for large values; keep those readable.
    if (v >= 100.0) std::snprintf(buf, sizeof(buf), "%.0f", v);
    return buf;
}

std::string pct(double fraction) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), fraction < 0.1 ? "%.1f%%" : "%.0f%%", fraction * 100.0);
    return buf;
}

double ratio(double a, double b) { return b > 0.0 ? a / b : 0.0; }

void explain_phases(Result& r, const DeviceInfo& dev) {
    const Sample& t = r.timing;
    const double transfer = t.h2d_ms + t.d2h_ms;
    std::string s = "Kernel execution is " + pct(ratio(t.kernel_ms, t.total_ms)) + " of the " +
                    num(t.total_ms) + " ms total, transfers " + pct(ratio(transfer, t.total_ms)) +
                    ", queueing and driver overhead " + pct(ratio(r.overhead_ms, t.total_ms)) + ".";
    if (transfer > t.kernel_ms) {
        s += " Moving " + format_bytes(r.transfer_bytes) + " at " + num(r.transfer_gbps) +
             " GB/s takes longer than computing on it, so cutting transfers would help more than a "
             "faster kernel.";
    }
    if (dev.type == "CPU" && transfer > 0.2 * t.total_ms) {
        s += " Host and device share the same RAM here, so these transfers are plain memory copies; "
             "mapping the buffers could avoid them.";
    }
    r.explanation.push_back(s);
}

void explain_roof(Result& r) {
    std::string s = "Classified " + r.bound + ": " + r.bound_basis + ".";
    s += " It reaches " + num(r.gflops) + " GFLOP/s, " + pct(r.roof_fraction) + " of the " +
         num(r.roof_gflops) + " GFLOP/s roofline limit";
    if (r.roof_fraction > 1.0) {
        s += "; exceeding 100% means the data came from cache, faster than the calibrated memory "
             "bandwidth";
    } else if (r.roof_fraction < 0.5) {
        s += r.timing.kernel_ms < 0.2
                 ? "; at this size starting the kernel costs more than the arithmetic"
                 : ". The verdict names the nearer ceiling, but this kernel is far below it, so the "
                   "time goes to instruction overhead, limited vectorisation or cache-miss latency";
    }
    r.explanation.push_back(s + ".");
}

void explain_variant(Result& r, const Result* other, const DeviceInfo& dev) {
    if (r.workload == "reduction" && r.variant == "naive" && r.passes > 1) {
        r.explanation.push_back("The sum needs " + std::to_string(r.passes) +
                                " separate kernel launches, each re-reading and re-writing __global "
                                "memory; the gaps between launches add to the " +
                                num(r.overhead_ms) + " ms overhead.");
    }
    if (r.workload == "matmul" && r.variant == "naive" && dev.cache_line_bytes >= 8) {
        r.explanation.push_back("Each step down a column of B jumps " +
                                format_bytes(static_cast<double>(r.size) * 4.0) +
                                ", so a " + std::to_string(dev.cache_line_bytes) +
                                "-byte cache line may be fetched for a single 4-byte value.");
    }
    if (other == nullptr || r.variant != "local") return;

    const double gain = ratio(other->timing.kernel_ms, r.timing.kernel_ms);
    const double saved = ratio(other->request_bytes, r.request_bytes);
    std::string s = "The local-memory kernel requests " + num(saved) +
                    "x fewer __global bytes than the naive one and its kernel time is ";
    if (gain >= 1.05) {
        s += num(gain) + "x faster.";
    } else if (gain <= 0.95) {
        s += num(ratio(1.0, gain)) + "x slower.";
    } else {
        s += "about the same.";
    }
    if (!dev.local_mem_dedicated) {
        s += gain <= 0.95
                 ? " This device reports __local memory as ordinary RAM, so the copy and barriers are "
                   "extra work with no faster memory to pay for them."
                 : " This device reports __local memory as ordinary RAM, so any gain comes from "
                   "the restructured access pattern, not from dedicated hardware.";
    }
    r.explanation.push_back(s);
}

void explain_speedup(Result& r) {
    std::string s = "Against the single-threaded CPU reference (" + num(r.cpu_ref_ms) +
                    " ms) it is " + num(r.speedup_kernel) + "x on kernel time and " +
                    num(r.speedup_total) + "x once transfers and overhead are included.";
    if (r.speedup_kernel > 1.0 && r.speedup_total < 1.0) {
        s += " Offloading does not pay off at this size.";
    }
    r.explanation.push_back(s);
    if (r.total_max_ms > 1.5 * r.total_min_ms) {
        r.explanation.push_back("Repetitions ranged from " + num(r.total_min_ms) + " to " +
                                num(r.total_max_ms) +
                                " ms, so treat small differences as noise.");
    }
    if (!r.note.empty()) r.explanation.push_back("Note: " + r.note + ".");
}

}  // namespace

std::string format_bytes(double bytes) {
    static const char* const units[] = {"B", "KiB", "MiB", "GiB"};
    int u = 0;
    while (bytes >= 1024.0 && u < 3) {
        bytes /= 1024.0;
        ++u;
    }
    return num(bytes) + " " + units[u];
}

std::size_t median_sample(const std::vector<Sample>& samples) {
    if (samples.empty()) throw std::invalid_argument("no timing samples");
    std::vector<std::size_t> order(samples.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return samples[a].total_ms < samples[b].total_ms;
    });
    return order[(order.size() - 1) / 2];
}

BoundVerdict classify(double request_intensity, double footprint_intensity, double request_gbps,
                      double footprint_bytes, const Calibration& cal, const DeviceInfo& dev) {
    const double balance = cal.balance();
    const std::string needs = num(balance) + " flop/byte machine balance";
    if (footprint_intensity < balance) {
        return {"memory-bound", "even with perfect caching it does only " + num(footprint_intensity) +
                                    " flop/byte, below the " + needs};
    }
    if (request_intensity >= balance) {
        return {"compute-bound", "it does " + num(request_intensity) +
                                     " flop per requested byte, at or above the " + needs};
    }
    // In between, the outcome depends on whether caches absorb repeated reads.
    const std::string between = "its intensity, " + num(request_intensity) + " flop/byte uncached to " +
                                num(footprint_intensity) + " perfectly cached, straddles the " +
                                needs;
    const auto cache = static_cast<double>(dev.global_cache_bytes);
    if (footprint_bytes <= cache) {
        return {"compute-bound", between + ", and its " + format_bytes(footprint_bytes) +
                                     " of data fits the " + format_bytes(cache) + " cache"};
    }
    if (request_gbps > cal.bandwidth_gbps) {
        return {"compute-bound", between + ", and it consumes " + num(request_gbps) +
                                     " GB/s, more than the " + num(cal.bandwidth_gbps) +
                                     " GB/s memory can supply, so caches serve most reads"};
    }
    return {"memory-bound", between + ", and its " + format_bytes(footprint_bytes) +
                                " of data overflows the " + format_bytes(cache) + " cache"};
}

void derive(Result& r, const Measurement& m, const reference::ErrorStats& err, double cpu_ref_ms,
            const Calibration& cal, const DeviceInfo& dev) {
    r.kernel_file = m.kernel_file;
    r.kernel_name = m.kernel_name;
    r.work_group = m.work_group;
    r.passes = m.passes;
    r.note = m.note;
    r.timing = m.samples[median_sample(m.samples)];
    const Sample& t = r.timing;
    // The parts use the device clock and the total the host clock; clamp jitter.
    r.overhead_ms = std::max(0.0, t.total_ms - t.h2d_ms - t.kernel_ms - t.d2h_ms);
    const auto by_total = [](const Sample& a, const Sample& b) { return a.total_ms < b.total_ms; };
    const auto by_kernel = [](const Sample& a, const Sample& b) { return a.kernel_ms < b.kernel_ms; };
    const auto totals = std::minmax_element(m.samples.begin(), m.samples.end(), by_total);
    const auto kernels = std::minmax_element(m.samples.begin(), m.samples.end(), by_kernel);
    r.total_min_ms = totals.first->total_ms;
    r.total_max_ms = totals.second->total_ms;
    r.kernel_min_ms = kernels.first->kernel_ms;
    r.kernel_max_ms = kernels.second->kernel_ms;
    r.cpu_ref_ms = cpu_ref_ms;

    r.flops = m.flops;
    r.request_bytes = m.request_bytes;
    r.footprint_bytes = m.footprint_bytes;
    r.transfer_bytes = m.transfer_bytes;
    r.request_intensity = ratio(m.flops, m.request_bytes);
    r.footprint_intensity = ratio(m.flops, m.footprint_bytes);
    r.gflops = ratio(m.flops, t.kernel_ms * 1e6);
    r.request_gbps = ratio(m.request_bytes, t.kernel_ms * 1e6);
    r.transfer_gbps = ratio(m.transfer_bytes, (t.h2d_ms + t.d2h_ms) * 1e6);
    r.cpu_ref_gflops = ratio(m.flops, cpu_ref_ms * 1e6);
    r.speedup_kernel = ratio(cpu_ref_ms, t.kernel_ms);
    r.speedup_total = ratio(cpu_ref_ms, t.total_ms);
    r.roof_gflops = std::min(cal.peak_gflops, r.footprint_intensity * cal.bandwidth_gbps);
    r.roof_fraction = ratio(r.gflops, r.roof_gflops);
    const BoundVerdict v = classify(r.request_intensity, r.footprint_intensity, r.request_gbps,
                                    m.footprint_bytes, cal, dev);
    r.bound = v.bound;
    r.bound_basis = v.basis;

    // Inputs are positive, so each result's relative error is bounded by the
    // rounding of its longest operation chain; both sides round once per step.
    r.error = err;
    r.tolerance = (m.error_ops + 2.0) * static_cast<double>(FLT_EPSILON);
    r.passed = err.max_rel <= r.tolerance;
}

void explain(std::vector<Result>& results, const DeviceInfo& dev) {
    for (Result& r : results) {
        const auto other = std::find_if(results.begin(), results.end(), [&](const Result& o) {
            return o.workload == r.workload && o.size == r.size && o.variant != r.variant;
        });
        r.explanation.clear();
        explain_phases(r, dev);
        explain_roof(r);
        explain_variant(r, other == results.end() ? nullptr : &*other, dev);
        explain_speedup(r);
    }
}

}  // namespace hcb
