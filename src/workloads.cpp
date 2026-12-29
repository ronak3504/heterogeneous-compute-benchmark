#include "workloads.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <stdexcept>

namespace hcb {
namespace {

constexpr double kFloat = sizeof(float);

std::size_t round_up(std::size_t n, std::size_t multiple) {
    return (n + multiple - 1) / multiple * multiple;
}

std::size_t floor_pow2(std::size_t n) {
    std::size_t p = 1;
    while (p * 2 <= n) p *= 2;
    return p;
}

// Transfers are enqueued non-blocking, so host memory must outlive them even
// when a later call throws. Declare after the host buffers it protects.
class DrainOnExit {
public:
    explicit DrainOnExit(Runtime& rt) : rt_(rt) {}
    ~DrainOnExit() {
        try {
            rt_.finish();
        } catch (const ClError&) {
            // Already unwinding or finished; nothing more can be done here.
        }
    }
    DrainOnExit(const DrainOnExit&) = delete;
    DrainOnExit& operator=(const DrainOnExit&) = delete;

private:
    Runtime& rt_;
};

struct Phases {
    Profiled h2d;
    Profiled kernel;
    Profiled d2h;
};

// One warm-up plus `reps` measured executions of `body`.
void repeat(Runtime& rt, Measurement& m, int reps, const std::function<void(Phases&)>& body) {
    using Clock = std::chrono::steady_clock;
    const DrainOnExit drain(rt);
    for (int i = 0; i <= reps; ++i) {
        Phases p;
        const auto start = Clock::now();
        body(p);
        rt.finish();
        const std::chrono::duration<double, std::milli> wall = Clock::now() - start;
        const Sample s{p.h2d.total_ms(), p.kernel.total_ms(), p.d2h.total_ms(), wall.count()};
        m.passes = p.kernel.count();
        if (i > 0) m.samples.push_back(s);
    }
}

// Largest size <= `wanted` (halving each step) that satisfies the device's
// work-group, work-item and __local memory limits.
std::size_t fit_group(const DeviceInfo& d, std::size_t wanted, unsigned dims,
                      const std::function<std::size_t(std::size_t)>& local_bytes) {
    for (std::size_t s = wanted; s >= 1; s /= 2) {
        const std::size_t items = dims == 2 ? s * s : s;
        bool ok = items <= d.max_work_group_size && local_bytes(s) <= d.local_mem_bytes;
        for (unsigned i = 0; i < dims && i < d.max_work_item_sizes.size(); ++i) {
            ok = ok && s <= d.max_work_item_sizes[i];
        }
        if (ok) return s;
    }
    throw std::runtime_error("no work-group size fits this device's local memory");
}

void check_kernel_limit(const Runtime& rt, const Kernel& k, std::size_t items) {
    const std::size_t limit = rt.kernel_work_group_limit(k);
    if (items > limit) {
        throw std::runtime_error("work-group of " + std::to_string(items) +
                                 " items exceeds this kernel's limit of " + std::to_string(limit) +
                                 "; choose a smaller tile");
    }
}

std::string reduced_note(std::size_t wanted, std::size_t got) {
    if (wanted == got) return "";
    return "requested work-group side " + std::to_string(wanted) + " reduced to " +
           std::to_string(got) + " to fit device limits";
}

std::string square(std::size_t s) { return std::to_string(s) + "x" + std::to_string(s); }

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

}  // namespace

Measurement run_matmul(Runtime& rt, Variant v, const std::vector<float>& a,
                       const std::vector<float>& b, std::size_t n, const Tuning& t) {
    require(n > 0 && a.size() == n * n && b.size() == n * n, "matmul: bad dimensions");
    const std::size_t elems = n * n;
    const auto un = static_cast<cl_uint>(n);
    const auto dn = static_cast<double>(n);

    Measurement m;
    m.output.resize(elems);
    m.kernel_file = "matmul.cl";
    m.flops = 2.0 * dn * dn * dn;
    m.footprint_bytes = 3.0 * dn * dn * kFloat;
    m.transfer_bytes = m.footprint_bytes;
    m.error_ops = dn + 1.0;

    const auto ba = rt.buffer(CL_MEM_READ_ONLY, elems * sizeof(float));
    const auto bb = rt.buffer(CL_MEM_READ_ONLY, elems * sizeof(float));
    const auto bc = rt.buffer(CL_MEM_WRITE_ONLY, elems * sizeof(float));

    const auto execute = [&](const Kernel& k, const std::vector<std::size_t>& global,
                             const std::vector<std::size_t>& local) {
        repeat(rt, m, t.reps, [&](Phases& p) {
            rt.write(ba, a, p.h2d);
            rt.write(bb, b, p.h2d);
            rt.run(k, global, local, p.kernel);
            rt.read(bc, m.output.data(), elems, p.d2h);
        });
    };

    if (v == Variant::Naive) {
        m.kernel_name = "matmul_naive";
        m.work_group = "driver";
        m.request_bytes = (2.0 * dn * dn * dn + dn * dn) * kFloat;
        Kernel k = rt.kernel(m.kernel_file, m.kernel_name);
        k.set_args(ba, bb, bc, un);
        execute(k, {n, n}, {});
        return m;
    }

    const std::size_t tile = fit_group(rt.info(), t.matmul_tile, 2, [](std::size_t s) {
        return 2 * s * s * sizeof(float);
    });
    const std::size_t blocks = (n + tile - 1) / tile;
    const std::size_t tile_bytes = tile * tile * sizeof(float);
    m.kernel_name = "matmul_tiled";
    m.work_group = square(tile);
    m.note = reduced_note(t.matmul_tile, tile);
    m.request_bytes = (2.0 * dn * dn * static_cast<double>(blocks) + dn * dn) * kFloat;
    Kernel k = rt.kernel(m.kernel_file, m.kernel_name, "-DTILE=" + std::to_string(tile));
    check_kernel_limit(rt, k, tile * tile);
    k.set_args(ba, bb, bc, un, LocalMem{tile_bytes}, LocalMem{tile_bytes});
    execute(k, {round_up(n, tile), round_up(n, tile)}, {tile, tile});
    return m;
}

Measurement run_conv1d(Runtime& rt, Variant v, const std::vector<float>& src,
                       const std::vector<float>& w, const Tuning& t) {
    require(!src.empty() && w.size() % 2 == 1, "conv1d: bad dimensions");
    const std::size_t n = src.size();
    const std::size_t radius = w.size() / 2;
    const auto dn = static_cast<double>(n);
    const auto taps = static_cast<double>(w.size());

    Measurement m;
    m.output.resize(n);
    m.kernel_file = "convolution.cl";
    m.flops = 2.0 * taps * dn;
    m.footprint_bytes = 2.0 * dn * kFloat;
    m.transfer_bytes = (2.0 * dn + taps) * kFloat;
    m.error_ops = taps + 1.0;

    const auto bs = rt.buffer(CL_MEM_READ_ONLY, n * sizeof(float));
    const auto bd = rt.buffer(CL_MEM_WRITE_ONLY, n * sizeof(float));
    const auto bw = rt.buffer(CL_MEM_READ_ONLY, w.size() * sizeof(float));

    const auto execute = [&](const Kernel& k, const std::vector<std::size_t>& global,
                             const std::vector<std::size_t>& local) {
        repeat(rt, m, t.reps, [&](Phases& p) {
            rt.write(bs, src, p.h2d);
            rt.write(bw, w, p.h2d);
            rt.run(k, global, local, p.kernel);
            rt.read(bd, m.output.data(), n, p.d2h);
        });
    };

    if (v == Variant::Naive) {
        m.kernel_name = "conv1d_naive";
        m.work_group = "driver";
        m.request_bytes = (taps + 1.0) * dn * kFloat;
        Kernel k = rt.kernel(m.kernel_file, m.kernel_name);
        k.set_args(bs, bd, bw, static_cast<cl_int>(n), static_cast<cl_int>(radius));
        execute(k, {n}, {});
        return m;
    }

    const auto local_bytes = [&](std::size_t s) { return (s + 2 * radius) * sizeof(float); };
    const std::size_t group = fit_group(rt.info(), t.conv1d_group, 1, local_bytes);
    const std::size_t global = round_up(n, group);
    const auto groups = static_cast<double>(global / group);
    m.kernel_name = "conv1d_local";
    m.work_group = std::to_string(group);
    m.note = reduced_note(t.conv1d_group, group);
    m.request_bytes = (groups * static_cast<double>(group + 2 * radius) + dn) * kFloat;
    Kernel k = rt.kernel(m.kernel_file, m.kernel_name);
    check_kernel_limit(rt, k, group);
    k.set_args(bs, bd, bw, static_cast<cl_int>(n), static_cast<cl_int>(radius),
               LocalMem{local_bytes(group)});
    execute(k, {global}, {group});
    return m;
}

Measurement run_conv2d(Runtime& rt, Variant v, const std::vector<float>& src, std::size_t width,
                       std::size_t height, const std::vector<float>& w, std::size_t radius,
                       const Tuning& t) {
    const std::size_t d = 2 * radius + 1;
    require(!src.empty() && src.size() == width * height && w.size() == d * d,
            "conv2d: bad dimensions");
    const auto dn = static_cast<double>(src.size());
    const auto taps = static_cast<double>(w.size());

    Measurement m;
    m.output.resize(src.size());
    m.kernel_file = "convolution.cl";
    m.flops = 2.0 * taps * dn;
    m.footprint_bytes = 2.0 * dn * kFloat;
    m.transfer_bytes = (2.0 * dn + taps) * kFloat;
    m.error_ops = taps + 1.0;

    const auto bs = rt.buffer(CL_MEM_READ_ONLY, src.size() * sizeof(float));
    const auto bd = rt.buffer(CL_MEM_WRITE_ONLY, src.size() * sizeof(float));
    const auto bw = rt.buffer(CL_MEM_READ_ONLY, w.size() * sizeof(float));
    const auto iw = static_cast<cl_int>(width);
    const auto ih = static_cast<cl_int>(height);
    const auto ir = static_cast<cl_int>(radius);

    const auto execute = [&](const Kernel& k, const std::vector<std::size_t>& global,
                             const std::vector<std::size_t>& local) {
        repeat(rt, m, t.reps, [&](Phases& p) {
            rt.write(bs, src, p.h2d);
            rt.write(bw, w, p.h2d);
            rt.run(k, global, local, p.kernel);
            rt.read(bd, m.output.data(), m.output.size(), p.d2h);
        });
    };

    if (v == Variant::Naive) {
        m.kernel_name = "conv2d_naive";
        m.work_group = "driver";
        m.request_bytes = (taps + 1.0) * dn * kFloat;
        Kernel k = rt.kernel(m.kernel_file, m.kernel_name);
        k.set_args(bs, bd, bw, iw, ih, ir);
        execute(k, {width, height}, {});
        return m;
    }

    const auto local_bytes = [&](std::size_t s) {
        return (s + 2 * radius) * (s + 2 * radius) * sizeof(float);
    };
    const std::size_t tile = fit_group(rt.info(), t.conv2d_tile, 2, local_bytes);
    const std::size_t gw = round_up(width, tile);
    const std::size_t gh = round_up(height, tile);
    const auto groups = static_cast<double>(gw / tile * (gh / tile));
    m.kernel_name = "conv2d_local";
    m.work_group = square(tile);
    m.note = reduced_note(t.conv2d_tile, tile);
    m.request_bytes = groups * static_cast<double>(local_bytes(tile)) + dn * kFloat;
    Kernel k = rt.kernel(m.kernel_file, m.kernel_name);
    check_kernel_limit(rt, k, tile * tile);
    k.set_args(bs, bd, bw, iw, ih, ir, LocalMem{local_bytes(tile)});
    execute(k, {gw, gh}, {tile, tile});
    return m;
}

Measurement run_reduction(Runtime& rt, Variant v, const std::vector<float>& src, const Tuning& t) {
    require(!src.empty(), "reduction: empty input");
    const std::size_t n = src.size();
    const auto dn = static_cast<double>(n);

    Measurement m;
    m.output.resize(1);
    m.kernel_file = "reduction.cl";
    m.flops = std::max(1.0, dn - 1.0);
    m.footprint_bytes = dn * kFloat;
    m.transfer_bytes = (dn + 1.0) * kFloat;

    const auto data = rt.buffer(CL_MEM_READ_WRITE, n * sizeof(float));

    if (v == Variant::Naive) {
        m.kernel_name = "reduce_naive_pass";
        m.work_group = "driver";
        m.request_bytes = 3.0 * m.flops * kFloat;  // two reads and one write per addition
        Kernel k = rt.kernel(m.kernel_file, m.kernel_name);
        for (std::size_t len = n; len > 1; len -= len / 2) m.error_ops += 1.0;
        m.error_ops += 1.0;
        repeat(rt, m, t.reps, [&](Phases& p) {
            rt.write(data, src, p.h2d);
            for (std::size_t len = n; len > 1; len -= len / 2) {
                // Argument values are captured at enqueue time, so reuse is safe.
                k.set_args(data, static_cast<cl_uint>(len - len / 2));
                rt.run(k, {len / 2}, {}, p.kernel);
            }
            rt.read(data, m.output.data(), 1, p.d2h);
        });
        return m;
    }

    const std::size_t group =
        fit_group(rt.info(), floor_pow2(t.reduce_group), 1,
                  [](std::size_t s) { return s * sizeof(float); });
    const std::size_t groups =
        std::clamp<std::size_t>(n / group, 1, std::size_t{4} * rt.info().compute_units);
    const auto partials = rt.buffer(CL_MEM_READ_WRITE, groups * sizeof(float));
    const auto result = rt.buffer(CL_MEM_WRITE_ONLY, sizeof(float));
    m.kernel_name = "reduce_local_tree";
    m.work_group = std::to_string(group);
    m.note = reduced_note(t.reduce_group, group);
    const auto dgroups = static_cast<double>(groups);
    const auto dgroup = static_cast<double>(group);
    m.request_bytes = (dn + 2.0 * dgroups + 1.0) * kFloat;
    // Chain: private sum, local tree, then the same again over the partials.
    double tree = 0.0;
    for (std::size_t s = group; s > 1; s /= 2) tree += 1.0;
    m.error_ops = dn / (dgroups * dgroup) + dgroups / dgroup + 2.0 * tree + 3.0;

    Kernel first = rt.kernel(m.kernel_file, m.kernel_name);
    Kernel second = rt.kernel(m.kernel_file, m.kernel_name);
    check_kernel_limit(rt, first, group);
    const LocalMem scratch{group * sizeof(float)};
    first.set_args(data, partials, static_cast<cl_uint>(n), scratch);
    second.set_args(partials, result, static_cast<cl_uint>(groups), scratch);
    repeat(rt, m, t.reps, [&](Phases& p) {
        rt.write(data, src, p.h2d);
        rt.run(first, {groups * group}, {group}, p.kernel);
        rt.run(second, {group}, {group}, p.kernel);
        rt.read(result, m.output.data(), 1, p.d2h);
    });
    return m;
}

Calibration calibrate(Runtime& rt) {
    constexpr int kTrials = 5;
    Calibration c;

    // Arrays several times larger than the last-level cache, bounded for small devices.
    const DeviceInfo& d = rt.info();
    std::size_t n = std::max<std::size_t>(std::size_t{8} << 20, 2 * d.global_cache_bytes / 4);
    n = std::min<std::size_t>(n, std::min(d.max_alloc_bytes, d.global_mem_bytes / 8) / 4);
    n = std::min<std::size_t>(n, std::size_t{32} << 20);
    {
        const std::vector<float> init(n, 1.0f);
        const DrainOnExit drain(rt);
        const auto a = rt.buffer(CL_MEM_READ_WRITE, n * sizeof(float));
        const auto b = rt.buffer(CL_MEM_READ_ONLY, n * sizeof(float));
        const auto e = rt.buffer(CL_MEM_READ_ONLY, n * sizeof(float));
        Profiled setup;
        rt.write(a, init, setup);
        rt.write(b, init, setup);
        rt.write(e, init, setup);
        Kernel k = rt.kernel("calibrate.cl", "triad");
        k.set_args(a, b, e, 0.5f);
        for (int i = 0; i < kTrials; ++i) {
            Profiled p;
            rt.run(k, {n}, {}, p);
            rt.finish();
            const double ms = p.total_ms();
            if (ms > 0.0) {
                c.bandwidth_gbps =
                    std::max(c.bandwidth_gbps, 3.0 * kFloat * static_cast<double>(n) / (ms * 1e6));
            }
        }
    }

    const std::size_t items = std::size_t{64} * d.compute_units;
    const auto out = rt.buffer(CL_MEM_WRITE_ONLY, items * sizeof(float));
    Kernel k = rt.kernel("calibrate.cl", "peak_flops");
    cl_uint iterations = 1024;
    for (int i = 0; i < kTrials; ++i) {
        // Grow the first runs until they are long enough to time reliably.
        for (;;) {
            Profiled p;
            k.set_args(out, iterations, 0.999f, 0.001f);
            rt.run(k, {items}, {}, p);
            rt.finish();
            const double ms = p.total_ms();
            if (ms < 5.0 && iterations < (1u << 22)) {
                iterations *= 4;
                continue;
            }
            const double flops = 160.0 * iterations * static_cast<double>(items);
            if (ms > 0.0) c.peak_gflops = std::max(c.peak_gflops, flops / (ms * 1e6));
            break;
        }
    }
    return c;
}

}  // namespace hcb
