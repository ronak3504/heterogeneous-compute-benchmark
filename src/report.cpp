#include "report.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <system_error>

#include "json_writer.hpp"

namespace hcb {
namespace {

template <typename... Args>
std::string fmt(const char* format, Args... args) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), format, args...);
    return buf;
}

std::string csv_quote(const std::string& s) {
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"') out += '"';
        out += c;
    }
    return out + "\"";
}

}  // namespace

std::string device_text(const DeviceInfo& d) {
    std::ostringstream o;
    o << "Platform      : " << d.platform << " (" << d.platform_version << ")\n"
      << "Device        : " << d.name << " [" << d.type << "]\n"
      << "Driver        : " << d.driver << ", " << d.version << "\n"
      << "Compute units : " << d.compute_units << " @ " << d.clock_mhz << " MHz\n"
      << "Global memory : " << format_bytes(static_cast<double>(d.global_mem_bytes)) << ", cache "
      << format_bytes(static_cast<double>(d.global_cache_bytes)) << ", cache line "
      << d.cache_line_bytes << " B\n"
      << "Local memory  : " << format_bytes(static_cast<double>(d.local_mem_bytes)) << " ("
      << (d.local_mem_dedicated ? "dedicated" : "emulated in global memory") << ")\n"
      << "Work-group max: " << d.max_work_group_size << "\n";
    return o.str();
}

std::string to_table(const RunReport& r) {
    std::ostringstream o;
    std::string current;
    for (const Result& x : r.results) {
        if (x.workload != current) {
            current = x.workload;
            o << "\n== " << current << " ==\n"
              << fmt("%-10s %-6s %-7s %9s %9s %9s %9s %9s %8s %8s %7s %7s %-8s %9s %9s %s\n", "size",
                     "kind", "group", "H2D ms", "kern ms", "D2H ms", "total ms", "CPU ms", "GFLOP/s",
                     "GB/s", "x kern", "x total", "bound", "abs err", "rel err", "check");
        }
        o << fmt("%-10s %-6s %-7s %9.3f %9.3f %9.3f %9.3f %9.3f %8.2f %8.2f %7.2f %7.2f %-8s %9.2e "
                 "%9.2e %s\n",
                 x.size_label.c_str(), x.variant.c_str(), x.work_group.c_str(), x.timing.h2d_ms,
                 x.timing.kernel_ms, x.timing.d2h_ms, x.timing.total_ms, x.cpu_ref_ms, x.gflops,
                 x.request_gbps, x.speedup_kernel, x.speedup_total,
                 x.bound.substr(0, x.bound.find('-')).c_str(), x.error.max_abs, x.error.max_rel,
                 x.passed ? "PASS" : "FAIL");
    }
    return o.str();
}

std::string to_csv(const RunReport& r) {
    std::ostringstream o;
    o << "run_id,device,workload,variant,kernel,size,work_group,passes,h2d_ms,kernel_ms,d2h_ms,"
         "overhead_ms,total_ms,total_min_ms,total_max_ms,cpu_ref_ms,flops,request_bytes,"
         "footprint_bytes,request_intensity,footprint_intensity,gflops,request_gbps,"
         "transfer_gbps,speedup_kernel,speedup_total,bound,max_abs_error,max_rel_error,"
         "tolerance,passed\n";
    o.precision(9);
    for (const Result& x : r.results) {
        o << r.run_id << ',' << csv_quote(r.device.name) << ',' << x.workload << ',' << x.variant << ','
          << x.kernel_name << ',' << x.size << ',' << x.work_group << ',' << x.passes << ','
          << x.timing.h2d_ms << ',' << x.timing.kernel_ms << ',' << x.timing.d2h_ms << ','
          << x.overhead_ms << ',' << x.timing.total_ms << ',' << x.total_min_ms << ','
          << x.total_max_ms << ',' << x.cpu_ref_ms << ',' << x.flops << ',' << x.request_bytes << ','
          << x.footprint_bytes << ',' << x.request_intensity << ',' << x.footprint_intensity << ','
          << x.gflops << ',' << x.request_gbps << ',' << x.transfer_gbps << ',' << x.speedup_kernel
          << ',' << x.speedup_total << ',' << x.bound << ',' << x.error.max_abs << ','
          << x.error.max_rel << ',' << x.tolerance << ',' << (x.passed ? "true" : "false") << '\n';
    }
    return o.str();
}

std::string to_json(const RunReport& r, const Config& cfg) {
    JsonWriter j;
    j.begin_object()
        .field("schema_version", 1)
        .field("run_id", r.run_id)
        .field("timestamp", r.timestamp)
        .field("host_cpu", r.host_cpu)
        .field("note", r.note)
        .field("all_passed", r.all_passed());

    const DeviceInfo& d = r.device;
    j.key("device").begin_object()
        .field("platform", d.platform)
        .field("platform_version", d.platform_version)
        .field("name", d.name)
        .field("vendor", d.vendor)
        .field("version", d.version)
        .field("driver", d.driver)
        .field("type", d.type)
        .field("compute_units", d.compute_units)
        .field("clock_mhz", d.clock_mhz)
        .field("global_mem_bytes", d.global_mem_bytes)
        .field("global_cache_bytes", d.global_cache_bytes)
        .field("cache_line_bytes", d.cache_line_bytes)
        .field("local_mem_bytes", d.local_mem_bytes)
        .field("local_mem_dedicated", d.local_mem_dedicated)
        .field("max_work_group_size", d.max_work_group_size)
        .field("timer_resolution_ns", d.timer_resolution_ns)
        .end_object();

    j.key("config").begin_object()
        .field("requested_device", device_kind_name(cfg.device))
        .field("quick", cfg.quick)
        .field("reps", cfg.tuning.reps)
        .field("matmul_tile", cfg.tuning.matmul_tile)
        .field("conv1d_group", cfg.tuning.conv1d_group)
        .field("conv2d_tile", cfg.tuning.conv2d_tile)
        .field("reduce_group", cfg.tuning.reduce_group)
        .field("radius1d", cfg.radius1d)
        .field("radius2d", cfg.radius2d)
        .field("seed", cfg.seed)
        .end_object();

    j.key("calibration").begin_object()
        .field("peak_gflops", r.calibration.peak_gflops)
        .field("bandwidth_gbps", r.calibration.bandwidth_gbps)
        .field("balance_flop_per_byte", r.calibration.balance())
        .end_object();

    j.key("results").begin_array();
    for (const Result& x : r.results) {
        j.begin_object()
            .field("workload", x.workload)
            .field("variant", x.variant)
            .field("kernel_file", x.kernel_file)
            .field("kernel_name", x.kernel_name)
            .field("size", x.size)
            .field("size_label", x.size_label)
            .field("work_group", x.work_group)
            .field("passes", x.passes)
            .field("note", x.note)
            .field("h2d_ms", x.timing.h2d_ms)
            .field("kernel_ms", x.timing.kernel_ms)
            .field("d2h_ms", x.timing.d2h_ms)
            .field("overhead_ms", x.overhead_ms)
            .field("total_ms", x.timing.total_ms)
            .field("total_min_ms", x.total_min_ms)
            .field("total_max_ms", x.total_max_ms)
            .field("kernel_min_ms", x.kernel_min_ms)
            .field("kernel_max_ms", x.kernel_max_ms)
            .field("cpu_ref_ms", x.cpu_ref_ms)
            .field("flops", x.flops)
            .field("request_bytes", x.request_bytes)
            .field("footprint_bytes", x.footprint_bytes)
            .field("transfer_bytes", x.transfer_bytes)
            .field("arithmetic_intensity", x.request_intensity)
            .field("footprint_intensity", x.footprint_intensity)
            .field("gflops", x.gflops)
            .field("request_gbps", x.request_gbps)
            .field("transfer_gbps", x.transfer_gbps)
            .field("cpu_ref_gflops", x.cpu_ref_gflops)
            .field("speedup_kernel", x.speedup_kernel)
            .field("speedup_total", x.speedup_total)
            .field("roof_gflops", x.roof_gflops)
            .field("roof_fraction", x.roof_fraction)
            .field("bound", x.bound)
            .field("bound_basis", x.bound_basis)
            .field("max_abs_error", x.error.max_abs)
            .field("max_rel_error", x.error.max_rel)
            .field("tolerance", x.tolerance)
            .field("passed", x.passed);
        j.key("explanation").begin_array();
        for (const std::string& line : x.explanation) j.value(line);
        j.end_array().end_object();
    }
    j.end_array();

    j.key("programs").begin_array();
    for (const ProgramRecord& p : r.programs) {
        j.begin_object()
            .field("file", p.file)
            .field("build_options", p.options)
            .field("build_log", p.log)
            .field("source", p.source)
            .end_object();
    }
    j.end_array().end_object();
    return j.str() + "\n";
}

void write_file(const std::string& path, const std::string& content) {
    namespace fs = std::filesystem;
    const fs::path target(path);
    if (target.has_parent_path()) fs::create_directories(target.parent_path());
    const fs::path temp = path + ".tmp";
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        out << content;
        out.flush();
        if (!out) throw std::runtime_error("cannot write " + temp.string());
    }
    fs::rename(temp, target);
}

}  // namespace hcb
