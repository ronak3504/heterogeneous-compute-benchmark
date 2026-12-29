// Command-line configuration and the benchmark sweep itself.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "analysis.hpp"
#include "cl_runtime.hpp"
#include "workloads.hpp"

namespace hcb {

struct Config {
    DeviceKind device = DeviceKind::Default;
    std::vector<std::string> workloads = {"matmul", "conv1d", "conv2d", "reduction"};
    std::vector<std::size_t> sizes;  // overrides the sweep; needs a single workload
    bool quick = false;
    Tuning tuning;
    std::size_t radius1d = 16;
    std::size_t radius2d = 3;
    std::uint32_t seed = 42;
    std::string kernel_dir = "kernels";
    std::string out_dir = "results";
    bool save = true;
    bool list_devices = false;
    bool help = false;
};

const char* device_kind_name(DeviceKind k);
std::string usage();

// Throws std::invalid_argument with a user-facing message on bad input.
Config parse_args(const std::vector<std::string>& args);

std::vector<std::size_t> sweep_sizes(const Config& cfg, const std::string& workload);

// Deterministic values in [0.1, 1.1): positive, so relative error is meaningful.
std::vector<float> random_vector(std::size_t n, std::uint32_t seed);
// Same generator, scaled so the weights sum to one.
std::vector<float> random_filter(std::size_t n, std::uint32_t seed);

struct RunReport {
    std::string run_id;
    std::string timestamp;  // ISO 8601, UTC
    std::string host_cpu;
    std::string note;
    DeviceInfo device;
    Calibration calibration;
    std::vector<Result> results;
    std::vector<ProgramRecord> programs;
    bool all_passed() const;
};

RunReport run_suite(Runtime& rt, const Config& cfg,
                    const std::function<void(const std::string&)>& progress);

}  // namespace hcb
