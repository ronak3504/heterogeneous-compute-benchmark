// Runs each OpenCL kernel variant and returns its output, profiled timings and
// a first-principles cost model (operations and bytes).
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "cl_runtime.hpp"

namespace hcb {

struct Sample {
    double h2d_ms = 0.0;     // sum of write-event durations (device clock)
    double kernel_ms = 0.0;  // sum of kernel-event durations (device clock)
    double d2h_ms = 0.0;     // sum of read-event durations (device clock)
    double total_ms = 0.0;   // host wall clock from first enqueue to clFinish
};

struct Measurement {
    std::vector<float> output;
    std::vector<Sample> samples;
    std::string kernel_file;
    std::string kernel_name;
    std::string work_group;     // e.g. "16x16", or "driver" when left to the runtime
    std::size_t passes = 1;     // kernel enqueues per repetition
    double flops = 0.0;         // useful floating-point operations
    double request_bytes = 0.0;   // __global bytes the kernel source reads and writes
    double footprint_bytes = 0.0; // distinct __global bytes touched
    double transfer_bytes = 0.0;  // host<->device bytes per repetition
    double error_ops = 0.0;     // longest rounding chain, used to scale the tolerance
    std::string note;           // e.g. a work-group size that had to be reduced
};

enum class Variant { Naive, Local };

struct Tuning {
    std::size_t matmul_tile = 16;
    std::size_t conv1d_group = 256;
    std::size_t conv2d_tile = 32;
    std::size_t reduce_group = 256;
    int reps = 5;  // measured repetitions; one extra warm-up run is discarded
};

Measurement run_matmul(Runtime& rt, Variant v, const std::vector<float>& a,
                       const std::vector<float>& b, std::size_t n, const Tuning& t);
Measurement run_conv1d(Runtime& rt, Variant v, const std::vector<float>& src,
                       const std::vector<float>& w, const Tuning& t);
Measurement run_conv2d(Runtime& rt, Variant v, const std::vector<float>& src, std::size_t width,
                       std::size_t height, const std::vector<float>& w, std::size_t radius,
                       const Tuning& t);
Measurement run_reduction(Runtime& rt, Variant v, const std::vector<float>& src, const Tuning& t);

// Measured roofline ceilings of the device.
struct Calibration {
    double peak_gflops = 0.0;
    double bandwidth_gbps = 0.0;
    double balance() const { return bandwidth_gbps > 0.0 ? peak_gflops / bandwidth_gbps : 0.0; }
};
Calibration calibrate(Runtime& rt);

}  // namespace hcb
