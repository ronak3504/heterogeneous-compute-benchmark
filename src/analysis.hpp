// Derives metrics, a compute/memory-bound verdict and plain-language
// explanations from raw measurements. Pure functions, no OpenCL calls.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "reference.hpp"
#include "workloads.hpp"

namespace hcb {

struct Result {
    std::string workload;  // matmul | conv1d | conv2d | reduction
    std::string variant;   // naive | local
    std::string kernel_file;
    std::string kernel_name;
    std::size_t size = 0;    // N (matmul), side (conv2d) or element count
    std::string size_label;
    std::string work_group;
    std::size_t passes = 1;
    std::string note;

    Sample timing;  // the repetition with the median total time
    double overhead_ms = 0.0;
    double total_min_ms = 0.0;
    double total_max_ms = 0.0;
    double kernel_min_ms = 0.0;
    double kernel_max_ms = 0.0;
    double cpu_ref_ms = 0.0;

    double flops = 0.0;
    double request_bytes = 0.0;
    double footprint_bytes = 0.0;
    double transfer_bytes = 0.0;
    double request_intensity = 0.0;    // flop per __global byte the source requests
    double footprint_intensity = 0.0;  // flop per distinct byte (perfect cache)
    double gflops = 0.0;
    double request_gbps = 0.0;
    double transfer_gbps = 0.0;
    double cpu_ref_gflops = 0.0;
    double speedup_kernel = 0.0;
    double speedup_total = 0.0;
    double roof_gflops = 0.0;
    double roof_fraction = 0.0;
    std::string bound;        // "compute-bound" | "memory-bound"
    std::string bound_basis;  // why that verdict was reached

    reference::ErrorStats error;
    double tolerance = 0.0;
    bool passed = false;
    std::vector<std::string> explanation;
};

// Index of the sample with the median total time (lower median).
std::size_t median_sample(const std::vector<Sample>& samples);

struct BoundVerdict {
    std::string bound;
    std::string basis;
};
BoundVerdict classify(double request_intensity, double footprint_intensity, double request_gbps,
                      double footprint_bytes, const Calibration& cal, const DeviceInfo& dev);

// Fills every derived field except `explanation`.
void derive(Result& r, const Measurement& m, const reference::ErrorStats& err, double cpu_ref_ms,
            const Calibration& cal, const DeviceInfo& dev);

// Writes explanations; needs all results so variants can be compared.
void explain(std::vector<Result>& results, const DeviceInfo& dev);

std::string format_bytes(double bytes);

}  // namespace hcb
