// Single-threaded CPU reference implementations and result comparison.
#pragma once

#include <cstddef>
#include <vector>

namespace hcb::reference {

// Row-major N x N product using the cache-friendly i-k-j loop order.
std::vector<float> matmul(const std::vector<float>& a, const std::vector<float>& b, std::size_t n);

// "Same"-size true convolution with clamp-to-edge boundary. `w` has odd length
// (1D) or odd side length stored row-major (2D).
std::vector<float> conv1d(const std::vector<float>& src, const std::vector<float>& w);
std::vector<float> conv2d(const std::vector<float>& src, std::size_t width, std::size_t height,
                          const std::vector<float>& w, std::size_t radius);

// Sum accumulated in double precision, so it doubles as the accuracy reference.
float reduce_sum(const std::vector<float>& src);

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;  // |got - want| / max(|want|, 1e-6)
};

// Mismatched lengths or non-finite differences yield infinite errors.
ErrorStats compare(const std::vector<float>& got, const std::vector<float>& want);

}  // namespace hcb::reference
