#include "reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hcb::reference {

std::vector<float> matmul(const std::vector<float>& a, const std::vector<float>& b, std::size_t n) {
    std::vector<float> c(n * n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        float* out = &c[i * n];
        for (std::size_t k = 0; k < n; ++k) {
            const float aik = a[i * n + k];
            const float* row = &b[k * n];
            for (std::size_t j = 0; j < n; ++j) out[j] += aik * row[j];
        }
    }
    return c;
}

std::vector<float> conv1d(const std::vector<float>& src, const std::vector<float>& w) {
    const auto n = static_cast<std::ptrdiff_t>(src.size());
    const auto r = static_cast<std::ptrdiff_t>(w.size() / 2);
    std::vector<float> dst(src.size());
    for (std::ptrdiff_t x = 0; x < n; ++x) {
        float acc = 0.0f;
        for (std::ptrdiff_t k = -r; k <= r; ++k) {
            const std::ptrdiff_t s = std::clamp<std::ptrdiff_t>(x - k, 0, n - 1);
            acc += w[static_cast<std::size_t>(k + r)] * src[static_cast<std::size_t>(s)];
        }
        dst[static_cast<std::size_t>(x)] = acc;
    }
    return dst;
}

std::vector<float> conv2d(const std::vector<float>& src, std::size_t width, std::size_t height,
                          const std::vector<float>& w, std::size_t radius) {
    const auto wd = static_cast<std::ptrdiff_t>(width);
    const auto ht = static_cast<std::ptrdiff_t>(height);
    const auto r = static_cast<std::ptrdiff_t>(radius);
    const std::ptrdiff_t d = 2 * r + 1;
    std::vector<float> dst(src.size());
    for (std::ptrdiff_t y = 0; y < ht; ++y) {
        for (std::ptrdiff_t x = 0; x < wd; ++x) {
            float acc = 0.0f;
            for (std::ptrdiff_t j = -r; j <= r; ++j) {
                const std::ptrdiff_t sy = std::clamp<std::ptrdiff_t>(y - j, 0, ht - 1);
                for (std::ptrdiff_t i = -r; i <= r; ++i) {
                    const std::ptrdiff_t sx = std::clamp<std::ptrdiff_t>(x - i, 0, wd - 1);
                    acc += w[static_cast<std::size_t>((j + r) * d + i + r)] *
                           src[static_cast<std::size_t>(sy * wd + sx)];
                }
            }
            dst[static_cast<std::size_t>(y * wd + x)] = acc;
        }
    }
    return dst;
}

float reduce_sum(const std::vector<float>& src) {
    double acc = 0.0;
    for (float v : src) acc += static_cast<double>(v);
    return static_cast<float>(acc);
}

ErrorStats compare(const std::vector<float>& got, const std::vector<float>& want) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (got.size() != want.size()) return {inf, inf};
    ErrorStats e;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double w = want[i];
        const double abs = std::fabs(static_cast<double>(got[i]) - w);
        if (!std::isfinite(abs)) return {inf, inf};
        e.max_abs = std::max(e.max_abs, abs);
        e.max_rel = std::max(e.max_rel, abs / std::max(std::fabs(w), 1e-6));
    }
    return e;
}

}  // namespace hcb::reference
