// Self-contained unit and kernel-correctness tests (no framework needed).
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/analysis.hpp"
#include "../src/cl_runtime.hpp"
#include "../src/json_writer.hpp"
#include "../src/reference.hpp"
#include "../src/report.hpp"
#include "../src/suite.hpp"
#include "../src/workloads.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "    FAILED: " << what << '\n';
    }
}

template <typename E>
void expect_throws(const std::function<void()>& f, const std::string& what) {
    try {
        f();
    } catch (const E&) {
        expect(true, what);
        return;
    } catch (const std::exception& e) {
        expect(false, what + " (threw a different error: " + e.what() + ")");
        return;
    }
    expect(false, what + " (did not throw)");
}

using Floats = std::vector<float>;
using hcb::Variant;

// Signed data exposes sign and orientation bugs that positive data can hide.
Floats signed_vector(std::size_t n, std::uint32_t seed) {
    Floats v = hcb::random_vector(n, seed);
    for (float& x : v) x = 2.0f * (x - 0.6f);
    return v;
}

hcb::Tuning fast_tuning() {
    hcb::Tuning t;
    t.reps = 1;
    return t;
}

const char* name(Variant v) { return v == Variant::Naive ? "naive" : "local"; }

void expect_close(const Floats& got, const Floats& want, double tol, const std::string& what) {
    const auto e = hcb::reference::compare(got, want);
    expect(e.max_abs <= tol, what + ": max abs error " + std::to_string(e.max_abs));
}

// --- Host-only tests ----------------------------------------------------------

void test_reference() {
    expect(hcb::reference::matmul({1, 2, 3, 4}, {5, 6, 7, 8}, 2) == Floats({19, 22, 43, 50}),
           "2x2 matmul by hand");
    // Impulse response: true convolution reproduces the filter unflipped.
    expect(hcb::reference::conv1d({0, 0, 1, 0, 0}, {1, 2, 3}) == Floats({0, 1, 2, 3, 0}),
           "conv1d impulse");
    expect(hcb::reference::conv1d({1, 2, 3}, {0, 0, 1}) == Floats({1, 1, 2}), "conv1d clamps edges");
    expect(hcb::reference::conv2d({0, 0, 0, 0, 1, 0, 0, 0, 0}, 3, 3, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 1) ==
               Floats({1, 2, 3, 4, 5, 6, 7, 8, 9}),
           "conv2d impulse");
    expect(hcb::reference::reduce_sum({1.5f, -0.5f, 4.0f}) == 5.0f, "sum");
}

void test_compare() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto e = hcb::reference::compare({1.0f, 2.5f}, {1.0f, 2.0f});
    expect(e.max_abs == 0.5 && e.max_rel == 0.25, "abs and rel error");
    expect(std::isinf(hcb::reference::compare({nan}, {1.0f}).max_rel), "NaN is an infinite error");
    expect(std::isinf(hcb::reference::compare({1.0f}, {1.0f, 2.0f}).max_abs), "length mismatch");
}

void test_json() {
    hcb::JsonWriter j;
    j.begin_object().field("s", "a\"b\\c\n\x01").field("inf", INFINITY).field("b", true).field("n", 3);
    j.key("e").begin_array().end_array().end_object();
    expect(j.str() == "{\n  \"s\": \"a\\\"b\\\\c\\n\\u0001\",\n  \"inf\": null,\n  \"b\": true,\n"
                      "  \"n\": 3,\n  \"e\": []\n}",
           "escaping, null and nesting");
}

void test_args() {
    const auto c = hcb::parse_args({"--device", "gpu", "--workload", "matmul", "--sizes", "64,32,64",
                                    "--tile", "8", "--reps", "2"});
    expect(c.device == hcb::DeviceKind::Gpu && c.tuning.matmul_tile == 8 && c.tuning.reps == 2,
           "options parsed");
    expect(c.sizes == std::vector<std::size_t>({32, 64}), "sizes sorted and unique");
    const std::vector<std::vector<std::string>> bad = {
        {"--device", "tpu"},       {"--device"},          {"--tile", "0"},
        {"--tile", "8x"},          {"--reps", "-1"},      {"--bogus"},
        {"--sizes", "64"},         {"--workload", "fft"}, {"--workload", ""},
        {"--workload", "matmul", "--sizes", "100000"},
    };
    for (const auto& args : bad) {
        expect_throws<std::invalid_argument>([&] { hcb::parse_args(args); },
                                             "rejects " + args.front() + " " + args.back());
    }
}

void test_analysis() {
    std::vector<hcb::Sample> s(4);
    s[0].total_ms = 9;
    s[1].total_ms = 1;
    s[2].total_ms = 3;
    s[3].total_ms = 5;
    expect(hcb::median_sample(s) == 2, "lower median sample");

    hcb::Calibration cal;
    cal.peak_gflops = 100;
    cal.bandwidth_gbps = 10;  // balance 10 flop/byte
    hcb::DeviceInfo dev;
    dev.global_cache_bytes = 1000;
    const auto bound = [&](double req, double foot, double gbps, double bytes) {
        return hcb::classify(req, foot, gbps, bytes, cal, dev).bound;
    };
    expect(bound(0.1, 5, 1, 10) == "memory-bound", "low footprint intensity");
    expect(bound(20, 50, 1, 1e6) == "compute-bound", "high request intensity");
    expect(bound(1, 50, 1, 500) == "compute-bound", "fits in cache");
    expect(bound(1, 50, 1, 1e6) == "memory-bound", "overflows cache");
    expect(bound(1, 50, 40, 1e6) == "compute-bound", "cache-served beyond memory bandwidth");

    hcb::Measurement m;
    m.samples = {{1.0, 6.0, 1.0, 10.0}};
    m.flops = 12e6;
    m.request_bytes = 6e6;
    m.footprint_bytes = 1e6;
    m.transfer_bytes = 4e6;
    hcb::Result r;
    hcb::derive(r, m, {}, 20.0, cal, dev);
    expect(std::fabs(r.gflops - 2.0) < 1e-9 && std::fabs(r.request_gbps - 1.0) < 1e-9, "rates");
    expect(std::fabs(r.transfer_gbps - 2.0) < 1e-9 && r.overhead_ms == 2.0, "transfer and overhead");
    expect(r.speedup_total == 2.0 && r.request_intensity == 2.0 && r.passed, "speedup and intensity");
    std::vector<hcb::Result> rs{r};
    hcb::explain(rs, dev);
    expect(rs[0].explanation.size() >= 3 && rs[0].explanation[0].find("60%") != std::string::npos,
           "explanation cites the measured kernel share");
}

// --- Kernel tests ---------------------------------------------------------------

void test_matmul(hcb::Runtime& rt) {
    for (const std::size_t n : {1u, 7u, 16u, 33u, 100u}) {
        const Floats a = signed_vector(n * n, 1);
        const Floats b = signed_vector(n * n, 2);
        const Floats want = hcb::reference::matmul(a, b, n);
        hcb::Tuning t = fast_tuning();
        expect_close(run_matmul(rt, Variant::Naive, a, b, n, t).output, want, 1e-4,
                     "naive n=" + std::to_string(n));
        for (const std::size_t tile : {1u, 4u, 5u, 16u, 32u}) {
            t.matmul_tile = tile;
            expect_close(run_matmul(rt, Variant::Local, a, b, n, t).output, want, 1e-4,
                         "tiled n=" + std::to_string(n) + " tile=" + std::to_string(tile));
        }
    }
}

void test_conv1d(hcb::Runtime& rt) {
    for (const std::size_t n : {1u, 5u, 256u, 1000u}) {
        for (const std::size_t radius : {0u, 1u, 16u, 40u}) {  // radius may exceed n and the group
            const Floats src = signed_vector(n, 3);
            const Floats w = signed_vector(2 * radius + 1, 4);
            const Floats want = hcb::reference::conv1d(src, w);
            for (const std::size_t group : {8u, 256u}) {
                hcb::Tuning t = fast_tuning();
                t.conv1d_group = group;
                for (const Variant v : {Variant::Naive, Variant::Local}) {
                    expect_close(run_conv1d(rt, v, src, w, t).output, want, 1e-4,
                                 std::string(name(v)) + " n=" + std::to_string(n) + " r=" +
                                     std::to_string(radius) + " group=" + std::to_string(group));
                }
            }
        }
    }
}

void test_conv2d(hcb::Runtime& rt) {
    const std::vector<std::pair<std::size_t, std::size_t>> shapes = {{1, 1}, {5, 3}, {32, 32}, {70, 41}};
    for (const auto& [w, h] : shapes) {
        for (const std::size_t radius : {0u, 1u, 3u, 6u}) {
            const Floats src = signed_vector(w * h, 5);
            const Floats f = signed_vector((2 * radius + 1) * (2 * radius + 1), 6);
            const Floats want = hcb::reference::conv2d(src, w, h, f, radius);
            for (const std::size_t tile : {4u, 32u}) {
                hcb::Tuning t = fast_tuning();
                t.conv2d_tile = tile;
                for (const Variant v : {Variant::Naive, Variant::Local}) {
                    expect_close(run_conv2d(rt, v, src, w, h, f, radius, t).output, want, 1e-4,
                                 std::string(name(v)) + " " + std::to_string(w) + "x" +
                                     std::to_string(h) + " r=" + std::to_string(radius) +
                                     " tile=" + std::to_string(tile));
                }
            }
        }
    }
}

void test_reduction(hcb::Runtime& rt) {
    for (const std::size_t n : {1u, 2u, 3u, 255u, 257u, 1000u, 65537u, 1048576u}) {
        // Small integers sum exactly in float, so any dropped or doubled element shows.
        Floats src(n);
        for (std::size_t i = 0; i < n; ++i) src[i] = static_cast<float>(i % 7);
        const Floats want = {hcb::reference::reduce_sum(src)};
        for (const std::size_t group : {1u, 64u, 100u, 256u}) {
            hcb::Tuning t = fast_tuning();
            t.reduce_group = group;
            for (const Variant v : {Variant::Naive, Variant::Local}) {
                expect_close(run_reduction(rt, v, src, t).output, want, 0.0,
                             std::string(name(v)) + " n=" + std::to_string(n) +
                                 " group=" + std::to_string(group));
            }
        }
    }
}

void test_profiling(hcb::Runtime& rt) {
    const std::size_t n = 128;
    const Floats a = hcb::random_vector(n * n, 1);
    hcb::Tuning t = fast_tuning();
    t.reps = 3;
    const auto m = run_matmul(rt, Variant::Naive, a, a, n, t);
    expect(m.samples.size() == 3, "warm-up is discarded");
    for (const auto& s : m.samples) {
        expect(s.h2d_ms > 0 && s.kernel_ms > 0 && s.d2h_ms > 0, "every phase has a duration");
        expect(s.h2d_ms + s.kernel_ms + s.d2h_ms <= s.total_ms * 1.05 + 0.05, "phases fit the total");
    }
}

void test_build_failure(hcb::Runtime& rt) {
    try {
        rt.kernel_from_source("broken.cl", "__kernel void f() { undeclared_name = 1; }", "f");
        expect(false, "broken kernel must not build");
    } catch (const hcb::BuildError& e) {
        expect(e.log().find("undeclared_name") != std::string::npos, "build log names the culprit");
    }
    expect_throws<hcb::ClError>(
        [&] { rt.kernel_from_source("ok.cl", "__kernel void f() {}", "missing"); }, "missing kernel name");
    expect_throws<std::runtime_error>([&] { rt.kernel("nope.cl", "f"); }, "missing kernel file");
}

void test_limits_and_fallback(hcb::Runtime& rt) {
    // A tile the device cannot hold is reduced, and the result stays correct.
    hcb::Tuning t = fast_tuning();
    t.matmul_tile = 1024;
    const Floats a = hcb::random_vector(32 * 32, 9);
    const auto m = run_matmul(rt, Variant::Local, a, a, 32, t);
    expect(!m.note.empty(), "oversized tile is reported");
    expect_close(m.output, hcb::reference::matmul(a, a, 32), 1e-3, "reduced tile result");

    const auto gpu = hcb::select_device(hcb::DeviceKind::Gpu);
    expect(gpu.device != nullptr, "GPU request yields a device");
    expect((hcb::query_device(gpu).type == "GPU") == gpu.note.empty(), "fallback carries a note");
}

void test_suite_report(hcb::Runtime& rt) {
    const auto cfg = hcb::parse_args({"--workload", "reduction", "--sizes", "1024", "--reps", "1"});
    const auto r = hcb::run_suite(rt, cfg, [](const std::string&) {});
    expect(r.all_passed() && r.results.size() == 2, "suite verifies both variants");
    expect(r.calibration.peak_gflops > 0 && r.calibration.bandwidth_gbps > 0, "calibration is positive");
    const std::string json = hcb::to_json(r, cfg);
    expect(json.find("reduce_local_tree(__global") != std::string::npos, "JSON embeds kernel source");
    const std::string csv = hcb::to_csv(r);
    std::size_t lines = 0;
    for (const char c : csv) lines += c == '\n';
    expect(lines == 3, "CSV has a header and two rows");
}

}  // namespace

int main() {
    int failed_tests = 0;
    const auto test = [&](const char* title, const std::function<void()>& body) {
        const int before = g_failures;
        try {
            body();
        } catch (const hcb::BuildError& e) {
            expect(false, std::string(e.what()) + "\n" + e.log());
        } catch (const std::exception& e) {
            expect(false, std::string("unexpected exception: ") + e.what());
        }
        const bool ok = g_failures == before;
        failed_tests += ok ? 0 : 1;
        std::cout << (ok ? "[ ok ] " : "[FAIL] ") << title << std::endl;
    };

    test("CPU reference", test_reference);
    test("error metrics", test_compare);
    test("JSON writer", test_json);
    test("argument parsing", test_args);
    test("analysis and classification", test_analysis);

    try {
        hcb::Runtime rt(hcb::select_device(hcb::DeviceKind::Default), "kernels");
        std::cout << "       device: " << rt.info().name << '\n';
        test("matmul kernels", [&] { test_matmul(rt); });
        test("conv1d kernels", [&] { test_conv1d(rt); });
        test("conv2d kernels", [&] { test_conv2d(rt); });
        test("reduction kernels", [&] { test_reduction(rt); });
        test("event profiling", [&] { test_profiling(rt); });
        test("build failures", [&] { test_build_failure(rt); });
        test("device limits and GPU fallback", [&] { test_limits_and_fallback(rt); });
        test("suite and reports", [&] { test_suite_report(rt); });
    } catch (const std::exception& e) {
        expect(false, std::string("OpenCL setup: ") + e.what());
        ++failed_tests;
    }

    std::cout << g_checks << " checks, " << g_failures << " failures\n";
    return failed_tests == 0 ? 0 : 1;
}
