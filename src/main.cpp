#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "report.hpp"
#include "suite.hpp"

namespace {

int run(const hcb::Config& cfg) {
    if (cfg.list_devices) {
        const auto devices = hcb::enumerate_devices();
        if (devices.empty()) std::cout << "No OpenCL devices found.\n";
        for (const auto& d : devices) std::cout << hcb::device_text(hcb::query_device(d)) << '\n';
        return 0;
    }

    hcb::Runtime rt(hcb::select_device(cfg.device), cfg.kernel_dir);
    if (!rt.note().empty()) std::cerr << "warning: " << rt.note() << '\n';
    std::cout << hcb::device_text(rt.info()) << std::flush;

    const hcb::RunReport report =
        hcb::run_suite(rt, cfg, [](const std::string& s) { std::cerr << "... " << s << '\n'; });

    std::cout << "Calibration   : " << report.calibration.peak_gflops << " GFLOP/s peak, "
              << report.calibration.bandwidth_gbps << " GB/s triad, balance "
              << report.calibration.balance() << " flop/byte\n"
              << hcb::to_table(report);

    if (cfg.save) {
        const std::string base = cfg.out_dir + "/" + report.run_id;
        hcb::write_file(base + ".csv", hcb::to_csv(report));
        hcb::write_file(base + ".json", hcb::to_json(report, cfg));
        std::cout << "\nSaved " << base << ".json and .csv\n";
    }
    if (!report.all_passed()) {
        std::cerr << "error: at least one kernel disagreed with the CPU reference\n";
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const hcb::Config cfg = hcb::parse_args(std::vector<std::string>(argv + 1, argv + argc));
        if (cfg.help) {
            std::cout << hcb::usage();
            return 0;
        }
        return run(cfg);
    } catch (const hcb::BuildError& e) {
        std::cerr << "error: " << e.what() << "\n--- OpenCL build log ---\n" << e.log() << '\n';
    } catch (const std::invalid_argument& e) {
        std::cerr << "error: " << e.what() << "\nRun with --help for usage.\n";
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
    }
    return 2;
}
