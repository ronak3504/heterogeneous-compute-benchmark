// Renders a finished run as a console table, CSV and JSON.
#pragma once

#include <string>

#include "suite.hpp"

namespace hcb {

std::string device_text(const DeviceInfo& d);
std::string to_table(const RunReport& r);
std::string to_csv(const RunReport& r);
std::string to_json(const RunReport& r, const Config& cfg);

// Writes via a temporary file and rename, so readers never see partial output.
void write_file(const std::string& path, const std::string& content);

}  // namespace hcb
