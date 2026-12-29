// Minimal streaming JSON writer: handles commas, escaping and non-finite numbers.
#pragma once

#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace hcb {

class JsonWriter {
public:
    JsonWriter& begin_object() { return open('{'); }
    JsonWriter& end_object() { return close('}'); }
    JsonWriter& begin_array() { return open('['); }
    JsonWriter& end_array() { return close(']'); }

    JsonWriter& key(std::string_view k) {
        separate();
        quote(k);
        out_ += ": ";
        after_key_ = true;
        return *this;
    }

    JsonWriter& value(std::string_view s) {
        separate();
        quote(s);
        return *this;
    }
    JsonWriter& value(const char* s) { return value(std::string_view(s)); }

    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    JsonWriter& value(T v) {
        separate();
        if constexpr (std::is_same_v<T, bool>) {
            out_ += v ? "true" : "false";
        } else if constexpr (std::is_floating_point_v<T>) {
            char buf[40];
            std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
            out_ += std::isfinite(v) ? buf : "null";
        } else {
            out_ += std::to_string(v);
        }
        return *this;
    }

    template <typename T>
    JsonWriter& field(std::string_view k, const T& v) {
        return key(k).value(v);
    }

    const std::string& str() const { return out_; }

private:
    JsonWriter& open(char c) {
        separate();
        out_ += c;
        has_items_.push_back(false);
        return *this;
    }

    JsonWriter& close(char c) {
        const bool had = has_items_.back();
        has_items_.pop_back();
        if (had) newline();
        out_ += c;
        return *this;
    }

    void separate() {
        if (after_key_) {
            after_key_ = false;
            return;
        }
        if (has_items_.empty()) return;
        if (has_items_.back()) out_ += ',';
        has_items_.back() = true;
        newline();
    }

    void newline() {
        out_ += '\n';
        out_.append(has_items_.size() * 2, ' ');
    }

    void quote(std::string_view s) {
        out_ += '"';
        for (const char c : s) {
            const auto u = static_cast<unsigned char>(c);
            if (c == '"' || c == '\\') {
                out_ += '\\';
                out_ += c;
            } else if (c == '\n') {
                out_ += "\\n";
            } else if (c == '\t') {
                out_ += "\\t";
            } else if (u < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", u);
                out_ += buf;
            } else {
                out_ += c;
            }
        }
        out_ += '"';
    }

    std::string out_;
    std::vector<bool> has_items_;
    bool after_key_ = false;
};

}  // namespace hcb
