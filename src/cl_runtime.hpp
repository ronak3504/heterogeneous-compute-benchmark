// Thin RAII layer over the OpenCL 1.2 C API: device selection, program builds
// with readable logs, buffers, kernels and profiled events.
#pragma once

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>

#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace hcb {

const char* cl_error_name(cl_int code);

class ClError : public std::runtime_error {
public:
    ClError(const std::string& what, cl_int code);
    cl_int code() const { return code_; }

private:
    cl_int code_;
};

// Thrown when a program fails to compile; carries the compiler's build log.
class BuildError : public ClError {
public:
    BuildError(const std::string& name, cl_int code, std::string log);
    const std::string& log() const { return log_; }

private:
    std::string log_;
};

inline void check(cl_int code, const char* what) {
    if (code != CL_SUCCESS) throw ClError(what, code);
}

// Releases any OpenCL object handle.
struct ClReleaser {
    void operator()(cl_context h) const { clReleaseContext(h); }
    void operator()(cl_command_queue h) const { clReleaseCommandQueue(h); }
    void operator()(cl_program h) const { clReleaseProgram(h); }
    void operator()(cl_kernel h) const { clReleaseKernel(h); }
    void operator()(cl_mem h) const { clReleaseMemObject(h); }
    void operator()(cl_event h) const { clReleaseEvent(h); }
};

// cl_* handles are pointers to opaque structs, so unique_ptr models them.
template <typename Handle>
using Unique = std::unique_ptr<std::remove_pointer_t<Handle>, ClReleaser>;

struct DeviceInfo {
    std::string platform;
    std::string platform_version;
    std::string name;
    std::string vendor;
    std::string version;
    std::string driver;
    std::string type;  // "CPU", "GPU", "ACCELERATOR" or "OTHER"
    cl_uint compute_units = 0;
    cl_uint clock_mhz = 0;
    cl_ulong global_mem_bytes = 0;
    cl_ulong max_alloc_bytes = 0;
    cl_ulong global_cache_bytes = 0;
    cl_uint cache_line_bytes = 0;
    cl_ulong local_mem_bytes = 0;
    bool local_mem_dedicated = false;  // CL_LOCAL as opposed to CL_GLOBAL
    std::size_t max_work_group_size = 0;
    std::vector<std::size_t> max_work_item_sizes;
    std::size_t timer_resolution_ns = 0;
};

enum class DeviceKind { Default, Cpu, Gpu };

struct DeviceChoice {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    std::string note;  // non-empty when the request could not be honoured
};

// All devices on all platforms. Empty when no OpenCL driver is installed.
std::vector<DeviceChoice> enumerate_devices();

// Picks a device; falls back to any available one (with a note) when the
// requested kind is absent. Throws std::runtime_error when there is none.
DeviceChoice select_device(DeviceKind kind);

DeviceInfo query_device(const DeviceChoice& choice);

struct ProgramRecord {
    std::string file;
    std::string options;
    std::string source;
    std::string log;
};

// Accumulates the device-clock duration of completed commands.
class Profiled {
public:
    cl_event* next();  // slot to pass as an enqueue call's event argument
    double total_ms() const;
    std::size_t count() const { return events_.size(); }

private:
    void adopt() const;
    mutable cl_event pending_ = nullptr;
    mutable std::vector<Unique<cl_event>> events_;

public:
    Profiled() = default;
    ~Profiled();
    Profiled(const Profiled&) = delete;
    Profiled& operator=(const Profiled&) = delete;
};

// Placeholder argument that reserves __local memory.
struct LocalMem {
    std::size_t bytes;
};

class Kernel {
public:
    explicit Kernel(Unique<cl_kernel> k) : kernel_(std::move(k)) {}

    template <typename... Args>
    void set_args(const Args&... args) {
        cl_uint index = 0;
        (set_arg(index++, args), ...);
    }
    cl_kernel get() const { return kernel_.get(); }

private:
    void set_arg(cl_uint i, const LocalMem& m) {
        check(clSetKernelArg(get(), i, m.bytes, nullptr), "clSetKernelArg(local)");
    }
    void set_arg(cl_uint i, const Unique<cl_mem>& m) {
        cl_mem raw = m.get();
        check(clSetKernelArg(get(), i, sizeof(raw), &raw), "clSetKernelArg(buffer)");
    }
    template <typename T>
    std::enable_if_t<std::is_arithmetic_v<T>> set_arg(cl_uint i, const T& v) {
        check(clSetKernelArg(get(), i, sizeof(v), &v), "clSetKernelArg(value)");
    }

    Unique<cl_kernel> kernel_;
};

// One device, its context and an in-order profiling queue.
class Runtime {
public:
    Runtime(const DeviceChoice& choice, std::string kernel_dir);

    const DeviceInfo& info() const { return info_; }
    const std::string& note() const { return note_; }

    // Compiles on first use; programs are cached per (file, options).
    Kernel kernel(const std::string& file, const std::string& name,
                  const std::string& options = "");
    Kernel kernel_from_source(const std::string& label, const std::string& source,
                              const std::string& name, const std::string& options = "");

    Unique<cl_mem> buffer(cl_mem_flags flags, std::size_t bytes);
    void write(const Unique<cl_mem>& dst, const std::vector<float>& src, Profiled& prof);
    void read(const Unique<cl_mem>& src, float* dst, std::size_t count, Profiled& prof);
    // An empty `local` lets the driver choose the work-group size.
    void run(const Kernel& k, const std::vector<std::size_t>& global,
             const std::vector<std::size_t>& local, Profiled& prof);
    void finish();

    std::size_t kernel_work_group_limit(const Kernel& k) const;
    std::vector<ProgramRecord> programs() const;

private:
    struct Built {
        ProgramRecord record;
        Unique<cl_program> program;
    };
    const Built& build(const std::string& label, const std::string& source,
                       const std::string& options);

    cl_device_id device_;
    std::string note_;
    std::string kernel_dir_;
    DeviceInfo info_;
    // Declaration order matters: programs and queue go before the context.
    Unique<cl_context> context_;
    Unique<cl_command_queue> queue_;
    std::map<std::string, Built> programs_;
};

}  // namespace hcb
