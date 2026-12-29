#include "cl_runtime.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <utility>

namespace hcb {
namespace {

constexpr cl_int kPlatformNotFound = -1001;  // CL_PLATFORM_NOT_FOUND_KHR

std::string trim(std::string s) {
    const char* ws = " \t\r\n";
    s.erase(std::min(s.find_last_not_of(std::string(ws) + '\0') + 1, s.size()));
    s.erase(0, std::min(s.find_first_not_of(ws), s.size()));
    return s;
}

template <typename Query>
std::string query_string(Query&& query) {
    std::size_t size = 0;
    check(query(0, nullptr, &size), "query string length");
    std::string s(size, '\0');
    if (size > 0) check(query(size, s.data(), nullptr), "query string");
    if (const auto nul = s.find('\0'); nul != std::string::npos) s.resize(nul);
    return trim(s);
}

std::string device_string(cl_device_id d, cl_device_info what) {
    return query_string([&](std::size_t n, void* p, std::size_t* out) {
        return clGetDeviceInfo(d, what, n, p, out);
    });
}

std::string platform_string(cl_platform_id p, cl_platform_info what) {
    return query_string([&](std::size_t n, void* v, std::size_t* out) {
        return clGetPlatformInfo(p, what, n, v, out);
    });
}

template <typename T>
T device_value(cl_device_id d, cl_device_info what) {
    T v{};
    check(clGetDeviceInfo(d, what, sizeof(v), &v, nullptr), "clGetDeviceInfo");
    return v;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open kernel file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

const char* cl_error_name(cl_int code) {
    switch (code) {
#define HCB_CASE(x) case x: return #x
        HCB_CASE(CL_SUCCESS);
        HCB_CASE(CL_DEVICE_NOT_FOUND);
        HCB_CASE(CL_DEVICE_NOT_AVAILABLE);
        HCB_CASE(CL_COMPILER_NOT_AVAILABLE);
        HCB_CASE(CL_MEM_OBJECT_ALLOCATION_FAILURE);
        HCB_CASE(CL_OUT_OF_RESOURCES);
        HCB_CASE(CL_OUT_OF_HOST_MEMORY);
        HCB_CASE(CL_PROFILING_INFO_NOT_AVAILABLE);
        HCB_CASE(CL_BUILD_PROGRAM_FAILURE);
        HCB_CASE(CL_INVALID_VALUE);
        HCB_CASE(CL_INVALID_DEVICE);
        HCB_CASE(CL_INVALID_BUFFER_SIZE);
        HCB_CASE(CL_INVALID_BUILD_OPTIONS);
        HCB_CASE(CL_INVALID_KERNEL_NAME);
        HCB_CASE(CL_INVALID_ARG_INDEX);
        HCB_CASE(CL_INVALID_ARG_VALUE);
        HCB_CASE(CL_INVALID_ARG_SIZE);
        HCB_CASE(CL_INVALID_KERNEL_ARGS);
        HCB_CASE(CL_INVALID_WORK_DIMENSION);
        HCB_CASE(CL_INVALID_WORK_GROUP_SIZE);
        HCB_CASE(CL_INVALID_WORK_ITEM_SIZE);
        HCB_CASE(CL_INVALID_GLOBAL_WORK_SIZE);
#undef HCB_CASE
        case kPlatformNotFound: return "CL_PLATFORM_NOT_FOUND_KHR";
        default: return "OpenCL error";
    }
}

ClError::ClError(const std::string& what, cl_int code)
    : std::runtime_error(what + ": " + cl_error_name(code) + " (" + std::to_string(code) + ")"),
      code_(code) {}

BuildError::BuildError(const std::string& name, cl_int code, std::string log)
    : ClError("building " + name + " failed", code), log_(std::move(log)) {}

std::vector<DeviceChoice> enumerate_devices() {
    cl_uint count = 0;
    const cl_int rc = clGetPlatformIDs(0, nullptr, &count);
    if (rc == kPlatformNotFound || (rc == CL_SUCCESS && count == 0)) return {};
    check(rc, "clGetPlatformIDs");
    std::vector<cl_platform_id> platforms(count);
    check(clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");

    std::vector<DeviceChoice> out;
    for (cl_platform_id p : platforms) {
        cl_uint n = 0;
        // A platform without usable devices is skipped rather than fatal.
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &n) != CL_SUCCESS || n == 0) continue;
        std::vector<cl_device_id> ids(n);
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, n, ids.data(), nullptr) != CL_SUCCESS) continue;
        for (cl_device_id d : ids) out.push_back({p, d, ""});
    }
    return out;
}

DeviceChoice select_device(DeviceKind kind) {
    std::vector<DeviceChoice> all = enumerate_devices();
    all.erase(std::remove_if(all.begin(), all.end(),
                             [](const DeviceChoice& c) {
                                 return !device_value<cl_bool>(c.device, CL_DEVICE_AVAILABLE) ||
                                        !device_value<cl_bool>(c.device, CL_DEVICE_COMPILER_AVAILABLE);
                             }),
              all.end());
    if (all.empty()) {
        throw std::runtime_error(
            "no usable OpenCL device found. Install a driver; on WSL or a machine without a GPU, "
            "PoCL runs OpenCL on the CPU: sudo apt install pocl-opencl-icd ocl-icd-opencl-dev");
    }
    const auto pick = [&](cl_device_type wanted) {
        return std::find_if(all.begin(), all.end(), [&](const DeviceChoice& c) {
            return (device_value<cl_device_type>(c.device, CL_DEVICE_TYPE) & wanted) != 0;
        });
    };
    if (kind == DeviceKind::Default) {
        const auto it = pick(CL_DEVICE_TYPE_DEFAULT);
        return it != all.end() ? *it : all.front();
    }
    const bool gpu = kind == DeviceKind::Gpu;
    const auto it = pick(gpu ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_CPU);
    if (it != all.end()) return *it;
    DeviceChoice fallback = all.front();
    fallback.note = std::string("no OpenCL ") + (gpu ? "GPU" : "CPU") +
                    " device found; fell back to " + device_string(fallback.device, CL_DEVICE_NAME);
    return fallback;
}

DeviceInfo query_device(const DeviceChoice& c) {
    DeviceInfo i;
    const cl_device_id d = c.device;
    i.platform = platform_string(c.platform, CL_PLATFORM_NAME);
    i.platform_version = platform_string(c.platform, CL_PLATFORM_VERSION);
    i.name = device_string(d, CL_DEVICE_NAME);
    i.vendor = device_string(d, CL_DEVICE_VENDOR);
    i.version = device_string(d, CL_DEVICE_VERSION);
    i.driver = device_string(d, CL_DRIVER_VERSION);
    const auto type = device_value<cl_device_type>(d, CL_DEVICE_TYPE);
    i.type = (type & CL_DEVICE_TYPE_GPU)           ? "GPU"
             : (type & CL_DEVICE_TYPE_CPU)         ? "CPU"
             : (type & CL_DEVICE_TYPE_ACCELERATOR) ? "ACCELERATOR"
                                                   : "OTHER";
    i.compute_units = device_value<cl_uint>(d, CL_DEVICE_MAX_COMPUTE_UNITS);
    i.clock_mhz = device_value<cl_uint>(d, CL_DEVICE_MAX_CLOCK_FREQUENCY);
    i.global_mem_bytes = device_value<cl_ulong>(d, CL_DEVICE_GLOBAL_MEM_SIZE);
    i.max_alloc_bytes = device_value<cl_ulong>(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
    i.global_cache_bytes = device_value<cl_ulong>(d, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE);
    i.cache_line_bytes = device_value<cl_uint>(d, CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE);
    i.local_mem_bytes = device_value<cl_ulong>(d, CL_DEVICE_LOCAL_MEM_SIZE);
    i.local_mem_dedicated =
        device_value<cl_device_local_mem_type>(d, CL_DEVICE_LOCAL_MEM_TYPE) == CL_LOCAL;
    i.max_work_group_size = device_value<std::size_t>(d, CL_DEVICE_MAX_WORK_GROUP_SIZE);
    i.max_work_item_sizes.resize(device_value<cl_uint>(d, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS));
    check(clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_ITEM_SIZES,
                          i.max_work_item_sizes.size() * sizeof(std::size_t),
                          i.max_work_item_sizes.data(), nullptr),
          "clGetDeviceInfo(MAX_WORK_ITEM_SIZES)");
    i.timer_resolution_ns = device_value<std::size_t>(d, CL_DEVICE_PROFILING_TIMER_RESOLUTION);
    return i;
}

// --- Profiled ---------------------------------------------------------------

void Profiled::adopt() const {
    if (pending_ != nullptr) events_.emplace_back(std::exchange(pending_, nullptr));
}

cl_event* Profiled::next() {
    adopt();
    return &pending_;
}

Profiled::~Profiled() {
    if (pending_ != nullptr) clReleaseEvent(pending_);
}

double Profiled::total_ms() const {
    adopt();
    double ns = 0.0;
    for (const auto& e : events_) {
        cl_ulong start = 0;
        cl_ulong end = 0;
        check(clGetEventProfilingInfo(e.get(), CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr),
              "clGetEventProfilingInfo(START)");
        check(clGetEventProfilingInfo(e.get(), CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr),
              "clGetEventProfilingInfo(END)");
        if (end > start) ns += static_cast<double>(end - start);
    }
    return ns * 1e-6;
}

// --- Runtime ----------------------------------------------------------------

Runtime::Runtime(const DeviceChoice& choice, std::string kernel_dir)
    : device_(choice.device),
      note_(choice.note),
      kernel_dir_(std::move(kernel_dir)),
      info_(query_device(choice)) {
    cl_int rc = CL_SUCCESS;
    const cl_context_properties props[] = {
        CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(choice.platform), 0};
    context_.reset(clCreateContext(props, 1, &device_, nullptr, nullptr, &rc));
    check(rc, "clCreateContext");
    queue_.reset(clCreateCommandQueue(context_.get(), device_, CL_QUEUE_PROFILING_ENABLE, &rc));
    check(rc, "clCreateCommandQueue");
}

const Runtime::Built& Runtime::build(const std::string& label, const std::string& source,
                                     const std::string& options) {
    const std::string key = label + '\n' + options;
    if (const auto it = programs_.find(key); it != programs_.end()) return it->second;

    cl_int rc = CL_SUCCESS;
    const char* text = source.c_str();
    const std::size_t length = source.size();
    Unique<cl_program> program(clCreateProgramWithSource(context_.get(), 1, &text, &length, &rc));
    check(rc, "clCreateProgramWithSource");

    const std::string all_options = "-cl-std=CL1.2" + (options.empty() ? "" : " " + options);
    rc = clBuildProgram(program.get(), 1, &device_, all_options.c_str(), nullptr, nullptr);
    std::string log;
    try {
        log = query_string([&](std::size_t n, void* p, std::size_t* out) {
            return clGetProgramBuildInfo(program.get(), device_, CL_PROGRAM_BUILD_LOG, n, p, out);
        });
    } catch (const ClError&) {
        log = "(build log unavailable)";
    }
    if (rc != CL_SUCCESS) throw BuildError(label, rc, log);

    Built built{{label, all_options, source, log}, std::move(program)};
    return programs_.emplace(key, std::move(built)).first->second;
}

Kernel Runtime::kernel(const std::string& file, const std::string& name, const std::string& options) {
    return kernel_from_source(file, read_file(kernel_dir_ + "/" + file), name, options);
}

Kernel Runtime::kernel_from_source(const std::string& label, const std::string& source,
                                   const std::string& name, const std::string& options) {
    const Built& built = build(label, source, options);
    cl_int rc = CL_SUCCESS;
    Unique<cl_kernel> k(clCreateKernel(built.program.get(), name.c_str(), &rc));
    if (rc != CL_SUCCESS) throw ClError("clCreateKernel(" + name + ")", rc);
    return Kernel(std::move(k));
}

Unique<cl_mem> Runtime::buffer(cl_mem_flags flags, std::size_t bytes) {
    cl_int rc = CL_SUCCESS;
    Unique<cl_mem> m(clCreateBuffer(context_.get(), flags, bytes, nullptr, &rc));
    check(rc, "clCreateBuffer");
    return m;
}

void Runtime::write(const Unique<cl_mem>& dst, const std::vector<float>& src, Profiled& prof) {
    check(clEnqueueWriteBuffer(queue_.get(), dst.get(), CL_FALSE, 0, src.size() * sizeof(float),
                               src.data(), 0, nullptr, prof.next()),
          "clEnqueueWriteBuffer");
}

void Runtime::read(const Unique<cl_mem>& src, float* dst, std::size_t count, Profiled& prof) {
    check(clEnqueueReadBuffer(queue_.get(), src.get(), CL_FALSE, 0, count * sizeof(float), dst, 0,
                              nullptr, prof.next()),
          "clEnqueueReadBuffer");
}

void Runtime::run(const Kernel& k, const std::vector<std::size_t>& global,
                  const std::vector<std::size_t>& local, Profiled& prof) {
    check(clEnqueueNDRangeKernel(queue_.get(), k.get(), static_cast<cl_uint>(global.size()), nullptr,
                                 global.data(), local.empty() ? nullptr : local.data(), 0, nullptr,
                                 prof.next()),
          "clEnqueueNDRangeKernel");
}

void Runtime::finish() { check(clFinish(queue_.get()), "clFinish"); }

std::size_t Runtime::kernel_work_group_limit(const Kernel& k) const {
    std::size_t limit = 0;
    check(clGetKernelWorkGroupInfo(k.get(), device_, CL_KERNEL_WORK_GROUP_SIZE, sizeof(limit), &limit,
                                   nullptr),
          "clGetKernelWorkGroupInfo");
    return limit;
}

std::vector<ProgramRecord> Runtime::programs() const {
    std::vector<ProgramRecord> out;
    for (const auto& entry : programs_) out.push_back(entry.second.record);
    return out;
}

}  // namespace hcb
