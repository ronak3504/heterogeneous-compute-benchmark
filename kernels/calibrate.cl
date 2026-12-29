// Micro-benchmarks that measure the two roofline ceilings of the device.

// Sustained memory bandwidth (STREAM triad): 12 bytes moved per element.
__kernel void triad(__global float* restrict a,
                    __global const float* restrict b,
                    __global const float* restrict c,
                    const float s)
{
    const size_t i = get_global_id(0);
    a[i] = b[i] + s * c[i];
}

// Arithmetic throughput: ten independent float8 multiply-add chains held in
// private memory. 2 * 8 * 10 = 160 floating-point operations per iteration.
__kernel void peak_flops(__global float* restrict out,
                         const uint iterations,
                         const float mul,
                         const float add)
{
    const float8 m = (float8)(mul);
    const float8 c = (float8)(add);
    float8 v0 = (float8)(get_global_id(0)) * add;
    float8 v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f;
    float8 v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f, v8 = v0 + 0.8f;
    float8 v9 = v0 + 0.9f;
    for (uint i = 0; i < iterations; ++i) {
        v0 = v0 * m + c;  v1 = v1 * m + c;  v2 = v2 * m + c;  v3 = v3 * m + c;
        v4 = v4 * m + c;  v5 = v5 * m + c;  v6 = v6 * m + c;  v7 = v7 * m + c;
        v8 = v8 * m + c;  v9 = v9 * m + c;
    }
    const float8 s = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9;
    out[get_global_id(0)] = dot(s.lo, (float4)(1.0f)) + dot(s.hi, (float4)(1.0f));
}
