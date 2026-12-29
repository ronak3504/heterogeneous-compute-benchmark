// 1D and 2D convolution, "same" output size, clamp-to-edge boundary.
//   out[x] = sum over k in [-r, r] of w[k + r] * in[x - k]
// This is true convolution (the filter is flipped), not cross-correlation.

__kernel void conv1d_naive(__global const float* restrict src,
                           __global float* restrict dst,
                           __constant float* restrict w,
                           const int n,
                           const int radius)
{
    const int x = get_global_id(0);
    float acc = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        acc += w[k + radius] * src[clamp(x - k, 0, n - 1)];
    }
    dst[x] = acc;
}

// The work-group first copies its L samples plus a halo of `radius` on each
// side into __local memory. Boundary clamping happens only during that copy,
// so the inner loop is branch-free.
__kernel void conv1d_local(__global const float* restrict src,
                           __global float* restrict dst,
                           __constant float* restrict w,
                           const int n,
                           const int radius,
                           __local float* restrict tile)
{
    const int lsize = get_local_size(0);
    const int lx = get_local_id(0);
    const int x = get_global_id(0);
    const int origin = (int)get_group_id(0) * lsize - radius;
    const int span = lsize + 2 * radius;

    for (int i = lx; i < span; i += lsize) {
        tile[i] = src[clamp(origin + i, 0, n - 1)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (x < n) {
        float acc = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            acc += w[k + radius] * tile[lx + radius - k];
        }
        dst[x] = acc;
    }
}

__kernel void conv2d_naive(__global const float* restrict src,
                           __global float* restrict dst,
                           __constant float* restrict w,
                           const int width,
                           const int height,
                           const int radius)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int d = 2 * radius + 1;
    float acc = 0.0f;
    for (int j = -radius; j <= radius; ++j) {
        const int sy = clamp(y - j, 0, height - 1);
        for (int i = -radius; i <= radius; ++i) {
            const int sx = clamp(x - i, 0, width - 1);
            acc += w[(j + radius) * d + (i + radius)] * src[sy * width + sx];
        }
    }
    dst[y * width + x] = acc;
}

__kernel void conv2d_local(__global const float* restrict src,
                           __global float* restrict dst,
                           __constant float* restrict w,
                           const int width,
                           const int height,
                           const int radius,
                           __local float* restrict tile)
{
    const int lw = get_local_size(0);
    const int lh = get_local_size(1);
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int d = 2 * radius + 1;
    const int span_w = lw + 2 * radius;
    const int span_h = lh + 2 * radius;
    const int origin_x = (int)get_group_id(0) * lw - radius;
    const int origin_y = (int)get_group_id(1) * lh - radius;

    for (int j = ly; j < span_h; j += lh) {
        const int sy = clamp(origin_y + j, 0, height - 1);
        for (int i = lx; i < span_w; i += lw) {
            const int sx = clamp(origin_x + i, 0, width - 1);
            tile[j * span_w + i] = src[sy * width + sx];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (x < width && y < height) {
        float acc = 0.0f;
        for (int j = -radius; j <= radius; ++j) {
            const int row = (ly + radius - j) * span_w;
            for (int i = -radius; i <= radius; ++i) {
                acc += w[(j + radius) * d + (i + radius)] * tile[row + lx + radius - i];
            }
        }
        dst[y * width + x] = acc;
    }
}
