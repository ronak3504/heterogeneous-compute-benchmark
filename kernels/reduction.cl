// Parallel sum reduction.

// Naive: one pass folds the upper half of the array onto the lower half in
// __global memory. The host enqueues ceil(log2(n)) passes, halving the live
// length each time. `offset` = ceil(len / 2) and the range is floor(len / 2),
// so reads and writes never overlap, including for odd lengths.
__kernel void reduce_naive_pass(__global float* data, const uint offset)
{
    const uint i = get_global_id(0);
    data[i] += data[i + offset];
}

// Work-group tree reduction. Each group owns a contiguous slice of the input:
//   1. every work-item sums an interleaved share of the slice privately;
//   2. the partial sums are combined pairwise in __local memory in
//      log2(local size) barrier-separated steps;
//   3. work-item 0 stores the group's sum.
// The host runs it once over the data and once (one group) over the partials.
// The local size must be a power of two.
__kernel void reduce_local_tree(__global const float* restrict src,
                                __global float* restrict dst,
                                const uint n,
                                __local float* restrict scratch)
{
    const uint lid = get_local_id(0);
    const uint lsize = get_local_size(0);
    const ulong group = get_group_id(0);
    const ulong groups = get_num_groups(0);

    const uint begin = (uint)(group * n / groups);
    const uint end = (uint)((group + 1) * n / groups);
    const uint rows = (end - begin) / lsize;
    const uint tail = (end - begin) % lsize;

    float acc = 0.0f;
    for (uint r = 0; r < rows; ++r) {
        acc += src[begin + r * lsize + lid];
    }
    if (lid < tail) {
        acc += src[begin + rows * lsize + lid];
    }
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint half_len = lsize / 2; half_len > 0; half_len /= 2) {
        if (lid < half_len) {
            scratch[lid] += scratch[lid + half_len];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        dst[group] = scratch[0];
    }
}
