// Dense N x N single-precision matrix multiply, row-major: C = A * B.

// Naive: one work-item per output element, every operand fetched from __global.
// B is walked down a column, so consecutive reads are N floats apart.
__kernel void matmul_naive(__global const float* restrict a,
                           __global const float* restrict b,
                           __global float* restrict c,
                           const uint n)
{
    const uint col = get_global_id(0);
    const uint row = get_global_id(1);
    float acc = 0.0f;
    for (uint k = 0; k < n; ++k) {
        acc += a[row * n + k] * b[k * n + col];
    }
    c[row * n + col] = acc;
}

// Tiled: a TILE x TILE work-group computes one block of C. For each step along
// k it cooperatively copies one block of A and one of B into __local memory
// (one element of each per work-item), then all work-items share those copies.
// Global reads drop from 2*N^3 to about 2*N^3/TILE.
//
// The global range is rounded up to a multiple of TILE; elements outside the
// matrix are loaded as zero and never stored, so N need not divide evenly.
#ifndef TILE
#define TILE 16
#endif

__kernel __attribute__((reqd_work_group_size(TILE, TILE, 1)))
void matmul_tiled(__global const float* restrict a,
                  __global const float* restrict b,
                  __global float* restrict c,
                  const uint n,
                  __local float* restrict la,
                  __local float* restrict lb)
{
    const uint col = get_global_id(0);
    const uint row = get_global_id(1);
    const uint lx = get_local_id(0);
    const uint ly = get_local_id(1);
    float acc = 0.0f;

    for (uint kb = 0; kb < n; kb += TILE) {
        const uint ak = kb + lx;
        const uint bk = kb + ly;
        la[ly * TILE + lx] = (row < n && ak < n) ? a[row * n + ak] : 0.0f;
        lb[ly * TILE + lx] = (bk < n && col < n) ? b[bk * n + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint k = 0; k < TILE; ++k) {
            acc += la[ly * TILE + k] * lb[k * TILE + lx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row < n && col < n) {
        c[row * n + col] = acc;
    }
}
