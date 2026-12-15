// Decode only: one warp scores 16 positions against 32 heads. Q has already passed
// fake_fp4, but the MMA reduction order may still differ from indexer_score.
#include <mma.h>

extern "C" __global__ void indexer_score_bf16(const float *q, const __nv_bfloat16 *k, const float *w,
                                            float *score, const int *vis, int n, uint2 *maxima) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = (blockIdx.x * 4 + warp) * 16;
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  __shared__ __align__(32) __nv_bfloat16 qh[32 * 128];
  __shared__ __align__(32) float dots[4][16 * 32];
  for (int j = threadIdx.x; j < 32 * 128; j += 128) qh[j] = __float2bfloat16(q[j]);
  __syncthreads();
  if (row + 16 <= n) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    for (int h = 0; h < 2; ++h) wmma::fill_fragment(acc[h], 0.f);
    #pragma unroll
    for (int j = 0; j < 128; j += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
      wmma::load_matrix_sync(a, k + (size_t)row * 128 + j, 128);
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
        wmma::load_matrix_sync(b, qh + h * 16 * 128 + j, 128);
        wmma::mma_sync(acc[h], a, b, acc[h]);
      }
    }
    for (int h = 0; h < 2; h++) wmma::store_matrix_sync(dots[warp] + 16 * h, acc[h], 32, wmma::mem_row_major);
    __syncwarp();
    if (lane < 16) {
      float total = 0.f;
      for (int h = 0; h < 32; h++) total += fmaxf(0.f, dots[warp][lane * 32 + h]) * w[h];
      float val = row + lane < *vis ? total : -INFINITY;
      score[row + lane] = val;
      // Match topk_blockmax: force the final block even with a hidden suffix.
      if (maxima) {
        for (int i = 4; i; i >>= 1) val = fmaxf(val, __shfl_xor_sync(0xffff, val, i, 8));
        int bid = (row + lane) / 8;
        if (lane % 8 == 0) maxima[bid] = make_uint2(tk_key(bid == (n-1)/8 ? INFINITY : val), bid);
      }
    }
    return;
  }
#endif
  // Incomplete tile (or a target without BF16 WMMA). Never read beyond K.
  float best = -INFINITY;
  for (int s = row; s < n && s < row + 16; s++) {
    float total = 0.f;
    for (int h = 0; h < 32; h++) {
      float d = 0.f;
      for (int j = 0; j < 4; j++) d += q[h * 128 + lane * 4 + j] * __bfloat162float(k[(size_t)s * 128 + lane * 4 + j]);
      total += fmaxf(warp_sum(d), 0.f) * w[h];
    }
    if (lane == 0) {
      score[s] = s < *vis ? total : -INFINITY;
      if (maxima) {
        best = fmaxf(best, score[s]);
        if (s % 8 == 7 || s == n - 1) {
          maxima[s/8] = make_uint2(tk_key(s == n - 1 ? INFINITY : best), s/8);
          best = -INFINITY;
        }
      }
    }
  }
}
