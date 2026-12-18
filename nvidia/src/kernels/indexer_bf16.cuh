// Decode only: one warp scores 16 positions against 32 heads. Q has already passed
// fake_fp4, but the MMA reduction order may still differ from indexer_score.
#include <mma.h>

// Preserve the scalar reduction order on the last, incomplete tile.
__device__ __forceinline__ float index_tail_score(const float *q, const __nv_bfloat16 *k, const float *w, int s, int lane) {
  float total = 0.f;
  for (int h = 0; h < 32; h++) {
    float d = 0.f;
    for (int j = 0; j < 4; j++) d += q[h * 128 + lane * 4 + j] * __bfloat162float(k[(size_t)s * 128 + lane * 4 + j]);
    total += fmaxf(warp_sum(d), 0.f) * w[h];
  }
  return total;
}

template <bool Parallel>
__device__ __forceinline__ void score_tiles(const float *q, const __nv_bfloat16 *k, const float *w,
                                            float *score, const int *vis, int n, uint2 *maxima) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = (blockIdx.x * 4 + warp) * 16;
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  if constexpr (Parallel) {
    // The final CTA owns all residual rows and both possible maxima. The
    // branch is uniform across the CTA, including the barrier below.
    const int tail = n & ~15;
    if (blockIdx.x * 64 >= tail) {
      __shared__ float partial[16];
      for (int j = warp; j < 16; j += 4) {
        const int s = tail + j;
        float value = -INFINITY;
        if (s < n && s < *vis) value = index_tail_score(q, k, w, s, lane);
        if (lane == 0) {
          partial[j] = value;
          if (s < n) score[s] = value;
        }
      }
      __syncthreads();
      if (maxima && threadIdx.x < 2 && tail + 8 * threadIdx.x < n) {
        int bid = tail / 8 + threadIdx.x;
        float best = -INFINITY;
        for (int i = 0; i < 8; i++) best = fmaxf(best, partial[threadIdx.x * 8 + i]);
        maxima[bid] = make_uint2(tk_key(bid == (n - 1) / 8 ? INFINITY : best), bid);
      }
      return;
    }
  }
  // Add four floats to spread column reads across shared memory banks
  // while retaining WMMA's multiple-of-four leading dimension.
  constexpr int stride = Parallel ? 36 : 32;
  __shared__ __align__(32) __nv_bfloat16 qh[32 * 128];
  __shared__ __align__(32) float dots[4][16 * stride];
  for (int j = threadIdx.x; j < 32 * 128; j += 128) qh[j] = __float2bfloat16(q[j]);
  __syncthreads();
  if (Parallel && row + 16 > n) return;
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
    for (int h = 0; h < 2; h++) wmma::store_matrix_sync(dots[warp] + 16 * h, acc[h], stride, wmma::mem_row_major);
    __syncwarp();
    if (lane < 16) {
      float total = 0.f;
      for (int h = 0; h < 32; h++) total += fmaxf(0.f, dots[warp][lane * stride + h]) * w[h];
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
    float total = index_tail_score(q, k, w, s, lane);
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

extern "C" __global__ void indexer_score_bf16(const float *q, const __nv_bfloat16 *k, const float *w,
                                            float *score, const int *vis, int n, uint2 *maxima) {
  score_tiles<false>(q, k, w, score, vis, n, maxima);
}

extern "C" __global__ void indexer_score_bf16_parallel(const float *q, const __nv_bfloat16 *k, const float *w,
                                            float *score, const int *vis, int n, uint2 *maxima) {
  score_tiles<true>(q, k, w, score, vis, n, maxima);
}
