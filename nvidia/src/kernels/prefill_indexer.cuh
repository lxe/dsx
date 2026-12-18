// Grid (ceil(n/64), queries), 128 threads. One warp scores 16 keys for one query.
// The query has passed fake FP4. Accumulate in FP32 and retain the original score stride.
#include <mma.h>

extern "C" __global__ void prefill_indexer_score_bf16(const float *q, const __nv_bfloat16 *k, const float *w,
                                                     float *score, const int *ns, int n) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = (blockIdx.x * 4 + warp) * 16;
  const int t = blockIdx.y, visible = ns[t];
  q += (size_t)t * 32 * 128;
  w += (size_t)t * 32;
  score += (size_t)t * n;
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
      float val = row + lane < visible ? total : -INFINITY;
      score[row + lane] = val;
    }
    return;
  }
#endif
  // Partial tiles and older targets. Match the reference warp reduction and mask.
  for (int s = row; s < n && s < row + 16; s++) {
    float total = 0.f;
    for (int h = 0; h < 32; h++) {
      const float *a = q + h * 128 + lane * 4;
      const __nv_bfloat16 *b = k + (size_t)s * 128 + lane * 4;
      float d = a[0] * __bfloat162float(b[0]) + a[1] * __bfloat162float(b[1])
              + a[2] * __bfloat162float(b[2]) + a[3] * __bfloat162float(b[3]);
      total += fmaxf(warp_sum(d), 0.f) * w[h];
    }
    if (lane == 0) score[s] = s < visible ? total : -INFINITY;
  }
}
