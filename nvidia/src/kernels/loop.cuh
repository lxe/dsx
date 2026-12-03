// ---------------------------------------------------------------- looped core (core/src/looped.rs, --loop)
// The loop adapter's math (Looped-DeepSeek-V4.1-Flash, vllm_loop/dsv41_loop/math_ops.py), f32 throughout, rounded to
// bf16 once per output as the adapter does. Rank-16 LoRA; the workspace entry's rank is a parameter (128).

#define LORA_R 16

// z[(t * groups + g)][16] = x[t, g] A[g] for rows t (gridDim.x) and groups g (gridDim.y): x row t starts at
// x + t * ldx, group g's input at + g * in; A f32 [groups][in][16]. xf16: x is f16 (prefill's swiglu output).
// Block 256.
extern "C" __global__ void lora_down(const void *x, int ldx, int xf16, const float *A, int in, float *z) {
  int t = blockIdx.x, g = blockIdx.y;
  const float *Ag = A + (size_t)g * in * LORA_R;
  size_t x0 = (size_t)t * ldx + (size_t)g * in;
  float acc[LORA_R];
#pragma unroll
  for (int k = 0; k < LORA_R; k++) acc[k] = 0.f;
  for (int i = threadIdx.x; i < in; i += blockDim.x) {
    float xv = xf16 ? __half2float(((const __half *)x)[x0 + i]) : ((const float *)x)[x0 + i];
    const float4 *a4 = (const float4 *)(Ag + (size_t)i * LORA_R);
#pragma unroll
    for (int k = 0; k < LORA_R / 4; k++) {
      float4 v = a4[k];
      acc[4 * k] += xv * v.x;
      acc[4 * k + 1] += xv * v.y;
      acc[4 * k + 2] += xv * v.z;
      acc[4 * k + 3] += xv * v.w;
    }
  }
  __shared__ float red[32][LORA_R];
  int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
#pragma unroll
  for (int k = 0; k < LORA_R; k++) {
    float v = warp_sum(acc[k]);
    if (l == 0) red[w][k] = v;
  }
  __syncthreads();
  if (threadIdx.x < LORA_R) {
    float s = 0.f;
    for (int i = 0; i < nw; i++) s += red[i][threadIdx.x];
    z[((size_t)t * gridDim.y + g) * LORA_R + threadIdx.x] = s;
  }
}

// y[t, g][j] += bf16(scale * sum_k z[t, g][k] B[g][k][j]) for j < out; y row t at y + t * ldy, group g at + g * out.
// Grid (ceil(out / 256), rows * groups), block 256.
extern "C" __global__ void lora_up(const float *z, const float *B, int out, float *y, int ldy, int groups, float scale) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  int tg = blockIdx.y, t = tg / groups, g = tg % groups;
  if (j >= out) return;
  const float *zz = z + (size_t)tg * LORA_R;
  const float *Bg = B + (size_t)g * LORA_R * out;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < LORA_R; k++) s += zz[k] * Bg[(size_t)k * out + j];
  y[(size_t)t * ldy + (size_t)g * out + j] += bf16r(s * scale);
}

// Workspace entry, part 1, per (row, stream) = blockIdx.x and 8 of the r ranks (blockIdx.y): the RMS statistics and
// z = [s / rms(s), a / rms(a)] A, A f32 [2d][r]. anchor bf16 [rows * hc][d], s f32 (the residual) [rows * hc][d];
// st [rows * hc][4] = (rms a, rms s, rms of s / rms s). Block 256.
extern "C" __global__ void loop_entry_z(const __nv_bfloat16 *anchor, const float *s, const float *A, int d, int r, float *z, float *st) {
  __shared__ float sh[32];
  int rs = blockIdx.x, r0 = blockIdx.y * 8;
  const __nv_bfloat16 *a = anchor + (size_t)rs * d;
  const float *sv = s + (size_t)rs * d;
  float sa = 0.f, ss = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float av = __bfloat162float(a[i]), v = sv[i];
    sa += av * av;
    ss += v * v;
  }
  sa = block_sum(sa, sh);
  ss = block_sum(ss, sh);
  const float eps = 1e-6f;
  float ra = sqrtf(sa / d + eps), rsv = sqrtf(ss / d + eps);
  float acc[8];
#pragma unroll
  for (int k = 0; k < 8; k++) acc[k] = 0.f;
  float sn = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float ns = sv[i] / rsv, na = __bfloat162float(a[i]) / ra;
    sn += ns * ns;
    const float *as = A + (size_t)i * r + r0, *aa = A + (size_t)(d + i) * r + r0;
#pragma unroll
    for (int k = 0; k < 8; k++) acc[k] += ns * as[k] + na * aa[k];
  }
  sn = block_sum(sn, sh);
#pragma unroll
  for (int k = 0; k < 8; k++) {
    float v = block_sum(acc[k], sh);
    if (threadIdx.x == 0) z[(size_t)rs * r + r0 + k] = v;
  }
  if (blockIdx.y == 0 && threadIdx.x == 0) {
    st[rs * 4] = ra;
    st[rs * 4 + 1] = rsv;
    st[rs * 4 + 2] = sqrtf(sn / d + eps);
  }
}

// Workspace entry, part 2: h = bf16(a + tanh(gs) (s_hat - a) + gm (z B)), s_hat = s / rms(s) * rms(a) / rms(s / rms s),
// written over s (= h). gs, gm f32 [hc][d], B f32 [r][d]. Grid (ceil(d / 256), rows * hc), block 256.
extern "C" __global__ void loop_entry_out(const __nv_bfloat16 *anchor, float *h, const float *z, const float *B, const float *gs, const float *gm, int d, int r, int hc, const float *st) {
  int j = blockIdx.x * blockDim.x + threadIdx.x, rs = blockIdx.y, k = rs % hc;
  if (j >= d) return;
  size_t i = (size_t)rs * d + j;
  float a = __bfloat162float(anchor[i]), s = h[i];
  float ra = st[rs * 4], rsv = st[rs * 4 + 1], rns = st[rs * 4 + 2];
  float s_hat = (s / rsv) * (ra / rns);
  const float *zz = z + (size_t)rs * r;
  float delta = 0.f;
  for (int q = 0; q < r; q++) delta += zz[q] * B[(size_t)q * d + j];
  float v = a + tanhf(gs[k * d + j]) * (s_hat - a) + gm[k * d + j] * delta;
  h[i] = bf16r(v);
}

// LoopCD-Hidden: m += w (m - ref), RMS-matched back to m per (row, stream) = blockIdx.x; ref bf16. Block 256.
extern "C" __global__ void loop_cd(float *h, const __nv_bfloat16 *ref, int d, float w) {
  __shared__ float sh[32];
  float *m = h + (size_t)blockIdx.x * d;
  const __nv_bfloat16 *rf = ref + (size_t)blockIdx.x * d;
  float sm = 0.f, sp = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float mv = m[i], p = mv + w * (mv - __bfloat162float(rf[i]));
    sm += mv * mv;
    sp += p * p;
  }
  sm = block_sum(sm, sh);
  sp = block_sum(sp, sh);
  const float eps = 1e-6f;
  float f = sqrtf(sm / d + eps) / sqrtf(sp / d + eps);
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float mv = m[i];
    m[i] = bf16r((mv + w * (mv - __bfloat162float(rf[i]))) * f);
  }
}
