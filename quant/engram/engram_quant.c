// engram_quant.c - quantize one Engram layer of DeepSeek-V4.1-Flash (FP8 E4M3 rows of 256 with E8M0 scale per 32)
// into either Q6_K (210 B/row, ~161 GB total) or IQ4_NL (144 B/row, ~111 GB total) using ggml's own quantizer.
//
// build: cc -O3 -fopenmp engram_quant.c -I LLAMA/ggml/include -L LLAMA/build/bin -lggml-base -Wl,-rpath,LLAMA/build/bin -o engram_quant
// run:   engram_quant TYPE SHARD W_OFF S_OFF ROWS OUT OUT_OFF   (TYPE = q6_k | iq4_nl)
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "ggml.h"

#define DIM 256
#define CHUNK 8192  // rows per work item

static float lut[256];

static float fp8_e4m3(uint8_t b) {
  const float s = b & 0x80 ? -1.f : 1.f;
  const int e = (b >> 3) & 15, m = b & 7;
  if (e == 0) return s * m * ldexpf(1.f, -9);
  if (e == 15 && m == 7) return NAN;
  return s * (1.f + m / 8.f) * ldexpf(1.f, e - 7);
}

static float bf16_round(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  u &= 0xFFFF0000u;
  memcpy(&x, &u, 4);
  return x;
}

int main(int argc, char **argv) {
  if (argc != 8) {
    fprintf(stderr, "usage: %s TYPE SHARD W_OFF S_OFF ROWS OUT OUT_OFF  (TYPE=q6_k|iq4_nl)\n", argv[0]);
    return 2;
  }
  const char *ty_s = argv[1], *shard = argv[2], *out = argv[6];
  enum ggml_type qtype;
  size_t row_bytes;
  if (strcmp(ty_s, "q6_k") == 0) {
    qtype = GGML_TYPE_Q6_K;
    row_bytes = 210;
  } else if (strcmp(ty_s, "iq4_nl") == 0) {
    qtype = GGML_TYPE_IQ4_NL;
    row_bytes = 144;
  } else {
    fprintf(stderr, "unsupported TYPE %s (expected q6_k or iq4_nl)\n", ty_s);
    return 2;
  }
  const uint64_t w_off = strtoull(argv[3], 0, 10), s_off = strtoull(argv[4], 0, 10),
                 rows = strtoull(argv[5], 0, 10), o_off = strtoull(argv[7], 0, 10);
  for (int i = 0; i < 256; i++) lut[i] = fp8_e4m3((uint8_t)i);
  ggml_quantize_init(qtype);
  if (ggml_row_size(qtype, DIM) != row_bytes) {
    fprintf(stderr, "unexpected %s row size: got %zu want %zu\n", ty_s, ggml_row_size(qtype, DIM), row_bytes);
    return 1;
  }
  const int fd = open(shard, O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st)) { perror(shard); return 1; }
  if (w_off + rows * DIM > (uint64_t)st.st_size || s_off + rows * (DIM / 32) > (uint64_t)st.st_size) {
    fprintf(stderr, "offsets past the end of %s\n", shard);
    return 1;
  }
  const uint8_t *base = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  if (base == MAP_FAILED) { perror("mmap"); return 1; }
  madvise((void *)base, st.st_size, MADV_SEQUENTIAL);
  const int ofd = open(out, O_WRONLY);
  if (ofd < 0) { perror(out); return 1; }
  const uint8_t *w = base + w_off, *sc = base + s_off;
  const int64_t nchunks = (rows + CHUNK - 1) / CHUNK;
  int64_t done = 0, bad = 0;
#pragma omp parallel
  {
    float *f = malloc((size_t)CHUNK * DIM * sizeof(float));
    uint8_t *q = malloc((size_t)CHUNK * row_bytes);
#pragma omp for schedule(dynamic, 1)
    for (int64_t c = 0; c < nchunks; c++) {
      const uint64_t r0 = (uint64_t)c * CHUNK, n = rows - r0 < CHUNK ? rows - r0 : CHUNK;
      int64_t nan = 0;
      for (uint64_t r = 0; r < n; r++) {
        const uint8_t *wr = w + (r0 + r) * DIM, *sr = sc + (r0 + r) * (DIM / 32);
        float *fr = f + r * DIM;
        for (int g = 0; g < DIM / 32; g++) {
          const float s = ldexpf(1.f, (int)sr[g] - 127);
          for (int j = 0; j < 32; j++) {
            float v = bf16_round(lut[wr[32 * g + j]] * s);
            if (isnan(v)) v = 0.f, nan++;
            fr[32 * g + j] = v;
          }
        }
      }
      ggml_quantize_chunk(qtype, f, q, 0, n, DIM, NULL);
      if (pwrite(ofd, q, n * row_bytes, o_off + r0 * row_bytes) != (ssize_t)(n * row_bytes)) {
        perror("pwrite");
        exit(1);
      }
      madvise((void *)((uintptr_t)(w + r0 * DIM) & ~(uintptr_t)4095), n * DIM, MADV_DONTNEED);
#pragma omp atomic
      done += n;
#pragma omp atomic
      bad += nan;
      if (c % 2048 == 0) fprintf(stderr, "  [%s] %.1f%%\n", ty_s, 100.0 * done / rows);
    }
    free(f);
    free(q);
  }
  close(ofd);
  printf("[%s] %llu rows -> %s @ %llu (%lld NaN values zeroed)\n", ty_s, (unsigned long long)rows, out,
         (unsigned long long)o_off, (long long)bad);
  return 0;
}
