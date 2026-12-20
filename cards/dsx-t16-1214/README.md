---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
pipeline_tag: text-generation
library_name: dsx
tags:
- deepseek
- deepseek-v4.1
- moe
- quantized
- trellis
- exl3
- consumer-gpu
- rtx-3090
- rtx-4090
- rtx-5090
---

# DeepSeek-V4.1-Flash-1214 · dsx T16

DeepSeek-V4.1-Flash-1214 (552B MoE + 196B Engram) in one 252 GB download for two RTX 3090s and 128 GB of RAM, with the
routed experts in **T16**, dsx's trellis format: exllamav3's bitshift trellis with a codebook made for desktop CPUs,
quantized from DeepSeek's original 1214 FP8 weights. Runs on [**dsx**](https://github.com/lxe/dsx), a Rust + CUDA
engine for this model.

The default `main` branch ships an **IQ4_NL** Engram table quantized natively from the 1214 FP8 checkpoint (`251.6 GB`
in one GGUF). The optional `q6k-engram` branch ships a **Q6_K** Engram table (`302.3 GB` in four shards); the quality
tables below report both packages against 1214's own FP8 teacher log-probs.

## Release measurements

The quality and speed figures below belong to this 1214 model release and its recorded runtime. See
[NVIDIA measurement status](https://github.com/lxe/dsx/blob/main/docs/current-state.md) for runtime defaults and
[model release history](https://github.com/lxe/dsx/blob/main/docs/model-history.md) for earlier packages (including the
1017 T16 release).

## At a glance

| | |
|---|---|
| Base model | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) |
| Size | 252 GB in one GGUF file: the model (141 GB) and the native 1214 Engram table at IQ4_NL (111 GB); tokenizer included. With a Q6_K Engram table (302 GB, four shards): branch [`q6k-engram`](https://huggingface.co/lxe/DeepSeek-V4.1-Flash-1214-dsx-t16/tree/q6k-engram) |
| Experts | T16 trellis (Empirical-Bayes Hessian shrinkage + OOD-tuned `sigma_reg`): 1.5 / 1.5 / 2 bits (gate / up / down) in layers 0–19, 2 / 2 / 2.5 in layers 20–39; ~1.9 bpw |
| Quality vs 1214 FP8 | Untouched Lucebox: **KL 0.1714 · top-1 81.83% · ppl 9.73** (FP8: 8.76); with Q6_K Engram: **0.1704 · 81.74% · 9.68**. Disjoint `eval2` (code/agent/chat): **KL 0.1142 · top-1 92.23%** (`IQ4_NL`), **0.1105 · 92.42%** (`Q6_K`) |
| Speed, 2x RTX 3090 | **30.1–31.9 tok/s** sustained exact-T16 decode (`--ctx 131072 --arena-gb 102`, no `--defer-rank`, 82.9% GPU expert hit rate on 2×24 GB RTX 3090 + 128 GB RAM) |
| Hardware | 2x 24 GB NVIDIA GPU (RTX 3090 / 4090 / 5090), 128 GB RAM, AVX2 CPU (AVX-VNNI / AVX-512 VNNI for the fast CPU kernel), ~255 GB NVMe ([details](#hardware)) |
| Runtime | [dsx](https://github.com/lxe/dsx) (identical T16 GGUF container format — drop-in compatible) |

## Quality

Evaluated on two 8,184-token benchmarks against `DeepSeek-V4.1-Flash-1214`'s own FP8 top-256 teacher log-probs
(prefill path, no deferral). Unlike the 1017 T16 release, **output gains were tuned strictly on the disjoint `eval2`
dev split, leaving Lucebox completely untouched as a held-out test set.**

### Untouched held-out test: Lucebox (8 × 1,024 tokens, vs 1214 FP8 teacher; FP8 ppl 8.760)

| Model | Size without Engram | KL ↓ | Top-1 ↑ | Perplexity ↓ |
|---|---:|---:|---:|---:|
| **1214 T16 (IQ4_NL Engram, `main`)** | **141 GB** | **0.1714** | **81.83%** | **9.7308** |
| **1214 T16 (Q6_K Engram, `q6k-engram`)** | **141 GB** | **0.1704** | **81.74%** | **9.6840** |
| *1017 T16 v1 (IQ4_NL Engram, vs 1017 FP8)* | *141 GB* | *0.196* | *80.9%* | *9.54* |
| *1017 T16 v1 (Q6_K Engram, vs 1017 FP8)* | *141 GB* | *0.194* | *81.4%* | *9.60* |
| *1017 Project Maya Maya-S, llama.cpp* | *178 GB* | *0.195* | *82.0%* | *9.49* |

### Disjoint `eval2` dev split (SWE-agent / GitHub / OpenHermes, 8,184 tokens, vs 1214 FP8 teacher; FP8 ppl 2.641)

| Model | KL ↓ | Top-1 ↑ | Perplexity ↓ |
|---|---:|---:|---:|
| **1214 T16 (IQ4_NL Engram, `main`)** | **0.1142** | **92.23%** | **2.7455** |
| **1214 T16 (Q6_K Engram, `q6k-engram`)** | **0.1105** | **92.42%** | **2.7347** |

## What changed in the 1214 T16 quantization recipe

The GGUF container and T16 codebook (`0x3A2F` 16-bit multiply + 2-byte sum, column-major 16×16 tiles, 128-wide
Hadamard rotations, types 1010–1012) are **unchanged**, so every existing `dsx` kernel runs 1214 at full speed. Four
quantization-side improvements drove the -12.5% KL reduction at identical 141 GB model size:

1. **Empirical-Bayes count-adaptive Hessian shrinkage.** Rare routed experts receive few calibration tokens and suffer
   noisy Hessians. During calibration (`calib4`, 715K tokens), each layer accumulates a shared mean gate/up Hessian
   `H1_shared`, and every expert shrinks smoothly toward it:
   `H1_eff = (H1 + α_gu · H1_shared) / (n_fit + α_gu)` (`α_gu = 256`), with count-adaptive isotropic ridge
   `(H2 + α_dn · scale · I) / (n_fit + α_dn)` (`α_dn = 32`) for `down_proj`.
2. **Out-of-domain `sigma_reg` U-curve sweep.** With rare experts stabilized by Empirical-Bayes shrinkage, lowering
   `sigma_reg` from v1's `2.0` to `sigma_gu = 0.25`, `sigma_dn = 0.30` cut OOD L5 expert error by **-21% raw**
   (`0.09566 → 0.07591`) and **-13% post-gain** (`0.08271 → 0.07188`) on disjoint `eval2`, while stopping before the
   overfit upturn at `0.025`.
3. **Unbiased dev-split gain sweep (`eval2`).** Lower `sigma_reg` eliminated gate/up weight shrinkage — reusing v1's
   `gu3=1.13, gu4=1.04` regressed `eval2` KL from `0.1186` to `0.1764`. Sweeping on `eval2` found a clean optimum at
   `gate/up = 1.00`, `down:2 = 1.02`, `down:2.5 = 1.01` (`0.1186 → 0.1128`), baked into `svh` at zero runtime cost.
4. **Native 1214 Engram tables & routing profile.** Both the `IQ4_NL` (111 GB) and `Q6_K` (161 GB) Engram tables were
   quantized directly from `DeepSeek-V4.1-Flash-1214`'s official FP8 shards (`quant/engram/engram_quant.c`, 0 NaNs),
   and `expert-rank.json` was generated from 1214's own routing counts. Every quantized expert passed a mandatory
   dequantized rel-RMSE finite check (`15,360 / 15,360` experts).

## Speed & live verification (2x RTX 3090 / 128 GB RAM)

Measured on a rented `2x RTX 3090` (24 GB each, 19.4–19.6 GB/s PCIe links) + EPYC 7K62 (AVX2) + 128 GB RAM server
running `dsx-server --ctx 131072 --arena-gb 102 --rank expert-rank.json` (**exact T16, no `--defer-rank`**, no
`DSX_T16_GAIN` env var needed):

- **Placement:** `GPU0: 2,712` experts (`23.1 GB`), `GPU1 (main): 1,228` experts (`10.4 GB`), `11,967` experts pinned
  in `102 GB` RAM arena, `681` on disk (`82.9%` GPU expert hit rate, `0.3%` file hits).
- **Sustained exact-T16 decode:**
  - `31.93 tok/s` (`reasoning_effort=none`, 4,697 completion tokens, TTFT `1.58s`) — one-shotted a 437-line stdlib
    Python spinning shaded Unicode Braille 3D cube that compiled and ran live in a 96×34 terminal.
  - `30.11–31.58 tok/s` (`reasoning_effort=low`, `T=1.0`, `top_p=1.0`, 16K–32K token reasoning traces; coherent with
    zero degeneration).

Adding `--defer-rank 3` and AVX-VNNI / AVX-512 VNNI CPUs (such as the i7-12700K reference rig) provides further
decode speedups matching the [1017 runtime measurements](https://github.com/lxe/dsx/blob/main/docs/current-state.md).

## Run

```bash
hf download lxe/DeepSeek-V4.1-Flash-1214-dsx-t16 --local-dir dsx-t16-1214

git clone https://github.com/lxe/dsx && cd dsx
CUDA_ARCHS=86 cargo build --release -p dsx --features cuda      # 86 = RTX 30xx, 89 = RTX 40xx, 120 = RTX 50xx

./target/release/dsx-server \
  --model ../dsx-t16-1214/DeepSeek-V4.1-Flash-1214-dsx-t16.gguf \
  --rank ../dsx-t16-1214/expert-rank.json \
  --ctx 131072 --arena-gb 102 \
  --host 0.0.0.0 --port 8090
```

**The Q6_K Engram version** (302 GB, KL `0.1704` vs `0.1714` on untouched Lucebox; `0.1105` vs `0.1142` on `eval2`) is
on branch `q6k-engram`:

```bash
hf download lxe/DeepSeek-V4.1-Flash-1214-dsx-t16 --revision q6k-engram --local-dir dsx-t16-1214-q6k
# then --model dsx-t16-1214-q6k/DeepSeek-V4.1-Flash-1214-dsx-t16-q6k-00001-of-00004.gguf (4 shards; dsx loads the rest)
```

The Engram table and tokenizer (`dsx.tokenizer_json`) are embedded inside the GGUF, and `vision.safetensors` is loaded
automatically when sitting beside the model (pass `--no-vision` for text only). Add `--defer-rank 3` for higher
throughput if you accept delayed lower-rank CPU expert injection. Open `http://localhost:8090/` for the web UI, or
point any OpenAI-compatible client at `http://localhost:8090/v1` (Anthropic API at `http://localhost:8090`).

## Hardware

| | |
|---|---|
| GPU | NVIDIA, 24 GB of VRAM or more; two 24 GB cards measured |
| RAM | 128 GB (`--arena-gb 102` to `110`) |
| CPU | x86 with AVX2; AVX-VNNI or AVX-512 VNNI for the fast CPU kernel |
| Disk | ~255 GB NVMe (`main` / IQ4_NL) or ~305 GB NVMe (`q6k-engram`) |
| Software | CUDA 13, Rust |

| GPU | `CUDA_ARCHS` | Status |
|---|---|---|
| RTX 3090 | 86 | runs (the numbers on this card) |
| RTX 4090 | 89 | runs |
| RTX 5090 | 120 | runs (also used for calibration, evals and quantization) |
| V100 (Volta) | 70 | supported (CUDA 12.9) |
| A100 | 80 | builds |

## Files

| File | |
|---|---|
| `DeepSeek-V4.1-Flash-1214-dsx-t16.gguf` | the model (T16 experts, Q8_0 dense), embedded tokenizer (`dsx.tokenizer_json`), and native 1214 IQ4_NL Engram table in one file |
| `SHA256SUMS` | SHA-256 checksums for the GGUF, `expert-rank.json`, and `vision.safetensors` |
| `expert-rank.json` | 1214 expert hotness ranking used to place hot experts in VRAM |
| `vision.safetensors` | 1214 vision tower, aligner, and image embeddings from the official checkpoint (266 BF16 tensors) |
| `config.json` | build metadata and quality receipts |

## Credits

[DeepSeek](https://huggingface.co/deepseek-ai) for `DeepSeek-V4.1-Flash-1214` (MIT) ·
[exllamav3](https://github.com/turboderp-org/exllamav3) (turboderp, MIT) for the trellis quantizer that T16 patches ·
the T16 format: [docs/t16-format.md](https://github.com/lxe/dsx/blob/main/docs/t16-format.md) ·
QTIP ([Tseng et al.](https://arxiv.org/abs/2406.11235)) for bitshift trellises ·
[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) for the Q6_K and IQ4_NL formats (MIT) ·
[Xolotl / Strata](https://github.com/Indras-Mirror/Xolotl) for the V4.1 GGUF format (MIT) ·
[Lucebox](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF) for the held-out eval set.
