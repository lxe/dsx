# dsx: the NVIDIA runner

The current default model is T16 v1. [Current state](../docs/current-state.md) records integrated kernels,
configuration switches, benchmark provenance and the open static-residency decode check. Without `--features cuda`,
GPU subcommands such as `gen`, `eval` and `cmp` are absent; the CPU reference and GGUF tools remain available.

DeepSeek-V4.1-Flash(-1017) inference for one machine: 2x RTX 3090, i7-12700K, 128 GB DDR4-3200 (or one RTX 5090).
Rust + CUDA uses the cudarc driver API; `CUDA_ARCHS` selects fatbin targets, default sm_86 and sm_120.
Config, readers, block formats, the CPU reference and the server are in [`../core`](../core) (re-exported as `dsx::model`, `dsx::server`, ...). Plan and
numbers: ../DESIGN.md, ../FINDINGS.md, ../bench/RESULTS.md.

## Build

```bash
cargo build --release -p dsx --features cuda    # CUDA_ARCHS=86 for RTX 30xx (default 86,120); binaries in ../target/release
cargo test --release                            # CPU tests (core: formats, numerics, server; CPU expert kernels)
cargo test --release -p dsx --features cuda     # + GPU kernel tests (gemv vs CPU decoders, top-k, handshake)
```

## Commands

| | |
|---|---|
| `dsx ref --model DIR --ids ...` | CPU reference forward, token by token, exact model.py semantics (FP8/FP4 checkpoint dir, or a GGUF + `--engram DIR`) |
| `dsx cmp --model M --ids ...` | GPU decode next to the CPU reference, per-token logit diff; `--no-ref -n N` decodes greedily; `--main-gb/--aux-gb/--arena-gb` place experts |
| `dsx gen --model GGUF --engram DIR --ids @file -n N` | chunked prefill, then decode; `--check` reruns the prompt token by token and compares; `--bench-verify T` / `--check-verify T` time / check T-token verify passes |
| `dsx eval --model GGUF --engram DIR --eval DIR` | KL / top-1 / perplexity on Lucebox's eval set (`--decode`: token by token; `--from N`: positions N+) |
| `dsx spec --model DIR --ids ...` | DSpark (the checkpoint's draft stack) acceptance on the CPU reference |
| `dsx merge FIRST_SHARD OUTPUT` | join split GGUFs and verify tensor bytes |
| `dsx split INPUT PREFIX --shards N` | split a GGUF and verify tensor bytes |
| `dsx score --model GGUF --tokenizer FILE --request JSON --continuation TEXT` | use `dsx score --help` for request/continuation teacher-forced scoring arguments |

Debug: `DSX_DUMP=dir` (per-layer residual streams, ref vs GPU), `DSX_ROUTES=1` (expert picks), `DSX_PROF=1` (time per section),
`DSX_SYNC_MOE=1` (old host-synchronous expert path), `DSX_MOE_DEVICE=1` (device-driven expert kernels in the sync path),
`DSX_OLD_MOE=1` (VRAM experts keep their GGUF blocks and run moe_gu / moe_down instead of the repacked int8-mma kernels).
Placement experiments: `DSX_GPUS=0,2`, `DSX_AUX_ADAPTIVE=1/0`, `DSX_AUX_STREAM=1/0` (other GPUs' share of prefill's
expert stream), `DSX_STREAM_MAIN_W=x` (the main GPU's weight in that split, default 2), `DSX_ADAPT=N`, `DSX_ADAPT_AUX=N`
(in-flight swaps on other GPUs), `DSX_DECAY=x` (usage decay per token, default 0.97), `DSX_ROUTE_BIAS=x` (selection
bonus for VRAM experts; changes the model's routing). Profiling: `DSX_EVPROF=1` (GPU event times per decode stage).
Sensitivity: `DSX_NOISE=A-B:REL` (Gaussian noise on layers A..B's routed expert outputs in prefill).

## Layout

Implementation filenames below are under `nvidia/src/`. The `../core/src/` entry points to the shared core from this README’s directory.

| file | |
|---|---|
| `../core/src/` | `gguf.rs`, `safetensors.rs` (mmap readers), `formats.rs`, `numerics.rs` (block decoders: Q8_0, Q2_0, PTQ1_0, Q3_K, Q6_K, FP8 32x32, FP4; fake quant; RoPE + YaRN), `model.rs` (config, weight handles, the CPU reference forward), `dspark.rs` (draft stack reference), `server/` |
| `server/real.rs` | the GPU engine behind the server (prefix reuse, snapshots) |
| `cpu/` | AVX2 expert kernels (with AVX-VNNI or AVX-512 VNNI where the CPU has it), pinned thread pool, per-layer CPU MoE |
| `gpu.rs` | CUDA boundary: contexts, buffers, hugepage host memory, launches, cuBLAS, stream flag ops |
| `kernels/` | `dsx.cu` (dense path, attention, compressor, indexer, router, prefill helpers), `moe.cuh`, `expert_fast.cuh` (repacked VRAM experts, int8 mma, T tokens), `topk.cuh` |
| `gpumodel.rs` | GPU decode: GPU roles by measured link, dense half on the main GPU, experts on every GPU and the CPU, sync-free per-layer handoff |
| `gpumodel/prefill.rs` | prefill: encoder for every token, decoder dependency cone, grouped expert GEMMs |
| `experts.rs` | VRAM expert stores (residency table) and the hugepage RAM arena |
| `handoff.rs` | mapped-memory exchange + CPU expert worker thread |
| `topk.rs` | GPU radix top-k / candidate blocks for the sparse indexer |

## Automatic CUDA peer transfers for prefill

With auxiliary prefill GPUs, startup checks CUDA peer access and verifies a 1 MiB
copy in each direction. By default, each direction must also beat pinned host
staging by at least 10% in median elapsed time across five transfers. A rejected
pair falls back to host staging. Check the `P2P` startup logs for the
decision, timings and enabled features. These checks run at startup only.

| Environment variable | Unset or `auto` | `0` | `1` |
|---|---|---|---|
| `DSX_P2P` | Check correctness and speed | Skip probing and disable all peer paths | Check correctness only |
| `DSX_PREFILL_PEER_BALANCE` | Enable on confirmed NVLink | Disable | Allow on other verified links |
| `DSX_PREFILL_PEER_INDEXER` | Enable on confirmed NVLink | Disable | Allow on other verified links |
| `DSX_PREFILL_PEER_ATTENTION` | Enable on confirmed NVLink | Disable | Allow on other verified links |

The last three settings require an accepted peer path. DSX matches CUDA UUIDs to
`nvidia-smi topo -m` using the device list from `nvidia-smi`. If topology is
unavailable, only direct transfers are automatic. Expert balancing requires
two GPUs with streaming enabled on the auxiliary GPU and can change floating
point summation order. Indexer splitting still requires dense encoder queries
(32 heads of width 128), matching FMA modes, at least 64 rows and 8192
visible keys, and sufficient scratch. Selection runs locally on each GPU when it
fits. `DSX_P2P` is the global switch for peer paths. The prefill settings do not
enable peer transfers during decode.

### Encoder attention on two GPUs

On a verified NVLink pair, the 1214 T16 layout can split Q-B, sparse attention
and O-A into two groups of 32 heads. Check for `prefill attention TP enabled`
at startup and `prefill attention TP dispatched` on the first eligible chunk.
`DSX_PREFILL_PEER_ATTENTION=1` also allows other verified links, which have not
been measured. Set `DSX_PREFILL_PEER_ATTENTION=0` to keep the other peer
optimizations, or `DSX_P2P=0` to disable all of them.

This path requires two SM80+ GPUs, Q8_0 projections, buffer reuse
(`DSX_PREFILL_REUSE_BUFFERS=1`), a 4096-token chunk, at most 262144 context
tokens and no loop adapter. Encoder chunks with fewer than 1024 rows and all
decoder layers use the existing path. The main GPU owns the KV cache. The
auxiliary GPU refreshes its temporary copy at each KV source, including after
session restoration.

Startup reserves 512 MiB on the auxiliary GPU. Automatic placement can hold
fewer experts and must retain at least 256 MiB of expert capacity. Explicit
expert budgets are preserved. If startup checks or scratch allocation fail,
attention stays on the main GPU. Errors during execution propagate normally.

## Prefill checkpoint

The [October 25 profile](../bench/results/2026-10-25-prefill/README.md) measures about 1,008 tok/s for fresh 8K prompts
with an 8K chunk and 256K context allocation. Its four prefill options remain off by default. `prefill-bench` records
cold and warm full-prompt passes with state reset between rounds; `t16-prefill-audit` compares the new kernels
against their unchanged references. Both require the `cuda` feature.
