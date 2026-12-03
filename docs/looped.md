# Loop adapter (`--loop`)

`--loop DIR` runs DeepSeek-V4.1-Flash with the loop adapter from
[sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash),
trained with [jasontitus/mlx-stq-trainer](https://github.com/jasontitus/mlx-stq-trainer). The adapter stays off unless
you pass this flag.

The adapter is designed as a looped transformer that runs layers 24–35 twice per token. Measurements in dsx show that
the extra pass adds no gain. The entire gain comes from a LoRA fine-tune on layers 24–39. A single pass gets that gain
at stock speed, and an [overlay](overlays.md) can merge the LoRA into the weights at no extra runtime cost.

## What the adapter contains

| File | What it is | Measured share of the gain |
|---|---|---|
| `core/adapter.safetensors` | rank-16 LoRA on layers 24–35 (attention `wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`; shared expert `w1`, `w2`, `w3`) | about two thirds |
| `coda/adapter.safetensors` | the same LoRA on layers 36–39 | about one third |
| `entry.safetensors` | a gated, low-rank mix of the previous pass's output and the state before layer 24, applied where a later pass starts | none |

The author trained the adapter for 300 steps on DeepSeek-V4.1-Flash's own verified, mostly-code answers, with a KL
penalty to the stock model. By design, the adapter applies the core LoRA only from the second pass on. That design
makes the gain look tied to the loop, even though the loop itself is not needed.

## Results

These results use teacher-forced decode on the T16 model over 2 × 1,023 tokens of held-out Lucebox 1017 web text. Every
run uses the same expert placement (`--main-gb 13.0`, `DSX_ADAPT=0`, deferral off). Fixed placement matters because CPU
and GPU expert kernels round differently, and placement alone shifts NLL by about 0.02 on 256 tokens.

| Setup | NLL | Change | KL vs FP8 | Decode tok/s |
|---|---|---|---|---|
| Stock | 2.1380 | | 0.2046 | 17.05 |
| Loop, 2 passes (the adapter as designed) | 2.0683 | −0.070 | 0.1952 | 12.78 |
| 1 pass, whole adapter (`DSX_LOOP_FOLD=1`) | 2.0670 | −0.071 | 0.1957 | 16.62 |
| 1 pass, entry off | 2.0678 | −0.070 | 0.1961 | 16.64 |
| 1 pass, coda LoRA off | 2.0807 | −0.057 | 0.1923 | 16.73 |
| 1 pass, core LoRA off | 2.1095 | −0.029 | 0.1976 | 16.91 |
| Coda LoRA only | 2.1141 | −0.024 | 0.1984 | 16.88 |
| Merged overlay, no `--loop` | 2.0653 | −0.073 | 0.1969 | 16.99 |
| Training-free loop, 2 passes (`DSX_LOOP_PLAIN=1`) | 2.2370 | +0.099 | 0.3096 | 12.98 |
| Training-free loop, 3 passes | 2.4125 | +0.275 | 0.5092 | 10.49 |

The two-pass loop and the single pass stay within 0.002 nats of each other, while the second pass costs 25% of decode
speed without adding any gain. The entry module has no effect. The core LoRA provides most of the gain, and the coda
LoRA provides the rest. The merged overlay keeps the full gain at stock speed. Repeating layers 24–35 on their own
output without training raises NLL by 0.10 at two passes and 0.28 at three, and increases KL against FP8 to 0.31 and
0.51.

The measurements below use the reference serving settings: deferral rank 3, FP8 Engram projections, and adaptive
residency.

| Setup | NLL | Change | KL vs FP8 | Eval decode tok/s | Server tok/s | 9.6K-token prompt, first token |
|---|---|---|---|---|---|---|
| Stock | 2.1517 | | 0.2217 | 34.85 | 35.67 | 12.25 s |
| Merged overlay | 2.0827 | −0.069 | 0.2149 | 34.94 | 35.34 | 12.22 s |
| `--loop`, 1 pass | 2.0847 | −0.067 | 0.2119 | 32.89 | 33.40 | 12.23 s |
| `--loop`, 2 passes | 2.0865 | −0.065 | 0.2198 | 26.15 | 26.40 | 14.42 s |

The eval columns run on the same 2 × 1,023 tokens with `DSX_DEFER=3 DSX_ENGRAM_FP8=1 DSX_TIER=0` and default adaptive
residency. The server columns run `dsx-server --defer-rank 3 --ctx 131072 --arena-gb 110` with FP8 Engram projections,
measuring 512 generated tokens after a 49-token prompt and a 9,564-token prompt in 4,096-token chunks. Under adaptive
residency, the single pass runs 5–6% slower than stock, a larger slowdown than at fixed placement, because the adapter's
140 MB on GPU0 displaces 23 resident experts.

Earlier CPU reference runs (`dsx ref-eval`) showed the same result on two small sets: NLL changed by −2% on 256 tokens
of web text and −3% on 320 tokens of post-cutoff code. Removing the loop state ("anchor-only") kept most of that gain.
Because an anchor-only entry never reads the first pass's output, that run was already a single LoRA pass plus a
discarded one.

## Usage

```
./target/release/dsx-server ... --loop /models/Looped-DeepSeek-V4.1-Flash               # the adapter as designed (2 passes)
DSX_LOOP_FOLD=1 ./target/release/dsx-server ... --loop /models/Looped-DeepSeek-V4.1-Flash  # one pass: same gain, ~stock speed
```

`dsx eval` and the other subcommands accept the same flags:

| Flag / variable | Effect |
|---|---|
| `--loop DIR` (`DSX_LOOP`) | load the adapter: `loop.json`, `entry.safetensors`, `core/` and `coda/adapter.safetensors` |
| `--loop-passes N` (`DSX_LOOP_PASSES`) | passes over the core, default 2 (the adapter was trained with up to 3) |
| `DSX_LOOP_FOLD=1` | drop the stock first pass; the remaining passes start from the state before the core |
| `DSX_LOOP_ANCHOR_ONLY=1` | entries read only the state before the core, not the previous pass |
| `DSX_LOOP_PLAIN=1` | training-free looping: repeat the core on its own output, adapter weights zeroed |
| `DSX_LOOP_ZERO=1` | zero the adapter (checks the loop plumbing: identical to stock at equal placement) |
| `DSX_LOOP_ABLATE=core,coda,entry` | switch parts of the adapter off |
| `DSX_LOOP_CD=w` | LoopCD-Hidden on the last pass ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185)) |

The adapter weights take about 140 MB of GPU0 memory and displace a few resident experts. `--loop` does not work with
`--dspark` and requires the CPU expert worker (a GGUF model). With two passes, the extra visits enlarge the decoder
cone, so any prompt longer than one prefill chunk needs `--chunk` of at least 3,968 tokens. One pass keeps the stock
2,432.

## How dsx runs it

Instead of stepping through layers in order, each token follows a list of (layer, pass) visits: layers 0–23 once,
layers 24–35 once per pass, then layers 36–39. The CPU worker and the aux GPU index their handoff slots and deferral
parity by visit. Every visit that feeds a pass entry completes its deferred experts first. Each later pass keeps its own
128-token sliding-window KV ring, which dsx saves and restores with prompt-cache snapshots. Only layers before the core
write to the compressed KV and indexer caches, which `--loop` verifies at load. Each LoRA site runs two small kernels
(down to rank 16, then up and add), and dsx skips the fused epilogues of the affected matmuls on LoRA visits. The
implementation is in `core/src/looped.rs`, `nvidia/src/gpumodel/looped.rs`, and `nvidia/src/kernels/loop.cuh`.

## Merging the adapter into an overlay

Because the gain comes from a LoRA, you can merge the adapter into the dense weights. `quant/overlay_gguf.py --lora DIR`
reads each of the 8 matrices in layers 24–39 from DeepSeek's FP8 release, adds `scale · (A B)ᵀ`, and quantizes them to
Q8_0 in the same format the T16 model uses. Passing `--check` verifies that the quantizer reproduces the base weights
byte for byte:

```
python3 quant/overlay_gguf.py loop-lora-overlay.gguf DeepSeek-V4.1-Flash-1017-dsx-t16.gguf \
  /models/DeepSeek-V4.1-Flash-1017 24-39 \
  attn.wq_a,attn.wkv,attn.wq_b,attn.wo_a,attn.wo_b,ffn.shared_experts.w1,ffn.shared_experts.w3,ffn.shared_experts.w2 \
  --check /models/DeepSeek-V4.1-Flash-1017 --lora /models/Looped-DeepSeek-V4.1-Flash
./target/release/dsx-server ... --overlay loop-lora-overlay.gguf
```

The overlay is 2.75 GB and contains 128 Q8_0 matrices. The LoRA changes each matrix by 0.1–0.4% of its norm, about the
size of a Q8_0 step. The measurements above show that this rounding keeps the full gain at stock speed and stock
residency: NLL −0.073 at fixed placement and −0.069 with the serving settings.

A built copy is on Hugging Face:
[lxe/DeepSeek-V4.1-Flash-1017-dsx-t16-looped-lora-overlay](https://huggingface.co/lxe/DeepSeek-V4.1-Flash-1017-dsx-t16-looped-lora-overlay)
(2.75 GB). It needs no `--loop` support, only `--overlay`.

## Caveats

The results above are likelihood measurements on 2,046 tokens of web text against DeepSeek's FP8 outputs. They do not
measure task quality. The adapter's card reports LiveCodeBench v6 gains from 25/33 to 28/33 at full precision using one
seed on 33 problems, with the stock and looped runs on different infrastructure. dsx has not reproduced a task
benchmark.
