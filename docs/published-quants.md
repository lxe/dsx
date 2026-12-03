# Published DeepSeek-V4.1-Flash quants as T16 sources (December 2026)

As of 2026-12-03, requantizing a published Hugging Face quant of DeepSeek-V4.1-Flash-1017 into T16 will not reduce T16's
error at the same size and speed. T16 starts from DeepSeek's own FP8/FP4 weights. Requantizing another low-bit quant
adds a second rounding step on top of the first. That extra rounding only helps if the other release carries something
DeepSeek's weights lack: quantization-aware training, fine-tuned error correction, or better calibration data. None of
the releases below uses quantization-aware training or error correction. The parts worth borrowing are evaluation
data, calibration ideas, and one per-expert bit allocation.

## Releases

Each quality figure comes from its model card. Because the evaluations differ, only rows marked "Lucebox eval" compare
directly with T16 v1 (KL 0.196, [model card](../cards/dsx-t16/README.md)).

| Release | Method | Size | Quality as published | Trained? | Calibration published? |
|---|---|---|---|---|---|
| [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | GSQ scalar quant, one type per layer (RCO) | IQ2_XXS 248.8 GB total | task benchmarks only; no KL | no | per-tensor types |
| [unsloth UD](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | Dynamic V3.1 GGUF (replaced 2026-10-28) | UD-IQ1_M 250.4 GB | KL 0.314 (wiki), 0.241 (long 17K) | no | imatrix |
| [brandonmusic TrellisMX-K2](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2) / [K2-Mix](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2-Mix) | 2-bit trellis; K2-Mix picks per-expert widths by KL per byte | experts 138.7 / 141.6 GB | K2 0.1429 (2K sequences), 0.2158 (8K windows); K2-Mix 0.1306 (2K); own full-vocabulary eval | no | per-expert widths, [teacher logits](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits) |
| [peasantsmith Maya](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF) | GPTQ-style IQ2_XXS/IQ3_XXS, sequential calibration | 178 GB | KL 0.195, Lucebox eval | no | no |
| [Lucebox ROCMFP](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF) | ROCMFP2S/23S | experts 158–179 GiB | KL 0.194–0.253, Lucebox eval | no | 262K-token imatrix and the eval set |
| [icecubetr dsx 2.6/2.8/3.0-bit](https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit) | per-expert GPTQ | 188–214 GB | KL 0.197 / 0.158 / 0.128, Lucebox eval | no | no |
| [beamster Sushi STQ](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) | trellis, 2-D codewords | 120 GiB | KL 0.158, own eval | no | expert usage |
| [OsaurusAI JANGHT1.4](https://huggingface.co/OsaurusAI/DeepSeek-V4.1-Flash-1017-JANGHT1.4) | trellis, 1–2.5 bits per layer, per-row gains fit on activations, exact outlier columns | 92 GiB | KL 0.109–0.161, assistant tokens, own eval | no | no |
| [codebrandes A4NX](https://huggingface.co/codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw) | EXL3, 24-bit-state codebook | 166.8 GB | KL 0.119 chat / 0.207 WikiText, top-20 | no | no |
| [turboderp EXL3](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3) | EXL3 1.68 / 2.25 / 2.68 bpw | | KL chart only | no | no |
| [coolbho3k GRAFT](https://huggingface.co/coolbho3k/DeepSeek-V4.1-Flash-GRAFT-3bpw) | trellis on the FP4 grid, no rotation | 3.0 bpw | KL 0.0369 vs EXL3 0.0469 at 3 bpw | no | no |
| NVIDIA [NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4), Intel [AutoRound MXFP4](https://huggingface.co/intel-ai/DeepSeek-V4.1-Flash-MXFP4-Mixed-CT-AutoRound), AMD [Quark MXFP4](https://huggingface.co/amd/DeepSeek-V4.1-Flash-Quark-MXFP4) | 4-bit | 4-bit sizes | | no | no |

The search found no quantization-aware training, PV-tuning, AQLM fine-tunes, or LoRA error compensation for V4.1-Flash,
and no low-bit release from DeepSeek. It also found no V4.1 quants from ubergarm, bartowski, mradermacher, Thireus, or
Neural Magic, and no ik_llama.cpp KT/KS quants of V4.1 (only
[V4-Flash-0731](https://huggingface.co/KeinNiemand/DeepSeek-V4-Flash-0731-IK_GGUF)). The one trained artifact is the
[loop adapter](looped.md), which is a LoRA fine-tune rather than corrected weights.

## Worth trying in T16

None of these ideas changes the T16 format or its kernels, so dsx runs at the same speed.

1. **An independent evaluation.** brandonmusic's teacher logits are full-vocabulary FP32 (512 × 2,048 sequences and
   128 × 8,192 windows). T16 uses output gains selected on the Lucebox eval, so a second eval would show how much of
   T16's 0.196 comes from tuning to that set.
2. **A per-expert bit allocation check.** K2-Mix publishes per-expert widths chosen by measured KL per byte. Comparing
   those widths with T16's 1.5 / 2 / 2.5-bit mix costs nothing.
3. **Sequential calibration.** Maya computes each layer's Hessians from the outputs of earlier, already-quantized
   layers. T16's trellis experts lose 1.6–2.4× more from calibration to eval tokens than UD's experts do, a gap larger
   than any codebook difference ([t16.md](t16.md)). Sequential calibration targets that gap.
4. **Per-row output gains.** JANGHT fits a gain per output row on activations. T16 instead multiplies every output by
   one gain per matrix type (×1.13 or ×1.04). Per-row gains fold into T16's existing output scales.

Published imatrix files from Lucebox and unsloth hold diagonal statistics only. Because T16's LDLQ needs full
Hessians, those imatrix files could at most rank importance.
