# Long reasoning: the model, the quant, or the engine? (December 2026)

DeepSeek-V4.1-Flash-1017 served by dsx often thinks for 10,000–25,000 tokens before it answers. This note checks
where that length comes from. In short, it comes from the model. DeepSeek's own FP8 weights on hosted providers think
just as long on the same problems with the same settings. dsx renders the same prompt as DeepSeek's encoder, and the
T16 quant does not put extra probability on hesitation words like "Wait". The quant does lose accuracy in long agentic
contexts, but other low-bit quants of this model lose it there too, in DeepSeek's own reference engine.

## Sampling and thinking settings

| Setting | Value | Source |
|---|---|---|
| `temperature` | 1.0 | [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| `top_p` | 1.0 (the tech report's agent evals used 0.95) | model card; [tech report](https://arxiv.org/abs/2609.19969) |
| `top_k`, `min_p`, penalties | off | [Unsloth's guide](https://unsloth.ai/docs/models/deepseek-v4.1-flash); DeepSeek's API ignores `temperature` and the penalties in thinking mode ([API docs](https://api-docs.deepseek.com/guides/thinking_mode/)) |
| `max_tokens` | at least 256K | model card |
| `reasoning_effort` | `"low"` = 50, `"high"` = 75 (default), `"max"` = 100, written into the prompt as `Reasoning Effort: N` | the release's `encoding/README.md` |

dsx's defaults are temperature 1.0 and top-p 1.0. dsx maps effort names the way DeepSeek's API does: `minimal` and `low`
to 50, `medium`, `high` and `xhigh` to 75, `max` to 100. Effort is the setting that controls length. The tech report
measures responses 2.0–3.1× longer at effort 100 than at 25, and says efforts of 60–80 keep most of the accuracy at
under half the tokens of effort 100. For routine agent work, `low` (50) is the setting to try first.
[vLLM's recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash) maps `high` to 50 rather than 75, so a request
tuned on vLLM at `high` matches dsx at `low`.

## The prompt matches DeepSeek's encoder

dsx counts the same prompt tokens as DeepSeek's reference `encoding.py` for a plain question (67 tokens), a first turn
with two tools (372), and a multi-turn agent conversation with earlier reasoning, a tool call and a tool result (519).
Five FP8 providers on OpenRouter (Parasail, Morph, Cohere, Makora, Pareto Inference) count the same as dsx. InferenceNet
counted 25 fewer tokens at effort `high`, which suggests it leaves out the effort line.

## Hosted FP8 thinks as long as dsx

These runs use three math problems at effort `high`, temperature 1.0, top-p 1.0 and a 32,768-token cap. The problems
are S01 and S02 from [amd/tools/overthink_probe.py](../amd/tools/overthink_probe.py), plus "how many n ≤ 1000 make
n² + n + 41 composite". Hosted runs went to the Parasail and Morph FP8 endpoints, pinned through OpenRouter. dsx ran T16
with the [looped LoRA overlay](looped.md) and no hesitation penalty. Every finished answer was correct.

| Problem | Hosted FP8: completion tokens | dsx T16: completion tokens |
|---|---|---|
| S01 | 10.0K–23.6K, median 16.2K (9 runs) | 8.7K–13.2K, median 11.3K (4 runs) |
| S02 | 10.6K–23.1K, median 17.3K (8 runs) | 14.9K–25.2K, median 18.7K (4 runs) |
| n² + n + 41 | 6 of 8 runs hit the 32K cap; 2 answered at 23K and 30K | not run at 32K |

The `seed` parameter does not reproduce samples on these providers: Parasail's two runs with seed 1 diverged at
character 68. The comparison above is therefore between length distributions. The hosted log-probs cover only the
answer, not the reasoning.

## Teacher-forced comparison against FP8 logits

[brandonmusic's teacher logits](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits)
hold full-vocabulary FP8 logits from DeepSeek's reference implementation. They cover 128 windows of 8,192 tokens, plus
the same tokens cut into fresh 2,048-token sequences. `dsx eval --per-pos FILE --watch IDS` writes the NLL, KL and
top-1 agreement at every position, plus the probability mass on a list of token ids. The scripts are in
[quant/teacher8k](../quant/teacher8k). These runs use four windows at the serving settings (deferral rank 3, FP8 Engram
projections, the looped LoRA overlay), with teacher-forced decode.

KL against FP8 by position (NLL in parentheses):

| Window | 0–1K | 1–2K | 2–4K | 4–6K | 6–8K |
|---|---|---|---|---|---|
| math 31 (thinking) | 0.372 (1.69) | 0.047 (0.57) | 0.123 (0.55) | 0.029 (0.48) | 0.034 (0.56) |
| math 32 (thinking) | 0.369 (1.55) | 0.032 (0.31) | 0.020 (0.27) | 0.085 (0.86) | 0.105 (0.80) |
| agentic 0 (web search) | 0.445 (2.51) | 1.133 (4.55) | 1.404 (5.23) | 1.162 (4.50) | 1.318 (5.34) |
| SWE agent 22 | 0.153 (0.52) | 0.208 (0.92) | 0.541 (1.36) | 0.956 (2.27) | 0.986 (1.86) |

Hesitation words: the server's 52 hesitation tokens ("Wait", "But", "Alternatively", ...) get 0.0072 of dsx's
probability on average against 0.0075 from FP8. At the 163 positions where FP8 itself is more than 50% likely to
hesitate, dsx gives those tokens 0.72 against FP8's 0.80. The quant does not add hesitation. This also explains why
`--hesitation-penalty` mostly makes the model rephrase: the penalty pushes the model away from FP8 rather than back
toward it.

Agentic and SWE windows get worse as the context grows. On the same last 2,047 tokens, dsx's KL is 1.318 inside the
agentic window and 0.436 in the fresh 2K cut. For the SWE window the same comparison gives 0.986 and 0.242. These
engine settings were each changed separately on the agentic window, and none of them removed the growth:

| Change on agentic window 0 | KL |
|---|---|
| serving settings | 1.168 |
| prefill instead of decode (agentic and SWE windows together) | 1.166 |
| expert deferral off | 1.321 |
| FP8 Engram projections off | 1.164 |
| official FP8 Engram tables instead of IQ4_NL | 1.178 |
| no looped LoRA overlay | 0.916 |

brandonmusic's 2-bit K2 quant, scored in DeepSeek's reference implementation, shows the same pattern in its
[per-window results](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2/tree/main/evaluation).
K2 scores 0.802 on agentic window 0 and 0.305 on its last 2K cut, and 0.469 against 0.248 on SWE window 22. Over all 128
windows, K2's agentic windows run 2.26× and its SWE windows 2.33× their fresh cuts, while math runs 1.00× and most
other domains run below 1. dsx follows the same per-window pattern at about 1.4× K2's KL, which fits T16's lower bit
width. The growth on long agentic contexts comes from low-bit expert quantization, not from the dsx engine.

The looped LoRA overlay lowers NLL on web text, but it moves the agentic window 0.25 nats further from FP8. The
adapter was trained on DeepSeek's own code-heavy math answers, not on agent traffic.
