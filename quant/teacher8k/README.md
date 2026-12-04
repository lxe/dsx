# Teacher-logit windows

Per-position quality against [brandonmusic's FP8 teacher logits](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits)
(8,192-token windows and their fresh 2,048-token cuts). Results: [docs/overthinking.md](../../docs/overthinking.md).

```bash
# windows 31, 32 (math), 0 (agentic), 22 (SWE) and their last 2K cuts (cut C = 4w + 3)
TOKENIZER=/models/DeepSeek-V4.1-Flash-1017/tokenizer.json python3 convert.py t8k/win 8192 eval-031.safetensors eval-032.safetensors eval-000.safetensors eval-022.safetensors
TOKENIZER=... python3 convert.py t8k/cut 2048 eval2k-127.safetensors eval2k-131.safetensors eval2k-003.safetensors eval2k-091.safetensors
DSX_DEFER=3 DSX_ENGRAM_FP8=1 DSX_TIER=0 ./target/release/dsx eval --model T16.gguf --eval t8k/win --seqs 4 --len 8192 \
  --decode --per-pos t8k/win.pp --watch t8k/win/hes_ids.i32
DSX_DEFER=3 DSX_ENGRAM_FP8=1 DSX_TIER=0 ./target/release/dsx eval --model T16.gguf --eval t8k/cut --seqs 4 --len 2048 \
  --decode --per-pos t8k/cut.pp --watch t8k/cut/hes_ids.i32
python3 analyze.py t8k
```

A window takes 4.24 GB and a cut 1.06 GB. `convert.py` keeps the teacher's top 256 log-probs per position.
