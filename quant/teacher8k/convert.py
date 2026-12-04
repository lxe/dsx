"""teacher logits safetensors -> dsx eval dir (heldout.i32, teacher_idx.i32, teacher_lp.f32 top-K) + fp8 hesitation mass.
usage: TOKENIZER=tokenizer.json convert.py OUTDIR LEN FILE...  (also writes hes_ids.i32 and teacher_hes.f64 [S*(LEN-1)]: the
teacher's probability mass on the server's hesitation tokens)"""
import sys, os, numpy as np, torch
from safetensors import safe_open
from tokenizers import Tokenizer
out, L, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
K = 256
os.makedirs(out, exist_ok=True)
tok = Tokenizer.from_file(os.environ.get("TOKENIZER", "tokenizer.json"))
WORDS = ["Wait", "But", "Alternatively", "Hmm", "However", "Actually", "Hold", "Perhaps", "Maybe", "Oh", "Oops", "Instead",
         "Again", "Recheck", "Double", "Verify"]
hes = set()
for w in WORDS:
    for v in (w, w.lower(), " " + w, " " + w.lower()):
        i = tok.token_to_id(v)
        if i is None:
            e = tok.encode(v, add_special_tokens=False).ids
            i = e[0] if len(e) == 1 else None
        if i is not None: hes.add(i)
hes = sorted(hes); print("hesitation ids", len(hes), flush=True)
np.array(hes, np.int32).tofile(f"{out}/hes_ids.i32")
hid = torch.tensor(hes)
ids_all, idx_all, lp_all, hm_all = [], [], [], []
for f in files:
    with safe_open(f, "pt") as st:
        ids = st.get_tensor("input_ids").to(torch.int32)
        lg = st.get_slice("logits")
        assert ids.numel() == L, (f, ids.numel())
        ids_all.append(ids.numpy())
        for a in range(0, L - 1, 512):
            b = min(a + 512, L - 1)
            x = lg[a:b].float()
            lp = x - torch.logsumexp(x, -1, keepdim=True)
            v, i = lp.topk(K, -1)
            idx_all.append(i.to(torch.int32).numpy()); lp_all.append(v.numpy())
            hm_all.append(lp[:, hid].exp().sum(-1).double().numpy())
    print(f, "done", flush=True)
np.concatenate(ids_all).astype(np.int32).tofile(f"{out}/heldout.i32")
np.concatenate(idx_all).astype(np.int32).tofile(f"{out}/teacher_idx.i32")
np.concatenate(lp_all).astype(np.float32).tofile(f"{out}/teacher_lp.f32")
np.concatenate(hm_all).astype(np.float64).tofile(f"{out}/teacher_hes.f64")
print("CONVERT_DONE", out, len(files), "seqs", flush=True)
