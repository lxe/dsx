"""t16_qworker.py WID DUMPDIR PACKDIR: isolated single-GPU worker for T16 v2 quantization.

Upgrades over v1 (grounded in inference-techniques):
- Empirical-Bayes count-adaptive per-expert Hessian shrinkage for gate/up toward layer-shared mean H1_mean
  (H_eff = (H1 + alpha_gu * H1_mean) / (n_fit + alpha_gu)); unseen experts fall back to H1_mean instead of I.
- Count-adaptive isotropic ridge for down_proj (expert-private SwiGLU basis):
  H_eff = (H2 + alpha_dn * scale * I) / (n_fit + alpha_dn), scale = trace(H2) / (n_fit * d).
- Separate configurable LDLQ damping T16_SIGMA_GU / T16_SIGMA_DN (default T16_SIGMA=2.0).
- Mandatory dequantized relative RMSE gate computed against saved original W_orig (before quantize_exl3's
  in-place mutation), catching any silent kernel/tile corruption immediately.
"""
import glob, json, math, os, sys, time
import torch

torch.set_num_threads(int(os.environ.get("Q_THREADS", "2")))
import exllamav3.modules.quant.exl3_lib.quantize as QZ  # noqa: E402
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

wid, dumpdir, packdir = sys.argv[1], sys.argv[2], sys.argv[3]
SIGMA = float(os.environ.get("T16_SIGMA", "2.0"))
SIGMA_GU = float(os.environ.get("T16_SIGMA_GU", str(SIGMA)))
SIGMA_DN = float(os.environ.get("T16_SIGMA_DN", str(SIGMA)))
ALPHA_GU = float(os.environ.get("T16_ALPHA_GU", "256.0"))
ALPHA_DN = float(os.environ.get("T16_ALPHA_DN", "8.0"))
MAX_REL_RMSE = float(os.environ.get("T16_MAX_REL_RMSE", "0.70"))

dev = torch.device("cuda:0")
CM = [(t % 16) * 16 + t // 16 for t in range(256)]
assert QZ.tensor_core_perm(dev).tolist() == CM, "exllamav3 build without column-major tile order"
assert QZ.codebook_mul1_mult == 0x3A2F, "exllamav3 build without T16 codebook"

_SHARED_CACHE = {}


def get_shared_h1(L):
    if L in _SHARED_CACHE:
        return _SHARED_CACHE[L]
    p = os.path.join(dumpdir, f"L{L:02d}", "shared.pt")
    if os.path.exists(p):
        obj = torch.load(p, map_location="cpu")
        h = obj["H1_mean"].to(dev, torch.float32)
        _SHARED_CACHE.clear()
        _SHARED_CACHE[L] = h
        return h
    return None


def layout(L):
    return (1.5, 1.5, 2) if L < 20 else (2, 2, 2.5)


def build_hessian(role, H, n_fit, k, H1_shared):
    if role in ("gate", "up"):
        if H1_shared is not None and ALPHA_GU > 0:
            if H is None or n_fit <= 0:
                return H1_shared.clone()
            return (H.to(dev, torch.float32) + ALPHA_GU * H1_shared) / float(n_fit + ALPHA_GU)
        if H is None or n_fit <= 0:
            return H1_shared.clone() if H1_shared is not None else torch.eye(k, device=dev)
        return H.to(dev, torch.float32) / float(n_fit)
    else:
        if H is None or n_fit <= 0:
            return torch.eye(k, device=dev)
        Hm = H.to(dev, torch.float32)
        if ALPHA_DN > 0:
            scale = float(Hm.diagonal().sum()) / float(n_fit * k)
            if not math.isfinite(scale) or scale <= 0.0:
                return torch.eye(k, device=dev)
            Hm = Hm.clone()
            Hm.diagonal().add_(ALPHA_DN * scale)
            return Hm / float(n_fit + ALPHA_DN)
        return Hm / float(n_fit)


def exl3(W, H_eff, K, sigma, key):
    """W [out, in] -> exllamav3 tensors for W^T (in, out) + verified rel-RMSE and gains."""
    Wt_orig = W.t().contiguous().clone()  # saved before quantize_exl3 mutates input in place
    H_data = {
        "H": H_eff.clone(),
        "first_key": key,
        "count": 1,
        "finalized": False,
        "num_total": 0,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "device": dev,
    }
    qa = {"K": K, "seed": 1, "apply_out_scales": None, "devices": [dev], "mul1": True, "sigma_reg": sigma}
    wq, proxy, packed = quantize_exl3(Wt_orig.clone(), H_data, qa, return_weight_q=True)
    Wq = wq.float()
    assert torch.isfinite(Wq).all(), f"{key}: non-finite dequantized weights"
    w_norm2 = float(Wt_orig.square().sum())
    wrel = float((Wq - Wt_orig).square().sum()) / max(w_norm2, 1e-12)
    rel_rmse = math.sqrt(max(wrel, 0.0))
    assert math.isfinite(rel_rmse) and rel_rmse < MAX_REL_RMSE, f"{key}: rel_rmse={rel_rmse:.4f} >= {MAX_REL_RMSE}"
    HW = H_eff @ Wt_orig
    hw_dot = float((Wt_orig * HW).sum())
    st = {
        "proxy": float(proxy),
        "wrel": wrel,
        "rel_rmse": rel_rmse,
        "gain": float((Wq * Wt_orig).sum()) / max(w_norm2, 1e-12),
        "gain_h": float((Wq * HW).sum()) / max(hw_dot, 1e-12) if hw_dot > 0 else 1.0,
    }
    return packed, st


def process(L, f):
    t0 = time.time()
    d = torch.load(f, map_location="cpu")
    e = d["ex"]
    n_fit = int(d["n_fit"])
    kg, ku, kd = layout(L)
    H1_shared = get_shared_h1(L)
    st = {
        "L": L,
        "ex": e,
        "n_fit": n_fit,
        "bits": [kg, ku, kd],
        "sigma_gu": SIGMA_GU,
        "sigma_dn": SIGMA_DN,
        "alpha_gu": ALPHA_GU,
        "alpha_dn": ALPHA_DN,
        "hessian": d["H1"] is not None,
        "shared_h1": H1_shared is not None,
        "order": "column-major",
    }
    out = {}
    H1_eff = build_hessian("gate", d["H1"], n_fit, d["W1"].shape[1], H1_shared)
    H2_eff = build_hessian("down", d["H2"], n_fit, d["W2"].shape[1], None)
    for role, Wk, Heff, K, sig in (
        ("gate", "W1", H1_eff, kg, SIGMA_GU),
        ("up", "W3", H1_eff, ku, SIGMA_GU),
        ("down", "W2", H2_eff, kd, SIGMA_DN),
    ):
        packed, ms = exl3(d[Wk].to(dev).float(), Heff, K, sig, f"L{L:02d}.e{e:03d}.{role}")
        st.update({f"{n}_{role}": v for n, v in ms.items()})
        for n, t in packed.items():
            out[f"L{L:02d}.e{e:03d}.{role}.{n}"] = t.detach().reshape(()) if n == "mul1" else t.detach()
    out = {k: v.contiguous().cpu() for k, v in out.items()}
    st["seconds"] = round(time.time() - t0, 2)
    pd = os.path.join(packdir, f"L{L:02d}")
    os.makedirs(pd, exist_ok=True)
    tmp = os.path.join(pd, f"e{e:03d}.safetensors.tmp.{wid}")
    save_file(out, tmp, metadata={"stats": json.dumps(st)})
    os.replace(tmp, os.path.join(pd, f"e{e:03d}.safetensors"))
    return e, st


def main():
    tag = f".claim{wid}"
    L = int(os.environ.get("T16_FIRST_LAYER", "0"))
    last = int(os.environ.get("T16_LAST_LAYER", "39"))
    print(
        f"w{wid} start L{L}..L{last} alpha_gu={ALPHA_GU} alpha_dn={ALPHA_DN} "
        f"sigma_gu={SIGMA_GU} sigma_dn={SIGMA_DN}",
        flush=True,
    )
    while L <= last:
        ld, pd = os.path.join(dumpdir, f"L{L:02d}"), os.path.join(packdir, f"L{L:02d}")
        mine = sorted(glob.glob(os.path.join(ld, f"e*.pt{tag}")))
        free = sorted(glob.glob(os.path.join(ld, "e*.pt")))
        f = None
        for c in mine + free:
            e = int(os.path.basename(c)[1:4])
            if os.path.exists(os.path.join(pd, f"e{e:03d}.safetensors")):
                try:
                    os.remove(c)
                except FileNotFoundError:
                    pass
                continue
            if c.endswith(tag):
                f = c
                break
            try:
                os.rename(c, c + tag)
                f = c + tag
                break
            except FileNotFoundError:
                continue
        if f is None:
            if os.path.exists(os.path.join(ld, "DONE")) and not glob.glob(os.path.join(ld, "e*.pt*")):
                L += 1
            elif not os.path.isdir(ld) and any(os.path.isdir(os.path.join(dumpdir, f"L{M:02d}")) for M in range(L + 1, 40)):
                L += 1
            else:
                time.sleep(3)
            continue
        e, st = process(L, f)
        os.remove(f)
        print(
            f"w{wid} L{L:02d} e{e:03d} {st['seconds']:.2f}s n={st['n_fit']} "
            f"rmse={st['rel_rmse_gate']:.3f}/{st['rel_rmse_up']:.3f}/{st['rel_rmse_down']:.3f} "
            f"proxy={st['proxy_gate']:.4f}/{st['proxy_up']:.4f}/{st['proxy_down']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
