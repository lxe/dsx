"""t16_canary_sweep.py DUMPDIR [LAYERS]: fast out-of-domain sweep of (alpha_gu, sigma_gu, alpha_dn, sigma_dn)
on dumped L5/L20 canary experts (every 8th expert, with held-out xv/gv and LNN_shared.pt).

Measures true expert output relative MSE ||f_q(xv) - f(xv)||^2 / ||f(xv)||^2 on held-out eval activations,
both raw and with optimal scalar output gain, so we pick the mathematically best Empirical-Bayes shrinkage +
LDLQ damping pair for 1214 before committing GPU-hours to all 40 layers.
"""
import glob, json, math, os, sys, time
import torch
import torch.nn.functional as F

import exllamav3.modules.quant.exl3_lib.quantize as QZ
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

dev = torch.device("cuda:0")
assert QZ.codebook_mul1_mult == 0x3A2F, "needs T16 exllamav3 build"


def expert_f(x, W1, W3, W2, g, lim):
    gate = x @ W1.T
    up = x @ W3.T
    if lim > 0:
        up = up.clamp(-lim, lim)
        gate = gate.clamp(max=lim)
    return (F.silu(gate) * up * g) @ W2.T


def quant_one(W, H_eff, K, sigma, key):
    Wt = W.t().contiguous().clone()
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
    wq, _, _ = quantize_exl3(Wt, H_data, qa, return_weight_q=True)
    return wq.t().contiguous().float()


def main():
    dumpdir = sys.argv[1]
    layers = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["5", "20"])]
    max_ex = int(os.environ.get("CANARY_EXPERTS", "16"))  # 16 experts/layer = 32 experts total (~3 min on 5090)

    configs = [
        # (name, alpha_gu, sigma_gu, alpha_dn, sigma_dn)
        ("v1_baseline_a0_s2.0", 0.0, 2.0, 0.0, 2.0),
        ("eb_a256_s2.0", 256.0, 2.0, 8.0, 2.0),
        ("eb_a256_s1.0", 256.0, 1.0, 8.0, 1.0),
        ("eb_a256_s0.5", 256.0, 0.5, 8.0, 0.5),
        ("eb_a512_s1.5", 512.0, 1.5, 16.0, 1.5),
        ("eb_a512_s1.0", 512.0, 1.0, 16.0, 1.0),
        ("eb_a1024_s1.0", 1024.0, 1.0, 32.0, 1.0),
    ]

    results = {}
    for L in layers:
        sp = os.path.join(dumpdir, f"L{L:02d}_shared.pt")
        H1_shared = torch.load(sp, map_location="cpu")["H1_mean"].to(dev, torch.float32)
        files = sorted(glob.glob(os.path.join(dumpdir, f"L{L:02d}_e*.pt")))[:max_ex]
        kg, ku, kd = (1.5, 1.5, 2) if L < 20 else (2, 2, 2.5)
        print(f"\n=== Layer {L} ({len(files)} experts, K={kg}/{ku}/{kd}) ===", flush=True)
        # Preload to CPU to keep sweep fast
        items = [torch.load(f, map_location="cpu") for f in files]
        results[L] = {}
        for name, agu, sgu, adn, sdn in configs:
            t0 = time.time()
            tot_err_raw, tot_err_gain, tot_y2 = 0.0, 0.0, 0.0
            dot_yyq, dot_yqyq = 0.0, 0.0
            for d in items:
                xv = d["xv"].to(dev).float()
                gv = d["gv"].to(dev).float()
                if len(xv) == 0:
                    continue
                lim = float(d["lim"])
                n_fit = int(d["n_fit"])
                W1, W3, W2 = d["W1"].to(dev).float(), d["W3"].to(dev).float(), d["W2"].to(dev).float()
                Y = expert_f(xv, W1, W3, W2, gv, lim)
                y2 = float(Y.square().sum())
                if y2 <= 0:
                    continue
                H1_raw = d["H1"].to(dev).float()
                H2_raw = d["H2"].to(dev).float()
                if agu > 0:
                    H1_eff = (H1_raw + agu * H1_shared) / float(max(n_fit, 0) + agu)
                else:
                    H1_eff = H1_raw / float(max(n_fit, 1)) if n_fit > 0 else torch.eye(W1.shape[1], device=dev)
                if adn > 0 and n_fit > 0:
                    sc = float(H2_raw.diagonal().sum()) / float(n_fit * W2.shape[1])
                    H2_eff = H2_raw.clone()
                    H2_eff.diagonal().add_(adn * sc)
                    H2_eff /= float(n_fit + adn)
                else:
                    H2_eff = H2_raw / float(max(n_fit, 1)) if n_fit > 0 else torch.eye(W2.shape[1], device=dev)
                Q1 = quant_one(W1, H1_eff, kg, sgu, f"L{L}.g")
                Q3 = quant_one(W3, H1_eff, ku, sgu, f"L{L}.u")
                Q2 = quant_one(W2, H2_eff, kd, sdn, f"L{L}.d")
                Yq = expert_f(xv, Q1, Q3, Q2, gv, lim)
                tot_err_raw += float((Yq - Y).square().sum())
                tot_y2 += y2
                dot_yyq += float((Y * Yq).sum())
                dot_yqyq += float(Yq.square().sum())
            opt_g = dot_yyq / max(dot_yqyq, 1e-12)
            # Re-evaluate optimal single scalar gain on the same aggregate dot products: ||opt_g * Yq - Y||^2
            tot_err_gain = tot_y2 - (dot_yyq * dot_yyq) / max(dot_yqyq, 1e-12)
            rel_raw = tot_err_raw / max(tot_y2, 1e-12)
            rel_gain = tot_err_gain / max(tot_y2, 1e-12)
            results[L][name] = {
                "rel_raw": round(rel_raw, 6),
                "rel_gain": round(rel_gain, 6),
                "opt_gain": round(opt_g, 4),
                "sec": round(time.time() - t0, 1),
            }
            print(
                f"  {name:22s}: rel_raw={rel_raw:.5f}  rel_gain={rel_gain:.5f}  "
                f"(opt_gain={opt_g:.4f})  [{results[L][name]['sec']}s]",
                flush=True,
            )

    out_path = os.path.join(dumpdir, "canary_sweep.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"\nSaved sweep results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
