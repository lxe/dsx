import numpy as np, sys
"""per-position KL / NLL / hesitation mass from `dsx eval --per-pos --watch`. usage: analyze.py DIR
DIR holds win/ and cut/ (convert.py output for the 4 windows and their last 2K cuts) and win.pp / cut.pp."""
T = sys.argv[1]
names = ["math 31", "math 32", "agentic 0", "swe 22"]
def load(n, L):
    pp = np.fromfile(f"{T}/{n}.pp", np.float64).reshape(4, L - 1, 4)   # nll, kl, top1, our hesitation mass
    th = np.fromfile(f"{T}/{n}/teacher_hes.f64", np.float64).reshape(4, L - 1)
    ids = np.fromfile(f"{T}/{n}/heldout.i32", np.int32).reshape(4, L)
    return pp, th, ids
W, WT, WI = load("win", 8192); C, CT, CI = load("cut", 2048)
print("cut tokens == window tokens 6144..8191:", [bool((WI[s, 6144:] == CI[s]).all()) for s in range(4)])
B = [(0, 1024), (1024, 2048), (2048, 4096), (4096, 6144), (6144, 8191)]
print(f"{'window':<10}" + "".join(f"{f'{a//1024}-{-(-b//1024)}K':>18}" for a, b in B))
for s in range(4):
    print(f"{names[s]:<10}" + "".join(f"{W[s,a:b,1].mean():>9.4f} ({W[s,a:b,0].mean():.2f})" for a, b in B))
print(f"{'all':<10}" + "".join(f"{W[:,a:b,1].mean():>9.4f} ({W[:,a:b,0].mean():.2f})" for a, b in B))
print("\nKL on the same 2,047 predictions: at window positions 6144-8190 vs the fresh 2K cut (each against its own FP8 run)")
for s in range(4):
    print(f"  {names[s]:<10} in window {W[s,6144:,1].mean():.4f}   fresh {C[s,:,1].mean():.4f}   top1 {W[s,6144:,2].mean():.3f} / {C[s,:,2].mean():.3f}")
print(f"  {'all':<10} in window {W[:,6144:,1].mean():.4f}   fresh {C[:,:,1].mean():.4f}")
print("\nhesitation-token mass, ours / FP8 (mean over positions), by bucket")
for s in range(4):
    print(f"{names[s]:<10}" + "".join(f"{W[s,a:b,3].mean():>9.4f}/{WT[s,a:b].mean():.4f}" for a, b in B))
print(f"{'all':<10}" + "".join(f"{W[:,a:b,3].mean():>9.4f}/{WT[:,a:b].mean():.4f}" for a, b in B))
# positions where FP8 is uncertain about hesitating (0.05 < p < 0.95): our mass there
m = (WT > 0.05) & (WT < 0.95)
print(f"\nuncertain positions (FP8 hesitation 5-95%): n={m.sum()}, ours {W[...,3][m].mean():.4f} vs FP8 {WT[m].mean():.4f}")
m2 = WT > 0.5
print(f"positions where FP8 likely hesitates (>50%): n={m2.sum()}, ours {W[...,3][m2].mean():.4f} vs FP8 {WT[m2].mean():.4f}")
print(f"\ncuts: hesitation ours/FP8 {C[...,3].mean():.4f}/{CT.mean():.4f}; KL {C[...,1].mean():.4f}")
