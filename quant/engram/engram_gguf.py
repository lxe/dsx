#!/usr/bin/env python3
"""Quantize the official DeepSeek-V4.1-Flash checkpoint's Engram tables into one GGUF table
(per_layer_token_embd.weight [256, total_rows]) in either Q6_K (type 14, 210 B/row, ~161 GB)
or IQ4_NL (type 20, 144 B/row, ~111 GB).

Usage: engram_gguf.py [--type q6_k|iq4_nl] FP8_DIR OUT.gguf ENGRAM_QUANT_BINARY
"""
import argparse, json, os, struct, subprocess, sys

ALIGN = 32
TYPES = {
    "q6_k": (14, 210, "Q6_K"),
    "iq4_nl": (20, 144, "IQ4_NL"),
}


def gguf_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def tensor_loc(fp8, name):
    idx = json.load(open(os.path.join(fp8, "model.safetensors.index.json")))["weight_map"]
    path = os.path.join(fp8, idx[name])
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    t = h[name]
    return path, 8 + n + t["data_offsets"][0], t["shape"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", dest="qtype", choices=sorted(TYPES), default="q6_k")
    ap.add_argument("fp8")
    ap.add_argument("out")
    ap.add_argument("tool")
    a = ap.parse_args()

    gguf_ty, row_bytes, label = TYPES[a.qtype]
    cfg = json.load(open(os.path.join(a.fp8, "config.json")))
    cfg = cfg.get("text_config", cfg)
    layers, dim = cfg["engram_layer_ids"], cfg["engram_head_dim"]
    assert dim == 256, dim
    parts = []
    for l in layers:
        wp, wo, ws = tensor_loc(a.fp8, f"layers.{l}.engram.embed.weight")
        sp, so, ss = tensor_loc(a.fp8, f"layers.{l}.engram.embed.scale")
        assert wp == sp and ws[1] == dim and ss == [ws[0], dim // 32], (wp, sp, ws, ss)
        parts.append((l, wp, wo, so, ws[0]))
    total = sum(p[4] for p in parts)
    assert total == sum(cfg["engram_num_embeddings"]), (total, cfg["engram_num_embeddings"])
    tag = "1214" if "1214" in os.path.basename(a.fp8.rstrip("/")) else "1017"
    kv = [
        ("general.name", 8, gguf_str(f"DeepSeek-V4.1-Flash-{tag} Engram tables, {label}")),
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
    ]
    hdr = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
    for k, ty, v in kv:
        hdr += gguf_str(k) + struct.pack("<I", ty) + v
    hdr += (
        gguf_str("per_layer_token_embd.weight")
        + struct.pack("<I", 2)
        + struct.pack("<QQ", dim, total)
        + struct.pack("<IQ", gguf_ty, 0)
    )
    data = (len(hdr) + ALIGN - 1) // ALIGN * ALIGN
    with open(a.out, "wb") as f:
        f.write(hdr + b"\0" * (data - len(hdr)))
        f.truncate(data + total * row_bytes)
    print(f"{a.out}: {label} {total} rows x {dim}, {(data + total * row_bytes) / 1e9:.1f} GB", flush=True)
    row = 0
    for l, wp, wo, so, rows in parts:
        print(f"layer {l}: {rows} rows from {os.path.basename(wp)}", flush=True)
        subprocess.run(
            [a.tool, a.qtype, wp, str(wo), str(so), str(rows), a.out, str(data + row * row_bytes)],
            check=True,
        )
        row += rows


if __name__ == "__main__":
    main()
