#!/usr/bin/env python3
"""Put the dsx turbine (logo.svg) into every SVG of @ggml-org/llama-brand's logo/svg tree.

Each brand SVG keeps its size and its background (a rect or circle, if it has one); the llama mark is replaced by
logo.svg in the mark's own colour, centred, 60% of the icon's width on a background and 92% without one.
usage: brand.py LOGO_SVG DIR..."""
import pathlib, re, sys

logo = pathlib.Path(sys.argv[1]).read_text()
view = re.search(r'viewBox="([^"]+)"', logo).group(1)
inner = logo[logo.index(">", logo.index("<svg")) + 1:logo.rindex("</svg>")]
n = 0
for f in sorted(p for d in sys.argv[2:] for p in pathlib.Path(d).glob("*.svg")):
    s = f.read_text()
    w, h = (float(v) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', s).groups())
    bg = re.search(r"<(rect|circle)\b[^>]*/>", s)
    ink = re.findall(r'fill="(#[0-9A-Fa-f]{3,8})"', s[bg.end():] if bg else s)[0]
    size = (0.60 if bg else 0.92) * w
    mark = (f'<svg x="{(w - size) / 2:.3f}" y="{(h - size) / 2:.3f}" width="{size:.3f}" height="{size:.3f}" '
            f'viewBox="{view}" fill="none">{inner.replace("currentColor", ink)}</svg>')
    head = s[:s.index(">", s.index("<svg")) + 1]
    f.write_text(head + "\n" + (bg.group(0) + "\n" if bg else "") + mark + "\n</svg>\n")
    n += 1
print(f"dsx logo in {n} brand SVGs")
