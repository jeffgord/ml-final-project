"""Dual encoder vs. cross-attention retrieval. Run from the repo root: python figures/make_architecture_figure.py"""
import math, random, re

OUT = "figures/dual_vs_cross_attention.svg"
W, H = 1080, 560
TXT, AUD, MIX = "#3B6FB6", "#D9822B", "#7B5EA7"
TXT_L, AUD_L, MIX_L = "#DCE6F4", "#F8E3CC", "#E7E0F1"
INK, GREY, LINE = "#222", "#666", "#444"
out = []
a = out.append

a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">')
a('<defs>')
for name, col in [("ar", LINE), ("art", TXT), ("ara", AUD), ("arm", MIX)]:
    a(f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
a('</defs>')
a(f'<rect width="{W}" height="{H}" fill="white"/>')


def text(x, y, s, size=13, anchor="start", weight="normal", fill=INK, style="normal"):
    """s may contain subscripts written as X_{i}."""
    parts = re.split(r"_\{(\w+)\}", s)
    body = parts[0]
    for k in range(1, len(parts), 2):
        body += f'<tspan dy="4" font-size="{size * 0.75:.1f}">{parts[k]}</tspan><tspan dy="-4">{parts[k + 1]}</tspan>'
    a(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}" font-style="{style}">{body}</text>')


def path(d, color=LINE, marker="ar", dash=False, width=1.6):
    da = ' stroke-dasharray="5,4"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    a(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da}{m}/>')


def line(pts, **kw):
    path("M" + " L".join(f"{x},{y}" for x, y in pts), **kw)


def box(x, y, w, h, fill, stroke, label, size=13, r=8):
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
    text(x + w / 2, y + h / 2 + size * 0.35, label, size, "middle", "bold")


def sq(x, y, s, fill, stroke):
    a(f'<rect x="{x}" y="{y}" width="{s}" height="{s}" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')


def slots(x, n_before=3, size=20, gap=6):
    """x positions of token slots: n_before tokens, an ellipsis slot, one last token. Returns (token xs, ellipsis x)."""
    step = size + gap
    xs = [x + i * step for i in range(n_before)]
    return xs + [x + (n_before + 1) * step], x + n_before * step + size / 2


def token_row(x, cy, fill, stroke, size=20, gap=6, color=GREY):
    xs, ex = slots(x, size=size, gap=gap)
    for xi in xs:
        sq(xi, cy - size / 2, size, fill, stroke)
    text(ex, cy + 5, "…", 16, "middle", "bold", color)
    return xs[-1] + size


def patch_grid(x, cy, rows=4, size=16, gap=4):
    """audio tokens as a (frequency x time) patch grid with an ellipsis over time"""
    xs, ex = slots(x, size=size, gap=gap)
    top = cy - (rows * size + (rows - 1) * gap) / 2
    for r in range(rows):
        for xi in xs:
            sq(xi, top + r * (size + gap), size, AUD_L, AUD)
    text(ex, cy + 5, "…", 16, "middle", "bold", AUD)
    return xs[-1] + size, top, top + rows * size + (rows - 1) * gap


def panel(y0, h, title):
    a(f'<rect x="10" y="{y0}" width="{W - 20}" height="{h}" rx="10" fill="#FAFAFA" stroke="#DDD"/>')
    text(26, y0 + 28, title, 16, weight="bold")


def front(ty, ay):
    """caption + waveform -> encoders -> tokens. Returns right edges of the text row and audio grid."""
    text(111, ty + 5, "“a dog barks as cars pass”", 13, "middle", style="italic")
    random.seed(3)
    pts = []
    for i in range(171):
        env = 0.35 + 0.65 * abs(math.sin(i / 171 * math.pi * 2.3)) ** 1.5
        pts.append(f"{26 + i},{ay + 22 * env * math.sin(i * 1.7) * random.uniform(0.3, 1.0):.1f}")
    a(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{AUD}" stroke-width="1.2"/>')
    line([(202, ty), (222, ty)]); line([(202, ay), (222, ay)])
    box(226, ty - 20, 110, 40, TXT_L, TXT, "Text encoder")
    box(226, ay - 20, 110, 40, AUD_L, AUD, "Audio encoder")
    line([(336, ty), (362, ty)]); line([(336, ay), (362, ay)])
    te = token_row(366, ty, TXT_L, TXT, color=TXT)
    text((366 + te) / 2, ty + 30, "text tokens", 11, "middle", fill=TXT)
    ae, _, bottom = patch_grid(366, ay)
    text((366 + ae) / 2, bottom + 18, "audio patch tokens", 11, "middle", fill=AUD)
    return te, ae


SX = 1006  # x of both "score" labels
PX = 620   # x where both heads start

# ---------------- (a) dual encoder ----------------
panel(10, 225, "(a) Dual encoder")
ty, ay = 78, 162
te, ae = front(ty, ay)
line([(te + 6, ty), (PX - 4, ty)], color=TXT, marker="art")
line([(ae + 6, ay), (PX - 4, ay)], color=AUD, marker="ara")
box(PX, ty - 15, 80, 30, "#F0F0F0", "#888", "pool", 12)
box(PX, ay - 15, 80, 30, "#F0F0F0", "#888", "pool", 12)
line([(700, ty), (736, ty)]); line([(700, ay), (736, ay)])
a(f'<rect x="740" y="{ty - 12}" width="24" height="24" rx="4" fill="{TXT}"/>')
a(f'<rect x="740" y="{ay - 12}" width="24" height="24" rx="4" fill="{AUD}"/>')
text(772, ty + 5, "t", 13, fill=TXT, weight="bold"); text(772, ay + 5, "a", 13, fill=AUD, weight="bold")
cx, cy = 950, (ty + ay) / 2
line([(786, ty), (cx - 22, cy - 6)]); line([(786, ay), (cx - 22, cy + 6)])
a(f'<circle cx="{cx}" cy="{cy}" r="20" fill="white" stroke="{INK}" stroke-width="1.6"/>')
text(cx, cy + 5, "cos", 13, "middle", "bold")
line([(cx + 20, cy), (SX - 6, cy)])
text(SX, cy + 5, "score", 14, weight="bold")

# ---------------- (b) cross-attention ----------------
y0 = 250
panel(y0, 298, "(b) Cross-attention")
ty, ay = y0 + 110, y0 + 218
te, ae = front(ty, ay)
bx, by, bw, bh = PX, y0 + 105, 120, 100
a(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="{MIX_L}" stroke="{MIX}" stroke-width="1.5"/>')
text(bx + bw / 2, by + bh / 2 + 5, "attention", 13, "middle", "bold")
text(bx + 8, by + 28, "Q", 11, weight="bold", fill=TXT)
text(bx + 8, by + bh - 12, "K, V", 11, weight="bold", fill=AUD)
qy, ky = by + 24, by + bh - 16
line([(te + 6, ty), (596, ty), (596, qy), (bx - 4, qy)], color=TXT, marker="art")
line([(ae + 6, ay), (596, ay), (596, ky), (bx - 4, ky)], color=AUD, marker="ara")

X0, S, G = 800, 20, 14
Tr, Hr = by + 10, by + 42
path(f"M560,{ty} L560,{y0 + 60} L776,{y0 + 60} L776,{Tr} L{X0 - 8},{Tr}", color=TXT, marker="art", dash=True)
line([(bx + bw, Hr), (X0 - 8, Hr)], color=MIX, marker="arm")
xs, ex = slots(X0, size=S, gap=G)
cy_ = Hr + 46
pool_y = cy_ + 30
mx = (xs[0] + xs[-1] + S) / 2
for x in xs:
    a(f'<rect x="{x - 4}" y="{Tr - S / 2 - 4}" width="{S + 8}" height="{Hr - Tr + S + 8}" rx="5" fill="white" stroke="#BBB" stroke-width="1"/>')
    c = x + S / 2
    line([(c, Hr + S / 2 + 4), (c, cy_ - 12)], color="#888", width=1.3)
    a(f'<circle cx="{c}" cy="{cy_}" r="11" fill="white" stroke="{INK}" stroke-width="1.3"/>')
    text(c, cy_ + 3, "cos", 8.5, "middle", "bold")
    a(f'<line x1="{c}" y1="{cy_ + 11}" x2="{mx + (c - mx) * 0.35}" y2="{pool_y}" stroke="#888" stroke-width="1.1"/>')
    sq(x, Tr - S / 2, S, TXT_L, TXT)
    sq(x, Hr - S / 2, S, MIX_L, MIX)
for yy, col in [(Tr, TXT), (Hr, MIX), (cy_, GREY)]:
    text(ex, yy + 5, "…", 16, "middle", "bold", col)
re_ = xs[-1] + S
text(re_ + 10, Tr + 5, "T_{i}", 13, fill=TXT, weight="bold")
text(re_ + 10, Hr + 5, "H_{i}", 13, fill=MIX, weight="bold")
box(mx - 40, pool_y, 80, 30, "#F0F0F0", "#888", "pool", 12)
line([(mx + 40, pool_y + 15), (SX - 6, pool_y + 15)])
text(SX, pool_y + 20, "score", 14, weight="bold")

a('</svg>')
open(OUT, "w").write("\n".join(out))
