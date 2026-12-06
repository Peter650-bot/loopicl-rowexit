"""Schema of the LoopICL variants, in the style of a draw.io pipeline figure.

    python -m loopicl_rowexit.plot_variants_schema

Writes results/loopicl/variants_schema.{png,pdf} and variants_schema.drawio (opens in draw.io for editing).
Coordinates are pixels, y pointing down (draw.io convention); both outputs come from the same element list.
"""

import html
from xml.sax.saxutils import quoteattr

from . import paths

OUT = paths.ROOT / "results" / "loopicl" / "variants_schema"
W = 1600
COL = dict(cell="#FFFFFF", label="#6A8A64", frozen="#DAD7EE", gate="#FFE0B2", cache="#DAE8FC", looped="#E4E4E4",
           note="#4D4D4D", sep="#B0B0B0")


class Fig:
    def __init__(self):
        self.el = []

    def rect(self, x, y, w, h, text="", fill="#FFFFFF", stroke="#000000", size=11, rounded=False, bold=False,
             color="#000000", dashed=False, lw=None):
        self.el.append(dict(k="rect", x=x, y=y, w=w, h=h, text=text, fill=fill, stroke=stroke, size=size,
                            rounded=rounded, bold=bold, color=color, dashed=dashed, lw=lw))

    def text(self, x, y, w, h, text, size=12, bold=False, italic=False, align="center", color="#000000"):
        self.el.append(dict(k="text", x=x, y=y, w=w, h=h, text=text, size=size, bold=bold, italic=italic,
                            align=align, color=color))

    def arrow(self, pts, dashed=False, color="#000000", head=True):
        self.el.append(dict(k="arrow", pts=pts, dashed=dashed, color=color, head=head))

    def line(self, pts, color="#000000"):
        self.arrow(pts, color=color, head=False)

    def table(self, x, y, rows, cw=36, ch=22, label_col=None, title=None, size=10):
        if title:
            self.text(x - 40, y - 22, len(rows[0]) * cw + 80, 20, title, size=13)
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                lab = c == label_col and v != "?"
                self.rect(x + c * cw, y + r * ch, cw, ch, v, fill=COL["label"] if lab else COL["cell"], size=size,
                          bold=lab, color="#FFFFFF" if lab else "#000000")
        return x + len(rows[0]) * cw, y + len(rows) * ch


# ---------------------------------------------------------------- shared pieces
CTX = [["0.9", "0.3", "…", "1"], ["0.6", "0.5", "…", "0"], ["0.7", "0.1", "…", "1"]]
QRY = [["0.2", "0.8", "…", "?"], ["0.5", "0.4", "…", "?"], ["0.1", "0.9", "…", "?"]]
OUTV = [["0.12"], ["0.74"], ["0.43"]]


def block(f, x, y, w, h, text):
    f.rect(x, y, w, h, text, fill=COL["frozen"], rounded=True, size=13)


def self_loop(f, x, y, w, label):
    """Loop arrow on the top edge of a block at (x, y) of width w."""
    a, b = x + 0.62 * w, x + 0.38 * w
    f.arrow([(a, y), (a, y - 22), (b, y - 22), (b, y)])
    f.text(a + 6, y - 34, 160, 20, label, size=12, align="left")


def gate(f, x, y, w, h, text):
    f.rect(x, y, w, h, text, fill=COL["gate"], stroke="#B26A00", rounded=True, size=12)


def cache_stack(f, x, y, w, labels, title):
    f.text(x - 20, y - 40, w + 40, 36, title, size=12)
    for i, s in enumerate(labels):
        f.rect(x, y + 22 * i, w, 22, s, fill=COL["cache"], stroke="#6C8EBF", size=11)
    return y + 22 * len(labels)


def out_col(f, x, y, title="P(class)"):
    return f.table(x, y, OUTV, cw=48, title=title)


def note(f, x, y, w, text, h=70):
    f.text(x, y, w, h, text, size=12, italic=True, align="left", color=COL["note"])


def panel_title(f, y0, text):
    f.text(20, y0 + 4, 1200, 24, text, size=15, bold=True, align="left")


# ---------------------------------------------------------------- panels
def panel_a(f, y0):
    panel_title(f, y0, "(a) LoopICL, fixed depth, no cache (baseline)")
    f.table(60, y0 + 70, CTX, label_col=3, title="Context: train rows + labels")
    f.table(60, y0 + 175, QRY, label_col=3, title="Query: rows to predict")
    block(f, 330, y0 + 95, 230, 110, "LoopICL block\n(one shared block,\nfrozen weights)")
    self_loop(f, 330, y0 + 95, 230, "repeat L = 8 times")
    f.arrow([(204, y0 + 103), (270, y0 + 103), (270, y0 + 130), (330, y0 + 130)])
    f.arrow([(204, y0 + 208), (270, y0 + 208), (270, y0 + 170), (330, y0 + 170)])
    f.arrow([(560, y0 + 150), (660, y0 + 150)])
    out_col(f, 660, y0 + 117)
    note(f, 800, y0 + 115, 760, "Train and query rows go through the block together.\n"
                                "Every call re-runs all L loops on the train rows as well.")


def panel_b(f, y0):
    panel_title(f, y0, "(b) LoopICL dataset gate, no cache (variant 3)")
    f.table(60, y0 + 70, CTX, label_col=3, title="Context: train rows + labels")
    f.table(60, y0 + 175, QRY, label_col=3, title="Query: rows to predict")
    block(f, 330, y0 + 95, 210, 110, "LoopICL block\n(frozen)")
    f.arrow([(204, y0 + 103), (270, y0 + 103), (270, y0 + 135), (330, y0 + 135)])
    f.arrow([(204, y0 + 208), (270, y0 + 208), (270, y0 + 175), (330, y0 + 175)])
    gate(f, 610, y0 + 120, 180, 60, "Dataset gate\n(reads train rows only)")
    f.arrow([(540, y0 + 150), (610, y0 + 150)])
    f.arrow([(700, y0 + 120), (700, y0 + 72), (435, y0 + 72), (435, y0 + 95)])
    f.text(445, y0 + 48, 260, 20, "continue: one more loop", size=12)
    f.arrow([(790, y0 + 150), (960, y0 + 150)])
    f.text(795, y0 + 108, 165, 40, "stop: same loop\nfor every row", size=12)
    out_col(f, 960, y0 + 117)
    note(f, 1080, y0 + 115, 500, "LoopICL's own early-exit checkpoint. One depth\n"
                                 "per dataset; the train rows are still re-run\non every call.")


def panel_c(f, y0):
    panel_title(f, y0, "(c) Cached: fixed 8 loops (variant 2) or dataset gate (variant 4)")
    f.text(20, y0 + 34, 260, 20, "Step 1, once per fit:", size=12, bold=True, align="left")
    f.table(60, y0 + 82, CTX, label_col=3, title="Context: train rows + labels")
    block(f, 300, y0 + 80, 190, 70, "LoopICL block\n(train rows)")
    self_loop(f, 300, y0 + 80, 190, "× T loops")
    f.arrow([(204, y0 + 115), (300, y0 + 115)])
    bot = cache_stack(f, 570, y0 + 72, 150, ["loop 1", "loop 2", "…", "loop T"],
                      "Train-row cache\n(keys/values per loop)")
    f.arrow([(490, y0 + 115), (570, y0 + 115)])
    f.text(20, y0 + 172, 260, 20, "Step 2, every new batch:", size=12, bold=True, align="left")
    f.table(60, y0 + 220, QRY, label_col=3, title="Query: rows to predict")
    block(f, 790, y0 + 220, 210, 66, "LoopICL block\n(query rows only)")
    self_loop(f, 790, y0 + 220, 210, "× T loops")
    f.arrow([(204, y0 + 253), (790, y0 + 253)])
    f.arrow([(720, y0 + 115), (820, y0 + 115), (820, y0 + 220)], dashed=True)
    f.text(828, y0 + 128, 220, 20, "reads the loop-t cache", size=12, align="left")
    f.arrow([(1000, y0 + 253), (1080, y0 + 253)])
    out_col(f, 1080, y0 + 220)
    note(f, 1180, y0 + 90, 400, "T = 8 (variant 2) or the dataset gate's\n"
                                "depth (variant 4). Train rows are looped\n"
                                "once; each new batch loops only the\nquery rows (5.6× cheaper per batch).", h=90)


def panel_d(f, y0):
    panel_title(f, y0, "(d) Per-row gate + cache (ours; variants 5 and 6)")
    f.table(60, y0 + 125, QRY, label_col=3, title="Query: rows to predict")
    f.rect(300, y0 + 48, 190, 34, "Train-row cache (8 loops)", fill=COL["cache"], stroke="#6C8EBF", size=12)
    f.arrow([(395, y0 + 82), (395, y0 + 120)], dashed=True)
    block(f, 300, y0 + 120, 190, 76, "LoopICL block\n(query rows only)")
    f.arrow([(204, y0 + 158), (300, y0 + 158)])
    gate(f, 560, y0 + 124, 200, 68, "Per-row stop rule\nlearned gate (5) or\nKL(pₜ ‖ pₜ₋₁) < τ (6)")
    f.arrow([(490, y0 + 158), (560, y0 + 158)])
    f.arrow([(660, y0 + 192), (660, y0 + 232), (395, y0 + 232), (395, y0 + 196)])
    f.text(400, y0 + 234, 255, 20, "rows that continue: one more loop", size=12)
    f.arrow([(760, y0 + 158), (850, y0 + 158)])
    f.text(762, y0 + 132, 90, 20, "rows that stop", size=11)
    out_col(f, 850, y0 + 125)
    # example: each row exits at its own loop
    gx, gy, cw, ch = 1100, y0 + 82, 34, 24
    f.text(1010, y0 + 32, 400, 20, "Example: each query row stops at its own loop", size=12, bold=True)
    for t in range(8):
        f.text(gx + t * cw, gy - 22, cw, 20, str(t + 1), size=11)
    f.text(gx - 70, gy - 22, 65, 20, "loop", size=11, italic=True, align="left")
    for r, stop in enumerate((2, 4, 3, 6)):
        f.text(gx - 70, gy + r * ch, 65, ch, f"row {r + 1}", size=11, align="left")
        for t in range(8):
            fill = COL["gate"] if t + 1 == stop else COL["looped"] if t + 1 < stop else COL["cell"]
            f.rect(gx + t * cw, gy + r * ch, cw, ch, "stop" if t + 1 == stop else "", fill=fill, size=9,
                   stroke="#909090")
    note(f, 1010, gy + 4 * ch + 8, 560, "Matches the dataset gate's log-loss with 3.5 instead of\n"
                                        "5.4 query loops on average (OpenML).", h=44)


def panel_e(f, y0):
    panel_title(f, y0, "(e) Per-row stop rule + depth buckets (ours; variant 7)")
    f.table(60, y0 + 182, QRY, label_col=3, title="Queue of query rows")
    f.text(260, y0 + 38, 280, 20, "Depth buckets (rows waiting)", size=13)
    for i, (lab, n) in enumerate((("depth 2", 5), ("depth 3", 3), ("…", 0), ("depth 8", 2))):
        y = y0 + 60 + 32 * i
        f.rect(300, y, 200, 26, "", fill=COL["cell"], size=11)
        f.text(306, y, 60, 26, lab, size=11, align="left")
        for j in range(n):
            f.rect(380 + 22 * j, y + 7, 14, 12, "", fill=COL["looped"], stroke="#909090")
    f.rect(570, y0 + 100, 200, 84, "Scheduler: run one depth\non S rows (deepest full\nbucket, else S new rows)",
           fill=COL["cell"], rounded=True, size=12)
    f.arrow([(500, y0 + 137), (570, y0 + 137)])
    f.arrow([(204, y0 + 215), (540, y0 + 215), (540, y0 + 165), (570, y0 + 165)])
    f.text(330, y0 + 194, 200, 20, "new rows", size=11)
    f.rect(810, y0 + 50, 180, 30, "Train-row cache", fill=COL["cache"], stroke="#6C8EBF", size=12)
    f.arrow([(900, y0 + 80), (900, y0 + 112)], dashed=True)
    block(f, 810, y0 + 112, 180, 60, "LoopICL block\n(one loop, one depth)")
    f.arrow([(770, y0 + 142), (810, y0 + 142)])
    gate(f, 1050, y0 + 112, 170, 60, "Per-row stop rule\n(as in d)")
    f.arrow([(990, y0 + 142), (1050, y0 + 142)])
    f.arrow([(1135, y0 + 112), (1135, y0 + 30), (520, y0 + 30), (520, y0 + 76), (500, y0 + 76)])
    f.text(700, y0 + 8, 300, 20, "continue: move to bucket t + 1", size=12)
    f.arrow([(1220, y0 + 142), (1320, y0 + 142)])
    f.text(1222, y0 + 118, 98, 20, "stop", size=11)
    out_col(f, 1320, y0 + 109)
    note(f, 1060, y0 + 195, 520, "Every step runs a single depth, so it reads one cache.\n"
                                 "1.28–1.41× faster than plain batches at ≤ 64 rows.", h=44)


def legend(f, y0):
    f.line([(40, y0), (W - 40, y0)], color=COL["sep"])
    items = [("0.9", COL["cell"], "#000000", "#000000", "Feature value"),
             ("1", COL["label"], "#FFFFFF", "#000000", "Label given as context"),
             ("?", COL["cell"], "#000000", "#000000", "Label to predict"),
             ("", COL["frozen"], "#000000", "#000000", "LoopICL block: frozen weights"),
             ("", COL["cache"], "#000000", "#6C8EBF", "Cached train-row keys/values"),
             ("", COL["gate"], "#000000", "#B26A00", "Stop decision (gate or rule)")]
    x = 40
    for v, fill, fc, st, lab in items:
        f.rect(x, y0 + 24, 36, 26, v, fill=fill, color=fc, stroke=st, bold=v == "1", size=11)
        f.text(x + 44, y0 + 24, 210, 26, lab, size=12, align="left")
        x += 260 if len(lab) > 18 else 200


def build():
    f = Fig()
    y = 10
    for fn, h in ((panel_a, 250), (panel_b, 250), (panel_c, 310), (panel_d, 260), (panel_e, 260)):
        fn(f, y)
        y += h
        f.line([(40, y - 8), (W - 40, y - 8)], color="#E2E2E2")
    legend(f, y + 4)
    return f, y + 70


# ---------------------------------------------------------------- outputs
def to_mpl(f, H, out=OUT, w=W):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    fig = plt.figure(figsize=(w / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")
    pt = 0.72  # 1 px at 100 dpi = 0.72 pt
    for e in f.el:
        if e["k"] == "rect":
            ls = "--" if e["dashed"] else "-"
            if e["rounded"]:
                p = FancyBboxPatch((e["x"], e["y"]), e["w"], e["h"], boxstyle=f"round,pad=0,rounding_size={min(e['w'], e['h']) * 0.15}",
                                   fc=e["fill"], ec=e["stroke"], lw=e["lw"] or 1.0, ls=ls)
            else:
                p = Rectangle((e["x"], e["y"]), e["w"], e["h"], fc=e["fill"], ec=e["stroke"], lw=e["lw"] or 0.8, ls=ls)
            ax.add_patch(p)
            if e["text"]:
                ax.text(e["x"] + e["w"] / 2, e["y"] + e["h"] / 2, e["text"], ha="center", va="center",
                        fontsize=e["size"] * pt, color=e["color"], weight="bold" if e["bold"] else "normal",
                        linespacing=1.25)
        elif e["k"] == "text":
            ha = e["align"]
            x = e["x"] + {"center": e["w"] / 2, "left": 0, "right": e["w"]}[ha]
            ax.text(x, e["y"] + e["h"] / 2, e["text"], ha=ha, va="center", fontsize=e["size"] * pt, color=e["color"],
                    weight="bold" if e["bold"] else "normal", style="italic" if e["italic"] else "normal",
                    linespacing=1.3)
        else:
            pts, ls = e["pts"], "--" if e["dashed"] else "-"
            body = pts[:-1] if e["head"] else pts
            if len(body) > 1:
                ax.plot([p[0] for p in body], [p[1] for p in body], color=e["color"], lw=1.0, ls=ls,
                        solid_joinstyle="miter")
            if e["head"]:
                ax.annotate("", xy=pts[-1], xytext=pts[-2],
                            arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.3", color=e["color"], lw=1.0,
                                            ls=ls, shrinkA=0, shrinkB=0))
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200 if ext == "png" else None)
    plt.close(fig)


def to_drawio(f, H, out=OUT, w=W):
    cells, n = [], 2
    for e in f.el:
        n += 1
        if e["k"] == "arrow":
            pts = e["pts"]
            style = (f"html=1;rounded=0;strokeColor={e['color']};dashed={int(e['dashed'])};"
                     f"endArrow={'classic' if e['head'] else 'none'};endFill=1;")
            mid = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
            cells.append(f'<mxCell id="c{n}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                         f'<mxPoint x="{pts[0][0]}" y="{pts[0][1]}" as="sourcePoint"/>'
                         f'<mxPoint x="{pts[-1][0]}" y="{pts[-1][1]}" as="targetPoint"/>'
                         f'<Array as="points">{mid}</Array></mxGeometry></mxCell>')
            continue
        val = html.escape(e["text"]).replace("\n", "<br>")
        if e["k"] == "rect":
            style = (f"rounded={int(e['rounded'])};arcSize=15;whiteSpace=wrap;html=1;fillColor={e['fill']};"
                     f"strokeColor={e['stroke']};fontSize={e['size']};fontStyle={int(e['bold'])};"
                     f"fontColor={e['color']};dashed={int(e['dashed'])};strokeWidth={e['lw'] or 1};")
        else:
            fs = int(e["bold"]) + 2 * int(e["italic"])
            style = (f"text;html=1;whiteSpace=wrap;align={e['align']};verticalAlign=middle;fontSize={e['size']};"
                     f"fontStyle={fs};fontColor={e['color']};")
        cells.append(f'<mxCell id="c{n}" value={quoteattr(val)} style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" as="geometry"/></mxCell>')
    xml = (f'<mxfile><diagram name="LoopICL variants"><mxGraphModel grid="0" page="0" pageWidth="{w}" '
           f'pageHeight="{H}"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(cells)}'
           f"</root></mxGraphModel></diagram></mxfile>")
    out.with_suffix(".drawio").write_text(xml)


def main():
    f, H = build()
    to_mpl(f, H)
    to_drawio(f, H)
    print("wrote", *(OUT.with_suffix(e) for e in (".png", ".pdf", ".drawio")))


if __name__ == "__main__":
    main()
