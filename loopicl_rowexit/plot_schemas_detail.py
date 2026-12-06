"""Detailed schemas of the LoopICL variants (companions to plot_variants_schema.py).

    python -m loopicl_rowexit.plot_schemas_detail

Writes to results/loopicl/ (each as .png, .pdf and an editable .drawio):
  variants_mechanics  what one loop computes and caches, then a loop-by-loop timeline per variant
  variants_buckets    plain batches vs depth buckets, step by step, on a 12-row example
  variants_timeline   measured time to answer 4 batches of 256 rows, to scale

The schedules in variants_buckets come from ``sim_plain`` / ``sim_buckets``, line-for-line mirrors of
``loopicl_cdb.run_cdb(refill="static")`` and ``loopicl_cdb.run_bucketed``; ``check_against_code`` runs
both real functions on a small table and asserts that every row stops at the same step.
"""

import textwrap

import numpy as np
import pandas as pd

from . import paths
from .plot_variants_schema import COL, Fig, to_drawio, to_mpl

RES = paths.ROOT / "results" / "loopicl"
W = 1600
SW, LH = 30, 22  # one loop step: width, lane height
LAV, BLUE, ORANGE, CACHE_S, GATE_S = COL["frozen"], COL["cache"], COL["gate"], "#6C8EBF", "#B26A00"
T_CAP = 8


def save(f, H, name):
    out = RES / name
    to_mpl(f, H, out, W)
    to_drawio(f, H, out, W)
    print("wrote", out.with_suffix(".png"), out.with_suffix(".pdf"), out.with_suffix(".drawio"))


def para(f, x, y, w, text, size=12, italic=False, color="#1F1F1F", bold=False):
    """Wrapped left-aligned paragraph; returns its bottom y. '\n' starts a new paragraph."""
    lines = []
    for p in text.split("\n"):
        lines += textwrap.wrap(p, width=int(w / (size * 0.54))) or [""]
    h = len(lines) * size * 1.42 + 4
    f.text(x, y, w, h, "\n".join(lines), size=size, italic=italic, align="left", color=color, bold=bold)
    return y + h


def bullets(f, x, y, w, items, size=12, gap=6):
    for it in items:
        y = para(f, x, y, w, "• " + it, size=size) + gap
    return y


def sq(f, x, y, text="", fill=LAV, stroke="#7F7F9F", w=SW, h=LH, size=10, bold=False, dashed=False, lw=None,
       color="#000000"):
    f.rect(x, y, w, h, text, fill=fill, stroke=stroke, size=size, bold=bold, dashed=dashed, lw=lw, color=color)


def lane_label(f, y, text, h=LH):
    f.text(20, y, 150, h, text, size=11, align="left")


def bracket(f, x, y, n, text):
    """Segment label over n steps starting at x."""
    x2 = x + n * SW
    f.line([(x, y + 22), (x, y + 16), (x2, y + 16), (x2, y + 22)], color="#555555")
    f.text(x - 20, y - 4, n * SW + 40, 18, text, size=11, bold=True)


def time_arrow(f, x1, x2, y):
    f.arrow([(x1, y), (x2, y)], color="#777777")
    f.text(x2 + 4, y - 9, 60, 18, "time", size=11, italic=True, align="left", color="#555555")


def title(f, y, text):
    f.text(20, y, 1500, 26, text, size=16, bold=True, align="left")


def sep(f, y):
    f.line([(20, y), (W - 20, y)], color="#DDDDDD")


# =============================================================== figure 1: mechanics
def inside_loop(f, y0):
    title(f, y0, "What one loop does, and what the cache stores (LoopICL: one block of each kind per loop, "
                 "same weights every loop)")
    ty, qy, cy = y0 + 62, y0 + 236, y0 + 158  # train pipeline, query pipeline, cache row
    bw = dict(col=(205, 190), row=(430, 160), ro=(625, 160), icl=(825, 175), emb=(1045, 165))
    f.rect(30, ty, 130, 58, "Train rows\n(cells + label)", size=12, rounded=True)
    f.rect(30, qy, 130, 58, "Query rows\n(cells only)", size=12, rounded=True)
    tr_txt = dict(col="Column block\ninducing points summarise the\ntrain cells; cells read it",
                  row="Row block\ncells of the same row\nattend to each other",
                  ro="Readout\n4 tokens read the row's\ncells → row embedding",
                  icl="ICL block\ntrain rows attend\nto train rows",
                  emb="Train embeddings\nafter loop t")
    q_txt = dict(col="Column block\ncells attend to the\ncolumn summary",
                 row="Row block\n(same as train)", ro="Readout\n(same as train)",
                 icl="ICL block\nquery row attends to\ntrain keys/values",
                 emb="Query embedding\nafter loop t")
    for k, (x, w) in bw.items():
        for y, txt in ((ty, tr_txt[k]), (qy, q_txt[k])):
            f.rect(x, y, w, 58, txt, fill="#FFFFFF" if k == "emb" else LAV, rounded=True, size=11)
    for y in (ty, qy):
        f.arrow([(160, y + 29), (205, y + 29)])
        f.arrow([(395, y + 29), (430, y + 29)])
        f.arrow([(590, y + 29), (625, y + 29)])
        f.arrow([(785, y + 29), (825, y + 29)])
        f.arrow([(1000, y + 29), (1045, y + 29)])
    for x in (170, 793):  # label re-injected every loop, train rows only
        f.rect(x - 6, ty - 26, 46, 20, "+label", fill=COL["label"], color="#FFFFFF", size=10, bold=True,
               stroke=COL["label"])
        f.line([(x + 17, ty - 6), (x + 17, ty + 29)], color=COL["label"])
    f.text(845, ty - 28, 600, 20, "labels are added again in every loop (cell stream and row stream)", size=11,
           italic=True, color=COL["note"], align="left")
    caches = [(205, 190, "column summary\n(inducing states), loop t", 300),
              (825, 175, "ICL keys/values\nof train rows, loop t", 912),
              (1045, 165, "train embeddings, loop t\n(ours: kept for every t)", 1127)]
    for x, w, txt, xm in caches:
        f.rect(x, cy, w, 44, txt, fill=BLUE, stroke=CACHE_S, size=11)
        f.arrow([(xm, ty + 58), (xm, cy)], color=CACHE_S)
    f.arrow([(300, cy + 44), (300, qy)], dashed=True, color=CACHE_S)
    f.arrow([(912, cy + 44), (912, qy)], dashed=True, color=CACHE_S)
    f.rect(1255, qy - 6, 190, 70, "Decoder (at the exit loop)\nattends to train embeddings;\nvalues = one-hot labels",
           fill=LAV, rounded=True, size=11)
    f.arrow([(1210, qy + 29), (1255, qy + 29)])
    f.arrow([(1210, cy + 22), (1350, cy + 22), (1350, qy - 6)], dashed=True, color=CACHE_S)
    f.table(1480, qy + 1, [["0.12"], ["0.74"]], cw=48, title="P(class)")
    f.arrow([(1445, qy + 29), (1480, qy + 29)])
    f.text(1240, ty, 340, 58, "solid blue arrow: written once by the prefill\n"
                              "dashed: read by query rows at the same loop t", size=11, italic=True,
           align="left", color=COL["note"])
    para(f, 30, qy + 76, 1540,
         "Train rows never read query rows, and a query row never reads another query row. So the train side can be "
         "computed once and cached per loop, and a query row's result does not depend on which rows share its batch. "
         "That is what makes caching (variants 2, 4–7) and per-row stopping (5–7) exact (tests: identical outputs).",
         size=12, italic=True, color=COL["note"])
    return qy + 120


def segs_x(segs, x0=175, gap=SW):
    xs, x = [], x0
    for n, _ in segs:
        xs.append(x)
        x += n * SW + gap
    return xs, x - gap


CALL_X = 1010  # callout column


def panel_v1(f, y0):
    title(f, y0, "Variant 1 · LoopICL default: fixed L loops, no cache")
    segs = [(8, "call 1: batch 1"), (8, "call 2: batch 2")]
    xs, xe = segs_x(segs)
    ly = [y0 + 72, y0 + 98, y0 + 124]
    for y, lab in zip(ly, ("train rows", "query rows", "decoder")):
        lane_label(f, y, lab)
    for x, (n, lab) in zip(xs, segs):
        bracket(f, x, y0 + 36, n, lab)
        for t in range(n):
            sq(f, x + t * SW, ly[0], str(t + 1))
            sq(f, x + t * SW, ly[1], str(t + 1))
        sq(f, x + (n - 1) * SW, ly[2], "P", fill="#FFFFFF", stroke="#000000", bold=True)
    time_arrow(f, 175, xe, y0 + 160)
    bullets(f, CALL_X, y0 + 40, 570, [
        "Train and query rows run together in one forward pass; each loop moves both forward by one step.",
        "Every call repeats all L train-row loops, even when the train rows have not changed.",
        "Released default L = 6 (best on OpenML: L = 8). One fit+predict at L = 8: 352 ms."])
    return y0 + 182


def panel_v3(f, y0):
    title(f, y0, "Variant 3 · LoopICL dataset gate (early exit), no cache")
    segs = [(5, "call 1: batch 1"), (5, "call 2: batch 2")]
    xs, xe = segs_x(segs)
    ly = [y0 + 72, y0 + 98, y0 + 124, y0 + 150]
    for y, lab in zip(ly, ("train rows", "query rows", "gate: P(stop by now)", "decoder")):
        lane_label(f, y, lab)
    cdf = ("0.10", "0.22", "0.35", "0.46", "0.58")
    for x, (n, lab) in zip(xs, segs):
        bracket(f, x, y0 + 36, n, lab)
        for t in range(n):
            sq(f, x + t * SW, ly[0], str(t + 1))
            sq(f, x + t * SW, ly[1], str(t + 1))
            last = t == n - 1
            sq(f, x + t * SW, ly[2], cdf[t], fill=ORANGE if last else "#FFF6E8", stroke=GATE_S, size=8,
               lw=2 if last else None, bold=last)
        sq(f, x + (n - 1) * SW, ly[3], "P", fill="#FFFFFF", stroke="#000000", bold=True)
    f.text(xs[1] + 5 * SW + 8, ly[2], 180, LH, "illustrative values", size=10, italic=True, align="left",
           color=COL["note"])
    time_arrow(f, 175, xe, y0 + 186)
    bullets(f, CALL_X, y0 + 40, 570, [
        "After every loop a 19.5K-parameter gate reads the train rows only (an 8-number summary averaged over "
        "rows and its change) plus the loop number, its last 3 outputs and the train size, and outputs a stop "
        "probability λ.",
        "P(stop by now) = 1 − Π(1 − λ); all rows stop at the first loop where its mean over the 4 ensemble "
        "members exceeds q = 0.5 (up to 16 loops). Query rows get the same depth.",
        "Same train rows → same depth every call, but every call re-runs them: 338 ms per 256-row batch. "
        "OpenML: 5.4 loops on average (4–8)."])
    return y0 + 206


def panel_cached(f, y0, gated):
    T = 5 if gated else T_CAP
    if gated:
        title(f, y0, "Variant 4 · dataset gate + cache (our gate-aware prefill)")
    else:
        title(f, y0, "Variant 2 · fixed 8 loops + cache")
    segs = [(T, "prefill: once per fit"), (T, "call 1: batch 1"), (T, "call 2: batch 2")]
    xs, xe = segs_x(segs)
    labs = ["train rows", "gate: P(stop by now)", "cache (per loop)", "query rows", "decoder"]
    if not gated:
        labs.remove("gate: P(stop by now)")
    ly = {lab: y0 + 72 + 26 * i for i, lab in enumerate(labs)}
    for lab, y in ly.items():
        lane_label(f, y, lab)
    cdf = ("0.10", "0.22", "0.35", "0.46", "0.58")
    for si, (x, (n, lab)) in enumerate(zip(xs, segs)):
        bracket(f, x, y0 + 36, n, lab)
        for t in range(n):
            cx = x + t * SW
            if si == 0:
                sq(f, cx, ly["train rows"], str(t + 1))
                sq(f, cx, ly["cache (per loop)"], str(t + 1), fill=BLUE, stroke=CACHE_S, bold=True)
                if gated:
                    last = t == n - 1
                    sq(f, cx, ly["gate: P(stop by now)"], cdf[t], fill=ORANGE if last else "#FFF6E8",
                       stroke=GATE_S, size=8, lw=2 if last else None, bold=last)
            else:
                sq(f, cx, ly["cache (per loop)"], str(t + 1), fill="#F1F6FD", stroke=CACHE_S, dashed=True)
                sq(f, cx, ly["query rows"], str(t + 1))
        if si:
            sq(f, x + (n - 1) * SW, ly["decoder"], "P", fill="#FFFFFF", stroke="#000000", bold=True)
            f.arrow([(x + SW / 2, ly["cache (per loop)"] + LH), (x + SW / 2, ly["query rows"])], dashed=True,
                    color=CACHE_S)
    f.text(xs[0], ly["query rows"], T * SW, LH, "(idle)", size=10, italic=True, color=COL["note"])
    yb = ly["decoder"] + 36
    time_arrow(f, 175, xe, yb)
    if gated:
        items = ["The gate runs inside the prefill, on the train rows only, exactly as in variant 3. The train "
                 "loops stop where it fires (here loop 5; at most 8) and only those loops are cached.",
                 "Each call loops the query rows that many times, reading cache slot t at loop t (solid blue = "
                 "written, dashed = read). Same exit loop and identical predictions as variant 3 on all 66 OpenML "
                 "splits.",
                 "Prefill 352 ms once; then 61 ms per 256-row batch instead of 338 ms."]
    else:
        items = ["Prefill: the train rows run all 8 loops once; after each loop their column summary, ICL "
                 "keys/values and embeddings are stored (solid blue).",
                 "Each call only loops the query rows, reading slot t at loop t (dashed). The attention "
                 "projections of the cached states, the decoder keys and the one-hot labels are also "
                 "precomputed once per cache.",
                 "Prefill 443 ms once; then 85 ms per 256-row batch. Every query row still runs 8 loops."]
    bullets(f, CALL_X, y0 + 40, 570, items)
    return yb + 22


def panel_rowstop(f, y0):
    title(f, y0, "Variants 5 and 6 · per-row stop rule + cache, plain batches (compaction and tail cut)")
    ex = [2, 2, 3, 3, 3, 4, 4, 5, 6, 8]
    steps = sim_plain(ex, 10, tail=0.1)
    n = len(steps)
    segs = [(T_CAP, "prefill: once per fit"), (n, "call 1: batch of 10 rows")]
    xs, xe = segs_x(segs)
    ly_tr, ly_c = y0 + 72, y0 + 98
    lane_label(f, ly_tr, "train rows")
    lane_label(f, ly_c, "cache (per loop)")
    for x, (k, lab) in zip(xs, segs):
        bracket(f, x, y0 + 36, k, lab)
    for t in range(T_CAP):
        sq(f, xs[0] + t * SW, ly_tr, str(t + 1))
        sq(f, xs[0] + t * SW, ly_c, str(t + 1), fill=BLUE, stroke=CACHE_S, bold=True)
    for t in range(n):
        sq(f, xs[1] + t * SW, ly_c, str(t + 1), fill="#F1F6FD", stroke=CACHE_S, dashed=True)
    qy = y0 + 132
    rh = 20
    for r in range(10):
        lane_label(f, qy + r * rh, f"query row {r + 1}" + ("  (exit 8)" if ex[r] == 8 else ""), h=rh)
    for t, st in enumerate(steps):
        for r, loop, stop, cut in st:
            fill = ORANGE if stop else LAV
            txt = "cut" if cut else ("P" if stop else str(loop))
            sq(f, xs[1] + t * SW, qy + r * rh, txt, fill=fill, stroke=GATE_S if stop else "#7F7F9F", h=rh,
               size=8 if cut else 9, bold=stop)
    ly_n = qy + 10 * rh + 8
    lane_label(f, ly_n, "rows still looping")
    for t, st in enumerate(steps):
        left = sum(not s for _, _, s, _ in st)
        sq(f, xs[1] + t * SW, ly_n, str(left), fill="#FFFFFF", stroke="#AAAAAA", size=10)
    f.text(xs[1] + n * SW + 8, qy + 9 * rh - 2, 300, rh + 4, "← tail cut: 1 row left (≤ 10 % of 10), so it stops "
                                                             "at loop 6 instead of 8", size=10, italic=True,
           align="left", color=COL["note"])
    f.text(xs[1] + n * SW + 8, qy + 2 * rh, 260, 40, "orange P = the rule stopped the row;\nit is decoded and "
                                                     "leaves the batch", size=10, italic=True, align="left",
           color=COL["note"])
    yb = ly_n + 34
    time_arrow(f, 175, xe, yb)
    bullets(f, CALL_X, y0 + 40, 570, [
        "After every loop each query row is decoded and its own rule decides: stop now, or loop again. Rows in "
        "the same batch can stop at different loops.",
        "Variant 5, learned gate (≈10K-parameter MLP): reads the row's state, its prediction (entropy, max-prob, "
        "margin, KL to the previous loop) and the train-side summary; the row stops once its learned P(stop by "
        "now) exceeds 0.5.",
        "Variant 6, training-free rule: stop once the row's prediction barely moves, KL(pₜ ‖ pₜ₋₁) < 0.003 "
        "(checked from loop 2).",
        "Stopped rows leave the batch (compaction), so later loops run on fewer rows. The batch ends when its "
        "last row stops; with the tail cut (0.1) all rows stop once ≤ 10 % are left.",
        "5A: train rows cached to the dataset gate's depth; 5B and 6: 8 loops. Per 256-row batch: 48 ms (5B), "
        "42 ms (6), vs 61 ms for variant 4 (same accuracy within 0.002 log-loss)."], size=11, gap=4)
    return yb + 22


def legend1(f, y0):
    items = [("3", LAV, "#7F7F9F", False, "one loop of these rows (number = loop)"),
             ("3", BLUE, CACHE_S, False, "cache slot written"),
             ("3", "#F1F6FD", CACHE_S, True, "cache slot read"),
             ("P", ORANGE, GATE_S, False, "stop decision"),
             ("P", "#FFFFFF", "#000000", False, "decoded → P(class)")]
    x = 20
    for txt, fill, st, dashed, lab in items:
        sq(f, x, y0, txt, fill=fill, stroke=st, dashed=dashed, bold=txt == "P")
        f.text(x + SW + 6, y0, 300, LH, lab, size=11, align="left")
        x += SW + 16 + int(len(lab) * 6.4) + 30


def fig_mechanics():
    f = Fig()
    y = inside_loop(f, 10)
    for fn in (panel_v1, panel_v3, lambda f, y: panel_cached(f, y, False), lambda f, y: panel_cached(f, y, True),
               panel_rowstop):
        sep(f, y)
        y = fn(f, y + 12)
    sep(f, y)
    para(f, 20, y + 8, 1500, "Variant 7 (depth buckets) uses the same per-row rule and cache as variants 5/6 and "
                             "changes only which rows run together in each step: see variants_buckets.png.",
         size=12, bold=True)
    legend1(f, y + 44)
    save(f, y + 80, "variants_mechanics")


# =============================================================== figure 2: buckets
def sim_plain(exits, S, T=T_CAP, tail=0.0):
    """Mirror of run_cdb(refill="static", tail=tail): a batch of S rows enters when the pool is empty;
    every step advances every row by one loop; stopped rows leave; the next batch waits for the last row.
    Returns steps: [(row, loop, stopped, stopped_by_tail_cut)]."""
    steps, nxt, pool, M = [], 0, [], len(exits)
    batch_n = S
    while nxt < M or pool:
        if not pool:
            k = min(S, M - nxt)
            pool = [[r, 0] for r in range(nxt, nxt + k)]
            nxt += k
            batch_n = k
        stop = [(d + 1 == exits[r]) or d == T - 1 for r, d in pool]
        n_left = stop.count(False)
        cut = tail > 0 and 0 < n_left <= tail * batch_n
        if cut:
            stop = [True] * len(pool)
        steps.append([(r, d + 1, s, cut and exits[r] != d + 1) for (r, d), s in zip(pool, stop)])
        pool = [[r, d + 1] for (r, d), s in zip(pool, stop) if not s]
    return steps


def sim_buckets(exits, S, T=T_CAP):
    """Mirror of run_bucketed (min_fill = S): run the deepest bucket holding >= S rows; else admit S new
    rows and run their first loop; else drain partial buckets deepest first. Rows that continue after
    loop t join the bucket for loop t+1 (appended; buckets are first-in first-out)."""
    steps, nxt, M = [], 0, len(exits)
    b = [[] for _ in range(T)]  # b[t]: rows about to run loop t+1
    while True:
        full = [t for t in range(T) if len(b[t]) >= S]
        new = False
        if full:
            t = full[-1]
        elif nxt < M:
            k = min(S, M - nxt)
            b[0] += list(range(nxt, nxt + k))
            nxt += k
            t, new = 0, True
        else:
            ne = [t for t in range(T) if b[t]]
            if not ne:
                break
            t = ne[-1]
        cur, b[t] = b[t][:S], b[t][S:]
        st = []
        for r in cur:
            s = exits[r] == t + 1 or t == T - 1
            st.append((r, t + 1, s, False))
            if not s:
                b[t + 1].append(r)
        steps.append(dict(t=t, new=new, rows=st, wait={tt + 1: list(x) for tt, x in enumerate(b) if x}))
    return steps


def done_steps(steps, M):
    done = np.zeros(M, dtype=int)
    for i, s in enumerate(steps):
        for r, _, st, _ in (s["rows"] if isinstance(s, dict) else s):
            if st:
                done[r] = i
    return done


def check_against_code(exits, S):
    """Run the real schedulers (CPU, small random table, depths forced) and compare with the mirrors."""
    import torch

    from .loopicl_cdb import run_bucketed, run_cdb
    from .loopicl_rowgate import gated_prefill, load_ee

    torch.manual_seed(0)
    m = load_ee("cpu")
    Xtr = torch.randn(1, 60, 5)
    with torch.no_grad():
        c = gated_prefill(m, Xtr, (Xtr[..., 0] > 0).float(), T_CAP)
    Xq, d = torch.randn(1, len(exits), 5), torch.tensor(exits)
    for real, sim in ((run_cdb(m, Xq, c, slots=S, depths=d, refill="static"), sim_plain(exits, S)),
                      (run_bucketed(m, Xq, c, slots=S, depths=d), sim_buckets(exits, S))):
        assert real.steps == len(sim) and (real.done_step == done_steps(sim, len(exits))).all()
        assert real.exit_at.tolist() == list(exits)
    print("schedules match loopicl_cdb.run_cdb(static) and run_bucketed")


EX = [2, 4, 2, 6, 3, 2, 5, 3, 2, 4, 3, 2]  # exit loop of rows A..L, set by the stop rule
S_EX = 4
BATCH_FILL = ("#D5E8D4", "#E1D5E7", "#FFF2CC")
CW, CH = 46, 26


def name(r):
    return "ABCDEFGHIJKL"[r]


def grid(f, x0, y0, steps, S, header):
    """steps: list of lists of (row, loop, stop, cut); draws S slot lanes x len(steps) columns."""
    for i in range(S):
        f.text(x0 - 70, y0 + i * CH, 64, CH, f"slot {i + 1}", size=11, align="left")
    for c, st in enumerate(steps):
        x = x0 + c * CW
        f.text(x, y0 - 50, CW, 18, str(c + 1), size=11, bold=True)
        lp, src = header[c]
        f.text(x, y0 - 32, CW, 16, lp, size=9, color=COL["note"])
        if src:
            f.text(x, y0 - 17, CW, 15, src, size=9, italic=True, color=COL["note"])
        for i in range(S):
            y = y0 + i * CH
            if i < len(st):
                r, loop, stop, _ = st[i]
                f.rect(x, y, CW, CH, f"{name(r)}{loop}" + (" ✓" if stop else ""), fill=BATCH_FILL[r // S_EX],
                       stroke="#000000" if stop else "#8C8C8C", lw=2.2 if stop else None, size=10, bold=stop)
            else:
                f.rect(x, y, CW, CH, "idle", fill="#F2F2F2", stroke="#C8C8C8", size=9, color="#9A9A9A")
    f.text(x0 - 70, y0 - 50, 64, 18, "step", size=11, italic=True, align="left")
    f.text(x0 - 70, y0 - 32, 64, 16, "runs", size=10, italic=True, align="left", color=COL["note"])
    if any(src for _, src in header):
        f.text(x0 - 70, y0 - 17, 64, 15, "rows from", size=9, italic=True, align="left", color=COL["note"])
    return y0 + S * CH


def fig_buckets():
    f = Fig()
    M = len(EX)
    plain, buck = sim_plain(EX, S_EX), sim_buckets(EX, S_EX)
    dp, db = done_steps(plain, M) + 1, done_steps(buck, M) + 1
    title(f, 10, "Plain batches vs depth buckets: the same per-row stop rule, scheduled two ways")
    y = para(f, 20, 44, 1560,
             "Example: 12 query rows A–L wait in a queue; batch size S = 4 (4 slots per step). The stop rule has fixed "
             "each row's exit loop: " + ", ".join(f"{name(r)} {e}" for r, e in enumerate(EX)) + ". A row stops at "
             "the same loop under both schedules (a query row never reads other query rows), so the predictions are "
             "identical; only the order of work changes. Cell “B3” = row B runs its loop 3; ✓ = the rule stops the "
             "row after this loop; colour = the batch the row arrived in. Schedules are produced by mirrors of the "
             "real code and checked against it.", size=12)
    x0 = 120
    # ---- plain
    y = y + 14
    f.text(20, y, 900, 24, "A · Plain batches (variants 5/6, no tail cut)", size=14, bold=True, align="left")
    hdr = [(f"loop {st[0][1]}", "") for st in plain]
    yb = grid(f, x0, y + 80, plain, S_EX, hdr)
    xs, n0 = x0, 0
    for bi in range(3):
        n = sum(1 for st in plain if st[0][0] // S_EX == bi)
        f.line([(xs + 2, yb + 10), (xs + 2, yb + 16), (xs + n * CW - 2, yb + 16), (xs + n * CW - 2, yb + 10)],
               color="#555555")
        slow = max(range(bi * S_EX, bi * S_EX + S_EX), key=lambda r: EX[r])
        f.text(xs, yb + 18, n * CW, 18, f"batch {bi + 1}: {n} steps (waits for {name(slow)})", size=10)
        xs += n * CW
    used_p = sum(len(st) for st in plain)
    xr = x0 + len(plain) * CW + 30
    para(f, xr, y + 66, W - xr - 20, f"{len(plain)} steps\n{used_p} of {len(plain) * S_EX} slot-loops used "
                                     f"({used_p / len(plain) / S_EX:.0%})", size=13, bold=True)
    para(f, xr, y + 116, W - xr - 20,
         "A batch ends only when its slowest row stops, and the next batch cannot start before. Finished rows "
         "leave (their slot goes idle).", size=11, italic=True, color=COL["note"])
    # ---- buckets
    y = yb + 56
    sep(f, y - 10)
    f.text(20, y, 900, 24, "B · Depth buckets (variant 7)", size=14, bold=True, align="left")
    hdr = [(f"loop {s['t'] + 1}", "queue" if s["new"] else "bucket") for s in buck]
    yb = grid(f, x0, y + 80, [s["rows"] for s in buck], S_EX, hdr)
    # bucket contents after each step
    depths = sorted({k for s in buck for k in s["wait"]})
    f.text(20, yb + 12, 600, 18, "Waiting in buckets after the step (rows that will run that loop next):", size=11,
           bold=True, align="left")
    by = yb + 34
    for i, k in enumerate(depths):
        f.text(x0 - 110, by + i * 20, 104, 20, f"bucket loop {k}", size=10, align="left")
        for c, s in enumerate(buck):
            rows = s["wait"].get(k, [])
            f.rect(x0 + c * CW, by + i * 20, CW, 20, " ".join(name(r) for r in rows), size=9,
                   fill="#FFFFFF" if not rows else ("#FFF6E8" if len(rows) >= S_EX else "#FAFAFA"), stroke="#BBBBBB")
    yb2 = by + len(depths) * 20
    used_b = sum(len(s["rows"]) for s in buck)
    xr = x0 + len(plain) * CW + 30
    para(f, xr, y + 66, W - xr - 20, f"{len(buck)} steps\n{used_b} of {len(buck) * S_EX} slot-loops used "
                                     f"({used_b / len(buck) / S_EX:.0%})", size=13, bold=True)
    para(f, xr, y + 116, W - xr - 20,
         "“queue” = S new rows start loop 1; “bucket” = a waiting bucket is run. In the table below, a bucket "
         "holding ≥ S rows is shaded.", size=11, italic=True, color=COL["note"])
    # ---- how it works / difference
    y = yb2 + 26
    sep(f, y - 8)
    f.text(20, y, 900, 24, "How the scheduler picks each step (run_bucketed)", size=14, bold=True, align="left")
    yl = bullets(f, 20, y + 30, 760, [
        "Rows that continue after loop t wait in the bucket for loop t + 1 (first in, first out).",
        "Each step: run the deepest bucket that holds at least S rows; if none, take S new rows from the queue "
        "and run their loop 1; once the queue is empty, drain the partial buckets, deepest first.",
        "Every step runs ONE loop depth, so all its rows read the same cache slot, as in a plain batch. "
        "(Continuous depth batching mixes depths in one step and was 0.82–0.99× as fast.)",
        "A row stops after loop 8 at the latest; no tail cut is needed."], size=12)
    f.text(820, y, 760, 24, "What changes, and what it costs", size=14, bold=True, align="left")
    late = [r for r in range(M) if db[r] > dp[r]]
    r_late = max(late, key=lambda r: db[r] - dp[r])
    yr = bullets(f, 820, y + 30, 760, [
        f"Stragglers from different batches share steps (step {next(i for i, s in enumerate(buck) if s['t'] == 3) + 1}: "
        f"{', '.join(name(r) for r, *_ in next(s for s in buck if s['t'] == 3)['rows'])} at loop 4), instead of each "
        f"holding its own batch open: {len(plain)} → {len(buck)} steps here.",
        "With small batches the GPU is latency-bound: a step costs about the same with 1 or 4 rows, so time ≈ "
        "number of steps. Measured (2,048-row queue): 1.28–1.41× faster than plain batches at S ≤ 64; "
        "no gain at S ≥ 256.",
        "This toy queue is short, so the final drain (last steps, part-empty) is a large share; with a long "
        "queue it is negligible.",
        f"Cost: a row can finish later than in its own batch (row {name(r_late)}: step {db[r_late]} instead of "
        f"{dp[r_late]}). Throughput rises, single-row latency can rise."], size=12)
    H = max(yl, yr) + 16
    legend_y = H
    for i, lab in enumerate(("arrived in batch 1 (A–D)", "batch 2 (E–H)", "batch 3 (I–L)")):
        f.rect(20 + i * 260, legend_y, 30, 20, "", fill=BATCH_FILL[i], stroke="#8C8C8C")
        f.text(56 + i * 260, legend_y, 200, 20, lab, size=11, align="left")
    f.rect(800, legend_y, 46, 20, "B4 ✓", fill="#FFFFFF", stroke="#000000", lw=2.2, size=10, bold=True)
    f.text(852, legend_y, 260, 20, "the rule stops the row after this loop", size=11, align="left")
    f.rect(1150, legend_y, 46, 20, "idle", fill="#F2F2F2", stroke="#C8C8C8", size=9, color="#9A9A9A")
    f.text(1202, legend_y, 200, 20, "empty slot", size=11, align="left")
    save(f, legend_y + 34, "variants_buckets")
    return plain, buck


# =============================================================== figure 3: timeline to scale
def fig_timeline(n_batches=4, S=256):
    tab = pd.read_csv(RES / "batchsize_summary.csv")
    tab = tab[tab["size"] == S].set_index("arm")
    order = [("v3_dsgate_nocache", "3 · dataset gate, no cache"), ("v2_fixed8_cache", "2 · fixed 8 loops + cache"),
             ("v4_dsgate_cache", "4 · dataset gate + cache"), ("v5A_rowgate_cache", "5A · per-row gate + cache"),
             ("v5B_rowgate_cache", "5B · per-row gate + cache"), ("v6_klrule_cache", "6 · per-row KL rule + cache"),
             ("v7_rowgate_buckets", "7 · per-row gate + buckets"), ("v7_klrule_buckets", "7 · KL rule + buckets")]
    f = Fig()
    title(f, 10, f"Real time: answering {n_batches} batches of {S} query rows, one after another (to scale)")
    para(f, 20, 42, 1560,
         "Measured on an RTX 2080 (bench_loopicl_batchsize.py, 5 OpenML datasets, 4 ensemble members): per-batch "
         "time is the geometric mean over datasets, prefill (building the cache) the mean. Variant 3 has no "
         "prefill: every call re-runs the train rows. Accuracy is within about 0.002 log-loss across variants.",
         size=12, italic=True, color=COL["note"])
    x0, xmax = 290, 1500
    tot = {a: (tab.loc[a, "prefill_ms"] if a != "v3_dsgate_nocache" else 0) + n_batches * tab.loc[a, "ms_per_batch"]
           for a, _ in order}
    scale = (xmax - x0) / max(tot.values())
    y = 120
    for a, lab in order:
        pre, b = (0.0 if a == "v3_dsgate_nocache" else tab.loc[a, "prefill_ms"]), tab.loc[a, "ms_per_batch"]
        f.text(20, y, 265, 30, lab, size=12, align="left")
        x = x0
        if pre:
            f.rect(x, y, pre * scale, 30, f"prefill {pre:.0f} ms", fill=BLUE, stroke=CACHE_S, size=10)
            x += pre * scale
        for i in range(n_batches):
            w = b * scale
            f.rect(x, y, w, 30, f"{b:.0f}" if w < 160 else f"batch {i + 1}: {b:.0f} ms", size=10,
                   fill=LAV if i % 2 == 0 else "#C9C5E3", stroke="#7F7F9F")
            if i == 0:
                f.line([(x + w, y - 4), (x + w, y + 34)], color="#C00000")
            x += w
        f.text(x + 6, y, 120, 30, f"{x / scale - x0 / scale:,.0f} ms", size=11, bold=True, align="left")
        y += 44
    for ms in range(0, int(max(tot.values())) + 1, 200):
        xx = x0 + ms * scale
        f.line([(xx, y), (xx, y + 6)], color="#555555")
        f.text(xx - 30, y + 8, 60, 16, f"{ms}", size=10, color="#555555")
    f.line([(x0, y), (xmax, y)], color="#555555")
    f.text(x0, y + 26, xmax - x0, 18, "milliseconds since the first batch arrived", size=11, italic=True)
    first = {a: (0 if a == "v3_dsgate_nocache" else tab.loc[a, "prefill_ms"]) + tab.loc[a, "ms_per_batch"]
             for a, _ in order}
    y = bullets(f, 20, y + 60, 1560, [
        f"Red tick = first batch answered. With one batch, no cache is quickest ({first['v3_dsgate_nocache']:.0f} ms vs "
        f"{first['v4_dsgate_cache']:.0f} ms for variant 4), because the cache is built before the first answer.",
        "From the second batch on the cache wins: each new batch skips the train rows, and per-row stopping cuts the "
        "query loops further (variant 6 runs ≈3.5 loops per row vs 8 for variant 2).",
        f"At {S} rows per batch, buckets add nothing over plain batches; they help at ≤ 128 rows (see variants_buckets)."],
        size=12)
    save(f, y + 10, "variants_timeline")


def main():
    check_against_code(EX, S_EX)
    fig_mechanics()
    fig_buckets()
    fig_timeline()


if __name__ == "__main__":
    main()
