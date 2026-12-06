"""Print every table and number of docs/APPROACH_AND_EXPERIMENTS.md section 3 from the CSVs in results/loopicl/.

    python -m loopicl_rowexit.tables            # uses results/loopicl/
    python -m loopicl_rowexit.tables --res DIR  # e.g. a fresh reproduction
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import boot_ci
from .paths import ROOT


def ci(d) -> str:
    m, lo, hi = boot_ci(np.asarray(d, dtype=np.float64))
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def gmean(s) -> float:
    return float(np.exp(np.log(np.asarray(s, dtype=np.float64)).mean()))


def depth_curve(res: Path):
    d = pd.read_csv(res / "openml_depth.csv")
    d = d[d.tag == "loopicl_full"]
    m = d.groupby("R").logloss.mean()
    print("## 3.1 Looping helps LoopICL (OpenML log-loss, full loops, mean of 66 splits)\n")
    print("| L | " + " | ".join(str(L) for L in m.index) + " |")
    print("| log-loss | " + " | ".join(f"{v:.4f}" for v in m.values) + " |")
    a, b = d[d.R == 8], d[d.R == 6]  # paired per split, in file order
    assert (a[["did", "split"]].values == b[["did", "split"]].values).all()
    print(f"\nL=8 vs L=6: {ci(a.logloss.values - b.logloss.values)}   (n splits = {len(a)})\n")


def cache_exact(res: Path):
    d = pd.read_csv(res / "early_exit_cache.csv")
    print("## 3.2 Gate-aware cache is exact (LoopICL gate, q = 0.5 unless noted)\n")
    for q in sorted(d.q.unique()):
        a = d[(d.q == q) & (d["mode"] == "cache")].set_index(["did", "split"])
        b = d[(d.q == q) & (d["mode"] == "nocache")].set_index(["did", "split"]).loc[a.index]
        print(f"q={q}: splits {len(a)}, same exit loop on all: {bool((a.loops == b.loops).all())}, "
              f"max |dp| {a.max_dproba.max():.1e}, mean loops {a.loops.mean():.2f}, "
              f"one call ms: cached {a.ms.mean():.0f} vs no cache {b.ms.mean():.0f}, "
              f"query half {a.predict_ms.mean():.1f} ms ({b.ms.mean() / a.predict_ms.mean():.1f}x cheaper than one uncached call)")
    print()


def rowgate(res: Path):
    from .report_rowgate import matched_fixed

    d = pd.read_csv(res / "rowgate.csv")

    def pair(a, b):
        x = d[d.arm == a].set_index(["did", "split"]).logloss
        y = d[d.arm == b].set_index(["did", "split"]).logloss.loc[x.index]
        return ci(x - y)

    def rel(a):  # per split: log-loss minus fixed depth interpolated at this arm's mean query loops
        x = d[d.arm == a].set_index(["did", "split"]).logloss
        return x - matched_fixed(d, a).loc[x.index]

    def vs_fixed(a):
        return ci(rel(a))

    arms = [("Fixed L = 8, cached", "fixed_L8"),
            ("LoopICL dataset gate q=0.5, cached", "ee_cache_q0.5"),
            ("Per-row gate (beta=0.01), mode B, t0.1", "B_seq_pred_b0.01_t0.1"),
            ("Per-row gate (beta=0.01), mode B, no tail", "B_seq_pred_b0.01_t0"),
            ("Per-row gate (beta=0.03), mode B, t0.1", "B_seq_pred_b0.03_t0.1"),
            ("Per-row gate (beta=0.01), mode A, t0.1", "A_seq_pred_b0.01_t0.1"),
            ("Training-free KL < 0.003, t0.1", "B_kl_prev_0.003_t0.1")]
    print("## 3.3 Per-row gate (OpenML, 66 splits)\n")
    print("| Method | Query loops | Query cost (ms) | Log-loss | vs LoopICL gate (cached) | vs fixed depth at same loops |")
    print("|---|---|---|---|---|---|")
    for lab, a in arms:
        x = d[d.arm == a]
        c1 = "-" if a == "ee_cache_q0.5" else pair(a, "ee_cache_q0.5")
        c2 = "-" if a.startswith("fixed") else vs_fixed(a)
        print(f"| {lab} | {x.query_loops.mean():.2f} | {x.predict_ms.mean():.1f} | {x.logloss.mean():.4f} | {c1} | {c2} |")
    print("\nlearned gate - KL rule at matched loops (difference of the two 'vs fixed depth at same loops' "
          f"deltas, mode B, t0.1): {ci(rel('B_seq_pred_b0.01_t0.1') - rel('B_kl_prev_0.003_t0.1'))}")
    print(f"nopred - pred gate (mode B, t0.1): {pair('B_seq_nopred_b0.01_t0.1', 'B_seq_pred_b0.01_t0.1')}")
    h = pd.read_csv(res / "rowgate_headroom.csv")
    c = h[(h.data == "openml") & (h.policy == "ceiling_kl_to_final") & np.isclose(h.knob, 0.001)].iloc[0]
    g = h[(h.data == "openml") & (h.policy == "dataset_gate") & np.isclose(h.knob, 0.5)].iloc[0]
    print(f"label-free ceiling (KL to loop-8 < 0.001): log-loss {c.logloss:.4f} at {c.loops:.2f} loops "
          f"(dataset gate q=0.5: {g.loops:.2f} loops; ratio {c.loops / g.loops:.2f})\n")


def scheduling(res: Path):
    d = pd.read_csv(res / "cdb.csv")
    ms = d.set_index(["did", "size", "arm"]).ms

    def sp(arm, base, S):
        x = d[(d["size"] == S) & (d.arm == arm)]
        return gmean([ms[(r.did, S, base)] / r.ms for r in x.itertuples()])

    print("## 3.4 Scheduling per-row exits (5 datasets, 2,048-row queue; speed-up = geometric mean over datasets)\n")
    print("| Batch S | Gate | CDB vs plain | Depth buckets vs plain | Buckets vs all rows at 8 loops | bucket fill |")
    print("|---|---|---|---|---|---|")
    for g, lab, sizes in (("seq_pred_b0.01", "learned", (16, 32, 64)), ("kl0.003", "KL rule", (32, 256, 1024))):
        for S in sizes:
            b = d[(d["size"] == S) & (d.arm == f"bucket_{g}")]
            print(f"| {S} | {lab} | {sp(f'cdb_{g}', f'static_{g}_t0', S):.2f}x | {sp(f'bucket_{g}', f'static_{g}_t0', S):.2f}x | "
                  f"{sp(f'bucket_{g}', 'static_L8', S):.2f}x | {(b.occupancy / S).mean():.3f} |")
    agree = d.agree_with_t0.dropna()
    print(f"\nexit-loop agreement of cdb/bucket arms with plain batches: min {agree.min():.3f}\n")


def batchsize(res: Path):
    d = pd.read_csv(res / "batchsize.csv")
    d = d[d.oom == 0]
    t = d.groupby(["arm", "size"]).rows_per_s.agg(gmean).unstack("arm")
    cols = [("Fixed 8 + cache", "v2_fixed8_cache"), ("Dataset gate, no cache", "v3_dsgate_nocache"),
            ("Dataset gate + cache", "v4_dsgate_cache"), ("Per-row gate + cache", "v5B_rowgate_cache"),
            ("KL rule + cache", "v6_klrule_cache"), ("KL rule + buckets", "v7_klrule_buckets")]
    print("## 3.5 Batch-size sweep (5 datasets, 8,192 query rows, rows/s, geometric mean)\n")
    print("| S | " + " | ".join(c[0] for c in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for S in (32, 128, 512, 2048):
        print(f"| {S} | " + " | ".join(f"{t.loc[S, a]:,.0f}" for _, a in cols) + " |")
    print(f"\nKL rule + cache vs fixed 8 + cache at 2,048: {t.loc[2048, 'v6_klrule_cache'] / t.loc[2048, 'v2_fixed8_cache']:.2f}x")
    piv = d.pivot_table(index=["did", "size"], columns="arm", values="rows_per_s")
    x = piv.div(piv["v3_dsgate_nocache"], axis=0).drop(columns="v3_dsgate_nocache")
    for S in (32, 2048):  # per-dataset speed-up over no cache, geometric mean, every cached variant
        r = x.xs(S, level="size").apply(gmean)
        print(f"cached variants vs no cache at S={S}: {r.min():.2f}x - {r.max():.2f}x")
    pf = d.groupby("arm").prefill_ms.mean()
    print(f"cache build (prefill) ms, mean: 8 loops {pf['v2_fixed8_cache']:.0f}, dataset-gate depth {pf['v4_dsgate_cache']:.0f}")
    # linear cost model on the per-size geometric means (sizes where all 5 datasets fit)
    full = d.groupby("size").did.nunique()
    sizes = [S for S in sorted(full.index) if full[S] == full.max()]
    msb = d.groupby(["arm", "size"]).ms_per_batch.agg(gmean).unstack("arm").loc[sizes]
    mem = d.groupby(["arm", "size"]).peak_extra_mb.max().unstack("arm").loc[sizes]
    print("\nlinear cost model ms_per_batch = fixed + per_row * S, fit on S >= 256:")
    print("| variant | fixed ms | per-row us | R^2 | rows/s at 2,048 / ceiling | rows/s at 256 / peak | at 1,024 / peak | extra MB at 1,024 |")
    print("|---|---|---|---|---|---|---|---|")
    for a in msb.columns:
        f = msb[a][[S for S in sizes if S >= 256]]
        b1, b0 = np.polyfit(f.index.values, f.values, 1)
        r2 = 1 - ((f.values - (b0 + b1 * f.index.values)) ** 2).sum() / ((f.values - f.values.mean()) ** 2).sum()
        r = t[a].loc[sizes]
        print(f"| {a} | {b0:.1f} | {b1 * 1000:.0f} | {r2:.4f} | {r[2048] / (1000 / b1):.3f} | {r[256] / r.max():.2f} | "
              f"{r[1024] / r.max():.2f} | {mem[a][1024]:.0f} |")
    print()


def ctxloop(res: Path):
    p = res / "ctxloop.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    w = d.pivot_table(index=["did", "split", "L"], columns="arm", values="logloss").reset_index()
    print("## Which loop's context a query row reads (log-loss; delta vs matched, 95 % CI)\n")
    print("| L | matched | dec8 - matched | all8 - matched |")
    print("|---|---|---|---|")
    for L, x in w.groupby("L"):
        print(f"| {L} | {x.matched.mean():.4f} | {ci(x.dec8 - x.matched)} | {ci(x.all8 - x.matched)} |")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(ROOT / "results" / "loopicl"))
    res = Path(ap.parse_args().res)
    for f in (depth_curve, cache_exact, rowgate, scheduling, batchsize, ctxloop):
        f(res)


if __name__ == "__main__":
    main()
