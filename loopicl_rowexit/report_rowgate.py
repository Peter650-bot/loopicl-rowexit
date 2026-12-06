"""Summary, paired CIs and Pareto plots for bench/eval_loopicl_rowgate.py.

    python -m loopicl_rowexit.report_rowgate
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import paths
from .data import boot_ci

RES = paths.ROOT / "results" / "loopicl"


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("arm", sort=False)
    s = g[["train_loops", "query_loops", "ms", "prefill_ms", "predict_ms", "logloss", "acc"]].mean()
    return s


def matched_fixed(df: pd.DataFrame, arm: str) -> pd.Series:
    """Per split: fixed-depth log-loss linearly interpolated at this arm's mean query loops."""
    fx = df[df.arm.str.startswith("fixed_L")].copy()
    fx["L"] = fx.arm.str[7:].astype(int)
    a = df[df.arm == arm].set_index(["did", "split"])
    out = {}
    for (did, sp), r in a.iterrows():
        f = fx[(fx.did == did) & (fx.split == sp)].sort_values("L")
        out[(did, sp)] = np.interp(r.query_loops, f.L.values, f.logloss.values)
    return pd.Series(out)


def paired(df: pd.DataFrame, arm: str, ref: str, col: str = "logloss"):
    a = df[df.arm == arm].set_index(["did", "split"])[col]
    b = df[df.arm == ref].set_index(["did", "split"])[col]
    return boot_ci((a - b.loc[a.index]).values)


def main(path=RES / "rowgate.csv"):
    df = pd.read_csv(path)
    s = summary(df)
    rows = []
    for arm in s.index:
        r = dict(arm=arm, **s.loc[arm].round(4).to_dict())
        if arm != "ee_cache_q0.5":
            m, lo, hi = paired(df, arm, "ee_cache_q0.5")
            r["d_ll_vs_ee0.5"] = f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]"
        if not arm.startswith(("fixed", "ee_nocache")):
            a = df[df.arm == arm].set_index(["did", "split"]).logloss
            m, lo, hi = boot_ci((a - matched_fixed(df, arm).loc[a.index]).values)
            r["d_ll_vs_fixed_same_loops"] = f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]"
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "rowgate_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(out.to_string(index=False))
    plot(df, s)


def plot(df, s):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fam = {"fixed_L": ("fixed depth (cached)", "0.5", "o"), "ee_nocache": ("LoopICL early exit, no cache", "C3", "s"),
           "ee_cache_": ("LoopICL early exit, cached", "C1", "s"), "A_": ("per-row gate, mode A", "C0", "^"),
           "B_": ("per-row gate, mode B", "C2", "v")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, title in ((axes[0], "ms", "one fit + predict (ms)"), (axes[1], "predict_ms", "query rows only (ms)")):
        for pre, (lab, c, mk) in fam.items():
            sub = s[[a.startswith(pre) for a in s.index]]
            if col == "predict_ms" and pre == "ee_nocache":
                continue
            sub = sub.sort_values(col)
            if len(sub):
                ax.plot(sub[col], sub.logloss, mk + ("-" if pre == "fixed_L" else ""), color=c, label=lab, ms=6)
        ax.set_xlabel(title)
        ax.set_ylabel("OpenML log-loss (lower is better)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "rowgate_pareto.png", dpi=130)
    print(f"wrote {RES / 'rowgate_pareto.png'}")


if __name__ == "__main__":
    main()
