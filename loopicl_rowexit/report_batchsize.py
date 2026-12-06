"""Summary table + chart for bench/bench_loopicl_batchsize.py.

    python -m loopicl_rowexit.report_batchsize
"""

import numpy as np
import pandas as pd

from . import paths

RES = paths.ROOT / "results" / "loopicl"
NAMES = {  # arm -> (label, colour slot hex, marker)
    "v2_fixed8_cache": ("2 fixed 8 loops + cache", "#2a78d6", "o"),
    "v3_dsgate_nocache": ("3 dataset gate, no cache", "#eb6834", "s"),
    "v4_dsgate_cache": ("4 dataset gate + cache", "#1baf7a", "D"),
    "v5B_rowgate_cache": ("5 per-row gate + cache", "#eda100", "^"),
    "v6_klrule_cache": ("6 per-row rule + cache", "#e87ba4", "v"),
    "v7_rowgate_buckets": ("7 per-row gate + buckets", "#008300", "P"),
    "v7_klrule_buckets": ("7 per-row rule + buckets", "#6250d6", "X"),
}


def gmean(s):
    return float(np.exp(np.log(s).mean()))


def main(path=RES / "batchsize.csv"):
    df = pd.read_csv(path)
    ok = df[df.oom == 0]
    tab = ok.groupby(["arm", "size"]).agg(rows_per_s=("rows_per_s", gmean), ms_per_batch=("ms_per_batch", gmean),
                                          one_shot_ms=("one_shot_ms", gmean), prefill_ms=("prefill_ms", "mean"),
                                          loops=("loops", "mean"), peak_extra_mb=("peak_extra_mb", "max"),
                                          n_datasets=("did", "nunique")).reset_index()
    piv = ok.pivot_table(index=["did", "size"], columns="arm", values="rows_per_s")
    for ref, col in (("v3_dsgate_nocache", "x_vs_nocache"), ("v2_fixed8_cache", "x_vs_fixed8_cache")):
        sp = piv.div(piv[ref], axis=0).stack().rename(col).reset_index()
        tab = tab.merge(sp.groupby(["arm", "size"])[col].agg(gmean).reset_index(), on=["arm", "size"])
    tab = tab.round(2)
    tab.to_csv(RES / "batchsize_summary.csv", index=False)
    oom = df[df.oom == 1].groupby("size").arm.nunique()
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(tab.to_string(index=False))
        print("OOM (variants that did not fit), by batch size:", oom.to_dict())
    # Larger batches ran out of GPU memory on some datasets, so their means cover a different
    # (smaller, easier) set of datasets: plot only sizes where every dataset fit.
    plot(tab[tab.n_datasets == tab.n_datasets.max()])


def plot(tab):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b5b4ad", "axes.labelcolor": "#3b3b39",
                         "xtick.color": "#5f5e5a", "ytick.color": "#5f5e5a", "figure.facecolor": "#fcfcfb",
                         "axes.facecolor": "#fcfcfb"})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    panels = ((axes[0], "rows_per_s", "Rows predicted per second (higher is faster)"),
              (axes[1], "ms_per_batch", "Time to answer one batch, ms (lower is faster)"))
    for ax, col, title in panels:
        for arm, (lab, c, mk) in NAMES.items():
            d = tab[tab.arm == arm].sort_values("size")
            if len(d):
                ax.plot(d["size"], d[col], color=c, marker=mk, ms=8, lw=2, label=lab,
                        markeredgecolor="#fcfcfb", markeredgewidth=1.5)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sorted(tab["size"].unique()))
        ax.set_xticklabels([str(s) for s in sorted(tab["size"].unique())])
        ax.set_xlabel("Batch size (rows per call)")
        ax.set_title(title, loc="left", color="#1f1f1e")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(alpha=0.25, which="major")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("LoopICL speed vs batch size (geometric mean over 5 OpenML datasets, 8,192-row queue, RTX 2080 8 GB; 4,096+ rows did not fit on every dataset)",
                 x=0.01, ha="left", color="#1f1f1e")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(RES / "batchsize.png", dpi=130)
    print("wrote", RES / "batchsize.png")


if __name__ == "__main__":
    main()
