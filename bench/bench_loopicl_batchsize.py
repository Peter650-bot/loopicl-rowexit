"""Batch-size sweep: how query batch size S changes the speed of each LoopICL variant.

Each variant predicts the same queue of QUEUE query rows (test rows of the split, resampled with
replacement), fed in batches of S rows. 5 OpenML datasets (as bench_loopicl_cdb.py), first
split, <= 2048 train rows, 4 ensemble members, EE checkpoint (backbone = released LoopICL).

Variants:
  v2_fixed8_cache        no gate, train rows cached at 8 loops, every query row 8 loops
  v3_dsgate_nocache      LoopICL's own early exit (q=0.5), no cache: every batch re-runs train+query rows
  v4_dsgate_cache        same gate, train rows cached at the gate's depth, query rows that many loops
  v5A_rowgate_cache      learned per-row gate seq_pred_b0.01, train depth from the dataset gate, tail 0.1
  v5B_rowgate_cache      learned per-row gate, train rows cached at 8 loops, tail 0.1
  v6_klrule_cache        training-free rule KL(p_t||p_t-1) < 0.003, train rows at 8 loops, tail 0.1
  v7_rowgate_buckets     per-row gate + depth buckets (loopicl_cdb.run_bucketed)
  v7_klrule_buckets      KL rule + depth buckets
All cached variants use the same loop code (loopicl_rowexit.loopicl_cdb). Recorded per (dataset, variant, S):
drain time of the queue with the cache already built, rows/s, ms per batch of S rows, the cache
build time (prefill), mean query loops and peak extra GPU memory during the drain.

    python bench/bench_loopicl_batchsize.py
"""

import argparse
import csv
import time

import numpy as np
import torch

from loopicl_rowexit import paths
from loopicl_rowexit.data import load_openml, splits
from loopicl_rowexit.loopicl_cdb import run_bucketed, run_cdb
from loopicl_rowexit.loopicl_ext import ensemble_proba
from loopicl_rowexit.loopicl_rowgate import OUT, T_CAP, ThresholdGate, gated_prefill, load_ee, load_gate
from loopicl.interface.classifier import LoopICLClassifier

RES = paths.ROOT / "results" / "loopicl" / "batchsize.csv"
DATASETS = (40982, 23, 1462, 1494, 31)
SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
QUEUE = 8192


def timed(fn, reps, warm=None):
    fn_out = (warm or fn)()  # warm-up (also the result we keep)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    return 1000 * sorted(ts)[len(ts) // 2], fn_out, peak


def nocache_drain(m, Xtr, ytr, Xq, S):
    """LoopICL's own early-exit forward, one call per batch (train rows recomputed every call)."""
    N = Xtr.shape[1]
    for s in range(0, Xq.shape[1], S):
        Xb = Xq[:, s:s + S]
        y = torch.cat([ytr, torch.zeros_like(Xb[..., 0])], 1)
        m(torch.cat([Xtr, Xb], 1), y, single_eval_pos=N, exit_q=0.5)
    return None


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="*", default=list(DATASETS))
    ap.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    ap.add_argument("--queue", type=int, default=QUEUE)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=str(RES))
    a = ap.parse_args()
    m = load_ee("cuda")
    g = load_gate(OUT / "gates" / "seq_pred_b0.01.pt")
    kl = ThresholdGate("kl_prev", 0.003)
    rows = []
    for did in a.datasets:
        X, y = load_openml(did)
        tr, te = next(splits(y, 1, max_train=2048))
        clf = LoopICLClassifier(model=m, n_estimators=4, random_state=0, device="cuda")
        clf.fit(X.iloc[tr], y[tr])
        cap = {}

        def grab(p, q, r):
            cap.update(Xtr=p, ytr=q, Xte=r)
            return {}

        ensemble_proba(clf, X.iloc[te], grab)
        Xtr, ytr = cap["Xtr"], cap["ytr"]
        pre8_ms, c8, _ = timed(lambda: gated_prefill(m, Xtr, ytr, T_CAP), a.reps)
        pred_ms, cd, _ = timed(lambda: gated_prefill(m, Xtr, ytr, T_CAP, q=0.5), a.reps)
        idx = torch.as_tensor(np.random.default_rng(0).integers(0, cap["Xte"].shape[1], a.queue), device="cuda")
        Xq = cap["Xte"][:, idx]
        print(did, f"n_train {len(tr)}  prefill 8 loops {pre8_ms:.0f} ms, gated ({cd.num_loops} loops) {pred_ms:.0f} ms",
              flush=True)
        for S in a.sizes:
            arms = {
                "v2_fixed8_cache": (pre8_ms, lambda: run_cdb(m, Xq, c8, slots=S, refill="static")),
                "v3_dsgate_nocache": (0.0, lambda: nocache_drain(m, Xtr, ytr, Xq, S)),
                "v4_dsgate_cache": (pred_ms, lambda: run_cdb(m, Xq, cd, slots=S, refill="static")),
                "v5A_rowgate_cache": (pred_ms, lambda: run_cdb(m, Xq, cd, gate=g, slots=S, refill="static", tail=0.1)),
                "v5B_rowgate_cache": (pre8_ms, lambda: run_cdb(m, Xq, c8, gate=g, slots=S, refill="static", tail=0.1)),
                "v6_klrule_cache": (pre8_ms, lambda: run_cdb(m, Xq, c8, gate=kl, slots=S, refill="static", tail=0.1)),
                "v7_rowgate_buckets": (pre8_ms, lambda: run_bucketed(m, Xq, c8, gate=g, slots=S)),
                "v7_klrule_buckets": (pre8_ms, lambda: run_bucketed(m, Xq, c8, gate=kl, slots=S)),
            }
            for arm, (prefill_ms, fn) in arms.items():
                nc = arm == "v3_dsgate_nocache"  # slow: warm up on one batch, time one drain
                warm = (lambda: nocache_drain(m, Xtr, ytr, Xq[:, :S], S)) if nc else None
                try:
                    ms, r, mem = timed(fn, 1 if nc else a.reps, warm)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(did, S, arm, "OOM", flush=True)
                    rows.append(dict(did=did, n_train=len(tr), size=S, arm=arm, oom=1))
                    continue
                if arm == "v3_dsgate_nocache":
                    loops = float(cd.num_loops)  # same gate decision as the cached version (tests/test_loopicl_rowgate.py)
                else:
                    loops = r.exit_at.float().mean().item()
                n_batches = -(-a.queue // S)
                rows.append(dict(did=did, n_train=len(tr), size=S, arm=arm, oom=0, drain_ms=ms,
                                 rows_per_s=a.queue / ms * 1000, ms_per_batch=ms / n_batches, prefill_ms=prefill_ms,
                                 one_shot_ms=prefill_ms + ms / n_batches, loops=loops, peak_extra_mb=mem))
                print(did, S, f"{arm:20s} {ms:9.1f} ms  {rows[-1]['rows_per_s']:9.0f} rows/s  "
                      f"loops {loops:.2f}  mem +{mem:.0f} MB", flush=True)
                torch.cuda.empty_cache()
        with open(a.out, "w", newline="") as f:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        del c8, cd, Xq
        torch.cuda.empty_cache()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
