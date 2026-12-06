"""Fit once, predict many: query-row cost per batch size, cached LoopICL (4 ensemble members).

Train rows are cached once (8 loops for fixed / per-row arms, LoopICL's gate for the
dataset-gate arm). Query batches of 256 / 1024 / 4096 rows (test rows of the split, resampled
with replacement to reach the size) are then timed (median of 5). Reports ms per batch, ms per
1000 rows and the mean query loops.

    python bench/bench_loopicl_rowgate_batch.py
"""

import csv
import time

import numpy as np
import torch

from loopicl_rowexit import paths
from loopicl_rowexit.data import load_openml, splits
from loopicl_rowexit.loopicl_ext import ensemble_proba
from loopicl_rowexit.loopicl_rowgate import OUT, T_CAP, ThresholdGate, gated_prefill, load_ee, load_gate, run_rows
from loopicl.interface.classifier import LoopICLClassifier

RES = paths.ROOT / "results" / "loopicl" / "rowgate_batch.csv"
DATASETS = (40982, 23, 1462, 1494, 31)
SIZES = (256, 1024, 4096)


def med(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1000 * sorted(ts)[reps // 2], r


@torch.no_grad()
def main():
    m = load_ee("cuda")
    gates = {n: load_gate(OUT / "gates" / f"{n}.pt") for n in ("seq_pred_b0.01", "seq_nopred_b0.01", "seq_pred_b0.03")}
    gates["kl_prev_0.003"] = ThresholdGate("kl_prev", 0.003)
    rows = []
    for did in DATASETS:
        X, y = load_openml(did)
        tr, te = next(splits(y, 1, max_train=2048))
        clf = LoopICLClassifier(model=m, n_estimators=4, random_state=0, device="cuda")
        clf.fit(X.iloc[tr], y[tr])
        cap = {}

        def grab(a, b, c):
            cap.update(Xtr=a, ytr=b, Xte=c)
            return {}

        ensemble_proba(clf, X.iloc[te], grab)
        c8 = gated_prefill(m, cap["Xtr"], cap["ytr"], T_CAP)
        cd = gated_prefill(m, cap["Xtr"], cap["ytr"], T_CAP, q=0.5)
        rng = np.random.default_rng(0)
        for size in SIZES:
            idx = torch.as_tensor(rng.integers(0, cap["Xte"].shape[1], size), device="cuda")
            Xq = cap["Xte"][:, idx]
            arms = {"fixed_L8": (c8, None, 0.0), f"their_gate_q0.5 (L{cd.num_loops})": (cd, None, 0.0)}
            for n, g in gates.items():
                arms[f"B_{n}_t0.1"] = (c8, g, 0.1)
            for arm, (cache, g, tail) in arms.items():
                ms, r = med(lambda: run_rows(m, Xq, cache, gate=g, tail=tail))
                rows.append(dict(did=did, n_train=len(tr), batch=size, arm=arm, ms=ms, ms_per_1k=1000 * ms / size,
                                 loops=r.exit_at.float().mean().item(), max_loop=int(r.exit_at.max())))
                print(did, size, arm, f"{ms:.1f} ms  loops {rows[-1]['loops']:.2f}", flush=True)
            torch.cuda.empty_cache()
    with open(RES, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
