"""Scheduling per-row exits: plain batches vs continuous depth batching vs depth buckets, draining
a queue of query rows (cached LoopICL, 4 ensemble members, train rows cached once at 8 loops).

A queue of QUEUE query rows (test rows of the split, resampled with replacement) is processed
with a batch / pool size S. All arms below share the same loop code (``loopicl_cdb``, with the
train-side projections cached); only the scheduling differs. Arms:
    static_L8          plain batches of S rows, every row 8 loops
    static_<g>_t0      plain batches, per-row gate g, finished rows dropped, batch ends with its last row
    static_<g>_t0.1    same with the tail cut (stop all once <= 10% of the batch is left)
    cdb_<g>            pool of S slots, freed slots refilled once S/2 are free, depths mixed in a step
    bucket_<g>         depth buckets: each step runs one depth on S rows (min_fill S, and S/2)
    orig_static_<g>_t0 plain batches with the original rowgate loop (``run_rows``), for reference
cdb_ and bucket_ make exactly the same per-row decisions as static_<g>_t0
(tests/test_loopicl_cdb.py), so they have the "no tail" accuracy of write-up section 3.3.

    python bench/bench_loopicl_cdb.py
"""

import csv
import time

import numpy as np
import torch

from loopicl_rowexit import paths
from loopicl_rowexit.data import load_openml, splits
from loopicl_rowexit.loopicl_cdb import run_bucketed, run_cdb, run_static
from loopicl_rowexit.loopicl_ext import ensemble_proba
from loopicl_rowexit.loopicl_rowgate import OUT, T_CAP, ThresholdGate, gated_prefill, load_ee, load_gate
from loopicl.interface.classifier import LoopICLClassifier

RES = paths.ROOT / "results" / "loopicl" / "cdb.csv"
DATASETS = (40982, 23, 1462, 1494, 31)
SIZES = (16, 32, 64, 256, 1024)
QUEUE = 2048
REPS = 3


def med(fn):
    fn()
    torch.cuda.synchronize()
    ts, r = [], None
    for _ in range(REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1000 * sorted(ts)[REPS // 2], r


@torch.no_grad()
def main():
    m = load_ee("cuda")
    gates = {"seq_pred_b0.01": load_gate(OUT / "gates" / "seq_pred_b0.01.pt"),
             "kl0.003": ThresholdGate("kl_prev", 0.003)}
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
        idx = torch.as_tensor(np.random.default_rng(0).integers(0, cap["Xte"].shape[1], QUEUE), device="cuda")
        Xq = cap["Xte"][:, idx]
        for S in SIZES:
            arms = {"static_L8": lambda: run_cdb(m, Xq, c8, slots=S, refill="static")}
            for gn, g in gates.items():
                arms[f"static_{gn}_t0"] = lambda g=g: run_cdb(m, Xq, c8, gate=g, slots=S, refill="static")
                arms[f"static_{gn}_t0.1"] = lambda g=g: run_cdb(m, Xq, c8, gate=g, slots=S, refill="static", tail=0.1)
                arms[f"cdb_{gn}"] = lambda g=g: run_cdb(m, Xq, c8, gate=g, slots=S, refill_min=S // 2)
                arms[f"bucket_{gn}"] = lambda g=g: run_bucketed(m, Xq, c8, gate=g, slots=S)
                arms[f"bucket_{gn}_half"] = lambda g=g: run_bucketed(m, Xq, c8, gate=g, slots=S, min_fill=S // 2)
                arms[f"orig_static_{gn}_t0"] = lambda g=g: run_static(m, Xq, c8, S, gate=g, tail=0.0)
            ref_exit = {}
            for arm, fn in arms.items():
                ms, r = med(fn)
                if not arm.startswith("orig"):
                    exit_at, done, occ = r.exit_at, r.done_time(), r.occupancy
                else:
                    _, exit_at, done = r
                    occ = float("nan")
                if arm.startswith("static_") and arm.endswith("_t0"):
                    ref_exit[arm[len("static_"):-3]] = exit_at
                gn = next((n for n in gates if arm in (f"cdb_{n}", f"bucket_{n}", f"bucket_{n}_half",
                                                        f"orig_static_{n}_t0")), None)
                agree = (exit_at == ref_exit[gn]).float().mean().item() if gn in ref_exit else float("nan")
                rows.append(dict(did=did, n_train=len(tr), size=S, arm=arm, ms=ms, rows_per_s=QUEUE / ms * 1000,
                                 loops=exit_at.float().mean().item(), mean_done_ms=1000 * float(np.mean(done)),
                                 occupancy=occ, agree_with_t0=agree))
                print(did, S, f"{arm:28s} {ms:8.1f} ms  loops {rows[-1]['loops']:.2f}  "
                      f"done {rows[-1]['mean_done_ms']:.0f} ms  occ {occ:.0f}  agree {agree:.3f}", flush=True)
            torch.cuda.empty_cache()
        with open(RES, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("wrote", RES)


if __name__ == "__main__":
    main()
