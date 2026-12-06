"""Cost of one loop step when the query rows sit at one depth vs spread over 8 depths.

Same 5 OpenML datasets / first split / 4 ensemble members as bench_loopicl_cdb.py, train rows cached
at 8 loops. 32 query rows run one step (with decoding, as a gated step does):
    one_depth     all 32 rows at loop 4 (one depth group: one pass over one train cache)
    8_depths      4 rows at each of loops 1..8, one block call per depth group ("group" mode)
    8_depths_pad  the same, depth groups padded and stacked into one call per block ("pad" mode)
Median of 200 steps after warm-up.

    python bench/bench_mixed_step.py
"""

import csv
import time

import numpy as np
import torch

from loopicl_rowexit import paths
from loopicl_rowexit.data import load_openml, splits
from loopicl_rowexit.loopicl_cdb import mixed_step, padded_step
from loopicl_rowexit.loopicl_ext import embed_test_rows, ensemble_proba
from loopicl_rowexit.loopicl_rowgate import T_CAP, gated_prefill, load_ee
from loopicl.interface.classifier import LoopICLClassifier

RES = paths.ROOT / "results" / "loopicl" / "mixed_step.csv"
DATASETS = (40982, 23, 1462, 1494, 31)
S, REPS = 32, 200


def med_ms(fn):
    for _ in range(10):
        fn()
    ts = []
    for _ in range(REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


@torch.no_grad()
def main():
    m = load_ee("cuda")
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
        idx = torch.as_tensor(np.random.default_rng(0).integers(0, cap["Xte"].shape[1], S), device="cuda")
        xe, xd = embed_test_rows(m, cap["Xte"][:, idx], c8)
        k = S // T_CAP
        arms = {
            "one_depth": lambda: mixed_step(m, xe, xd, c8, [(3, 0, S)], True),
            "8_depths": lambda: mixed_step(m, xe, xd, c8, [(t, t * k, (t + 1) * k) for t in range(T_CAP)], True),
            "8_depths_pad": lambda: padded_step(m, xe, xd, c8, [(t, t * k, (t + 1) * k) for t in range(T_CAP)], True),
        }
        for arm, fn in arms.items():
            rows.append(dict(did=did, n_train=len(tr), rows=S, arm=arm, ms=med_ms(fn)))
        r = {x["arm"]: x["ms"] for x in rows[-3:]}
        print(did, "  ".join(f"{a} {v:.2f} ms" for a, v in r.items()), f"ratio {r['8_depths'] / r['one_depth']:.2f}x",
              flush=True)
    with open(RES, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for arm in arms:
        print(f"mean {arm}: {np.mean([x['ms'] for x in rows if x['arm'] == arm]):.2f} ms")
    print("wrote", RES)


if __name__ == "__main__":
    main()
