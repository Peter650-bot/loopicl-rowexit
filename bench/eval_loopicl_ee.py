"""LoopICL early-exit gate vs fixed depth on the 22 small OpenML datasets x 3 splits.

The EE checkpoint's backbone is byte-identical to the released LoopICL, so one model serves
both: fixed depth = exit_q 1.0 + num_loops L; early exit = exit_q q, up to 16 loops.
Records log-loss, acc, predict wall-clock and the loop at which the gate stopped.

    python bench/eval_loopicl_ee.py
"""

import csv
import time

import numpy as np
import torch

from loopicl_rowexit import paths
from loopicl_rowexit.data import OPENML_NAMES, OPENML_SMALL_CLS, load_openml, metrics, splits
from loopicl_rowexit.loopicl_ext import LOOPICL_SRC  # noqa: F401  (puts LoopICL on sys.path)
from loopicl.interface.classifier import _DEFAULT_EE_WEIGHTS, LoopICLClassifier

OUT = paths.ROOT / "results" / "loopicl" / "early_exit.csv"
ARMS = [("ee", q, None) for q in (0.3, 0.5, 0.7)] + [("fixed", 1.0, L) for L in (2, 3, 4, 6, 8, 12, 16)]


def main():
    model = LoopICLClassifier._load_checkpoint(_DEFAULT_EE_WEIGHTS, "cuda")
    calls = []
    model.exit_gate.register_forward_hook(lambda *a: calls.append(1))
    rows = []
    for did in OPENML_SMALL_CLS:
        X, y = load_openml(did)
        for si, (tr, te) in enumerate(splits(y, 3, max_train=2048)):
            for kind, q, L in ARMS:
                clf = LoopICLClassifier(model=model, n_estimators=4, random_state=si, device="cuda", exit_q=q,
                                        num_loops=L)
                clf.fit(X.iloc[tr], y[tr])
                calls.clear()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                p = clf.predict_proba(X.iloc[te])
                torch.cuda.synchronize()
                ms = 1000 * (time.perf_counter() - t0)
                full = np.zeros((len(te), int(y.max()) + 1))
                full[:, clf.classes_] = p
                m = metrics(full, y[te])
                rows.append(dict(arm=f"{kind}_q{q}" if kind == "ee" else f"fixed_L{L}", did=did, split=si,
                                 n_train=len(tr), n_test=len(te), loops=len(calls), ms=ms,
                                 logloss=m["logloss"], acc=m["acc"]))
        print(did, OPENML_NAMES.get(did, ""), "done", flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
