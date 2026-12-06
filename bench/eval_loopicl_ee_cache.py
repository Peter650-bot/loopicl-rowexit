"""LoopICL early exit with a per-loop K/V cache vs LoopICL's default (uncached) early exit.

LoopICL's early-exit model inherits ``prefill()`` from LoopICL, which never calls the exit gate
(it would run all 16 loops). Here ``prefill`` runs the gate after every train-only loop and stops
the train loops at the same point the joint forward would (the gate sees only training rows, and
training rows never attend to test rows, so the decision is identical). ``predict_cached`` then
loops the test rows that many times against the cached K/V.

Single fit+predict on the 22 small OpenML datasets x 3 splits, 4 estimators, RTX 2080, fp32.
"prefill" and "predict-only" are the two halves of the cached call: in a fit-once/predict-many
setting only predict-only is paid per new batch of queries.

    python bench/eval_loopicl_ee_cache.py
"""

import csv
import time

import numpy as np
import torch

from loopicl_rowexit import paths
from loopicl_rowexit.data import OPENML_NAMES, OPENML_SMALL_CLS, load_openml, metrics, splits
from loopicl_rowexit.loopicl_ext import LOOPICL_SRC  # noqa: F401  (puts LoopICL on sys.path)
from loopicl.interface.classifier import _DEFAULT_EE_WEIGHTS, LoopICLClassifier

OUT = paths.ROOT / "results" / "loopicl" / "early_exit_cache.csv"
QS = (0.3, 0.5, 0.7)


def install_gated_prefill(model, timers):
    """Replace model.prefill / predict_cached with gate-aware, timed versions (instance attributes)."""
    cls = type(model)

    def prefill(X_train, y_train, num_loops=None):
        st = dict(t=0, surv=None, prev=None, lams=[], done=False)

        def step(x_BRCE, x_BRD, **kw):
            if st["done"]:  # gate already exited: remaining loops are no-ops
                return x_BRCE, x_BRD, [], []
            out = cls._axial_step_chunked(model, x_BRCE, x_BRD, **kw)
            lam, st["prev"] = model.exit_gate(out[1], kw["num_train"], st["t"], st["prev"], st["lams"])
            st["lams"].append(lam)
            st["surv"] = (1.0 - lam) if st["surv"] is None else st["surv"] * (1.0 - lam)
            st["t"] += 1
            if (1.0 - st["surv"]).mean().item() > model.exit_q:  # same rule as LoopICLEarlyExit.forward
                st["done"] = True
            return out

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model._axial_step_chunked = step
        try:
            cache = cls.prefill(model, X_train, y_train, num_loops=model.num_icl_loops)
        finally:
            del model._axial_step_chunked
        cache.num_loops = st["t"]
        torch.cuda.synchronize()
        timers["prefill"] += time.perf_counter() - t0
        return cache

    def predict_cached(X_test, cache):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = cls.predict_cached(model, X_test, cache)
        torch.cuda.synchronize()
        timers["predict"] += time.perf_counter() - t0
        return out

    model.prefill = prefill
    model.predict_cached = predict_cached


def run(clf, X, y, tr, te, model, calls):
    clf.fit(X.iloc[tr], y[tr])
    calls.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    p = clf.predict_proba(X.iloc[te])
    torch.cuda.synchronize()
    return p, 1000 * (time.perf_counter() - t0), len(calls)


def main():
    model = LoopICLClassifier._load_checkpoint(_DEFAULT_EE_WEIGHTS, "cuda")
    calls = []
    model.exit_gate.register_forward_hook(lambda *a: calls.append(1))
    timers = dict(prefill=0.0, predict=0.0)
    install_gated_prefill(model, timers)
    rows = []
    for did in OPENML_SMALL_CLS:
        X, y = load_openml(did)
        for si, (tr, te) in enumerate(splits(y, 3, max_train=2048)):
            for q in QS:
                model.exit_q = q  # read by the gated prefill
                kw = dict(model=model, n_estimators=4, random_state=si, device="cuda", exit_q=q)
                # default early exit: joint train+test loops, no cache
                p0, ms0, l0 = run(LoopICLClassifier(**kw), X, y, tr, te, model, calls)
                # cached early exit: test_chunk_size=n_test -> prefill + predict_cached, same ensemble inputs
                timers.update(prefill=0.0, predict=0.0)
                p1, ms1, l1 = run(LoopICLClassifier(**kw, test_chunk_size=len(te)), X, y, tr, te, model, calls)
                for mode, p, ms, loops in (("nocache", p0, ms0, l0), ("cache", p1, ms1, l1)):
                    full = np.zeros((len(te), int(y.max()) + 1))
                    full[:, clf_classes(y, tr)] = p
                    m = metrics(full, y[te])
                    rows.append(dict(q=q, mode=mode, did=did, split=si, n_train=len(tr), n_test=len(te),
                                     loops=loops, ms=ms,
                                     prefill_ms=1000 * timers["prefill"] if mode == "cache" else "",
                                     predict_ms=1000 * timers["predict"] if mode == "cache" else "",
                                     logloss=m["logloss"], acc=m["acc"],
                                     max_dproba=float(np.abs(p1 - p0).max())))
        print(did, OPENML_NAMES.get(did, ""), "done", flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def clf_classes(y, tr):
    return np.unique(y[tr])


if __name__ == "__main__":
    main()
