"""Per-row loop gate on cached LoopICL vs fixed depth and LoopICL's own (per-dataset) early exit.

22 small OpenML datasets x 3 splits, 4 estimators, RTX 2080, fp32 (same splits/seeds as
eval_loopicl_ee_cache.py). Every arm runs the real deployed code path; timings are the min of
two runs. "prefill" = train-row loops (paid once per fit in a fit-once / predict-many setting),
"predict" = query-row loops + decoding (paid for every new batch of queries).

Arms
  fixed_L{L}          cached, every row L loops
  ee_nocache_q{q}     LoopICL's early exit, joint train+test loops (their default path, up to 16)
  ee_cache_q{q}       same decision, cached (train rows stop at the gate, all query rows follow)
  ee_cache8_q{q}      same, capped at 8 loops (like-for-like with mode A)
  A_{gate}_t{tail}    train rows: LoopICL's gate (q_d, cap 8); query rows: per-row gate (q=0.5)
  B_{gate}_t{tail}    train rows: 8 loops; query rows: per-row gate (q=0.5)
  {gate} is a learned gate (runs/loopicl_rowgate/gates/*.pt) or a training-free rule
  kl_prev_{tau} (stop once KL(p_t || p_{t-1}) < tau). tail: see run_rows.

    python bench/eval_loopicl_rowgate.py --gates seq_pred_b0.01 seq_nopred_b0.01 seq_pred_b0.03 --rules kl_prev:0.003 kl_prev:0.001
"""

import argparse
import csv
import time

import numpy as np
import torch

from loopicl_rowexit import paths
from loopicl_rowexit.data import OPENML_NAMES, OPENML_SMALL_CLS, load_openml, metrics, splits
from loopicl_rowexit.loopicl_rowgate import OUT as GATE_DIR
from loopicl_rowexit.loopicl_rowgate import T_CAP, ThresholdGate, gated_prefill, load_ee, load_gate, run_rows
from loopicl.interface.classifier import LoopICLClassifier

RES = paths.ROOT / "results" / "loopicl" / "rowgate.csv"


def install(model, cfg, rec):
    """Patch model.prefill / predict_cached (instance attributes) with the arm's cached path."""

    def prefill(X_train, y_train, num_loops=None):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cache = gated_prefill(model, X_train, y_train, cfg["T"], q=cfg.get("q_d"))
        torch.cuda.synchronize()
        rec["prefill"] += time.perf_counter() - t0
        rec["train_loops"] = cache.num_loops
        return cache

    def predict_cached(X_test, cache):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = run_rows(model, X_test, cache, gate=cfg.get("gate"), q=cfg.get("q", 0.5), tail=cfg.get("tail", 0.0))
        torch.cuda.synchronize()
        rec["predict"] += time.perf_counter() - t0
        rec["query_loops"] = r.exit_at.float().mean().item()
        return r.logits

    model.prefill = prefill
    model.predict_cached = predict_cached


def run_arm(model, arm, X, y, tr, te, si, reps=2):
    kind = arm["kind"]
    best = None
    for _ in range(reps):
        rec = dict(prefill=0.0, predict=0.0, train_loops=np.nan, query_loops=np.nan)
        if kind == "nocache":
            calls = []
            h = model.exit_gate.register_forward_hook(lambda *a: calls.append(1))
            clf = LoopICLClassifier(model=model, n_estimators=4, random_state=si, device="cuda", exit_q=arm["q"])
        else:
            install(model, arm, rec)
            clf = LoopICLClassifier(model=model, n_estimators=4, random_state=si, device="cuda",
                                    test_chunk_size=len(te))
        clf.fit(X.iloc[tr], y[tr])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = clf.predict_proba(X.iloc[te])
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0)
        if kind == "nocache":
            h.remove()
            rec["train_loops"] = rec["query_loops"] = len(calls)
            rec["prefill"] = rec["predict"] = np.nan
        if best is None or ms < best[1]:
            best = (p, ms, dict(rec), clf.classes_)
    p, ms, rec, classes = best
    full = np.zeros((len(te), int(y.max()) + 1))
    full[:, classes] = p
    m = metrics(full, y[te])
    return dict(ms=ms, prefill_ms=1000 * rec["prefill"], predict_ms=1000 * rec["predict"],
                train_loops=rec["train_loops"], query_loops=rec["query_loops"], logloss=m["logloss"], acc=m["acc"])


def arms(gates, rules, q_d):
    out = [dict(name=f"fixed_L{L}", kind="cache", T=L) for L in (1, 2, 3, 4, 5, 6, 8)]
    for q in (0.3, 0.5, 0.7):
        out += [dict(name=f"ee_nocache_q{q}", kind="nocache", q=q),
                dict(name=f"ee_cache_q{q}", kind="cache", T=16, q_d=q),
                dict(name=f"ee_cache8_q{q}", kind="cache", T=T_CAP, q_d=q)]
    per_row = dict(gates)
    per_row.update({f"{k}_{tau}": ThresholdGate(k, tau) for k, tau in rules})
    for gname, g in per_row.items():
        out += [dict(name=f"A_{gname}_t0.1", kind="cache", T=T_CAP, q_d=q_d, gate=g, q=0.5, tail=0.1),
                dict(name=f"B_{gname}_t0", kind="cache", T=T_CAP, gate=g, q=0.5, tail=0.0),
                dict(name=f"B_{gname}_t0.1", kind="cache", T=T_CAP, gate=g, q=0.5, tail=0.1)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", nargs="+", default=[])
    ap.add_argument("--rules", nargs="*", default=[], help="kind:tau, e.g. kl_prev:0.003")
    ap.add_argument("--q-d", type=float, default=0.5, help="LoopICL gate threshold for mode A train rows")
    ap.add_argument("--out", default=str(RES))
    ap.add_argument("--max-datasets", type=int, default=None, help="smoke test")
    a = ap.parse_args()
    model = load_ee("cuda")
    gates = {g: load_gate(GATE_DIR / "gates" / f"{g}.pt") for g in a.gates}
    rules = [(r.split(":")[0], float(r.split(":")[1])) for r in a.rules]
    A = arms(gates, rules, a.q_d)
    # warm-up (cudnn / allocator) on the first split, not recorded
    X, y = load_openml(next(iter(OPENML_SMALL_CLS)))
    tr, te = next(splits(y, 3, max_train=2048))
    for arm in A:
        run_arm(model, arm, X, y, tr, te, 0, reps=1)
    rows = []
    t0 = time.time()
    for did in list(OPENML_SMALL_CLS)[:a.max_datasets]:
        X, y = load_openml(did)
        for si, (tr, te) in enumerate(splits(y, 3, max_train=2048)):
            for arm in A:
                r = run_arm(model, arm, X, y, tr, te, si)
                rows.append(dict(arm=arm["name"], did=did, split=si, n_train=len(tr), n_test=len(te), **r))
        print(did, OPENML_NAMES.get(did, ""), f"done {time.time() - t0:.0f}s", flush=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
