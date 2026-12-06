"""Which loop's context should a query row read? Query rows stopped at loop L (1..8), with the
train-row context taken from:
  matched  loop t during the query's loop t, and loop L at the decoder (= LoopICL run for L loops)
  dec8     loop t during the loops, but loop 8 at the decoder
  all8     loop 8 during every query loop and at the decoder
22 OpenML datasets x 3 splits, EE checkpoint (backbone = released LoopICL), 4 members, train rows
cached at 8 loops.

    python bench/eval_loopicl_ctxloop.py
"""

import csv

import numpy as np
import torch

from loopicl_rowexit import paths
from loopicl_rowexit.data import OPENML_SMALL_CLS, load_openml, splits
from loopicl_rowexit.loopicl_ext import embed_test_rows, ensemble_proba
from loopicl_rowexit.loopicl_rowgate import T_CAP, _decode, _encode_y, gated_prefill, load_ee
from loopicl.interface.classifier import LoopICLClassifier

RES = paths.ROOT / "results" / "loopicl" / "ctxloop.csv"


def query_loops(model, cache, Xte, kv_loop=None):
    """Yield (t, query state) after each query loop; kv_loop fixes the train loop read by attention."""
    x_BRCE, x_BRD = embed_test_rows(model, Xte, cache)
    emb = model.axial_embedder
    hb = emb.num_axial_blocks * emb.num_within_per_round
    kb = emb.num_axial_blocks * emb.num_icl_per_round
    for t in range(T_CAP):
        if model.loop_film is not None:
            x_BRD = model._apply_film(x_BRD, t)
        s = t if kv_loop is None else kv_loop
        x_BRCE, x_BRD = model._axial_step_test_only(
            x_BRCE, x_BRD, within_hiddens=cache.within_hiddens[s * hb:(s + 1) * hb],
            icl_kvs=cache.icl_kvs[s * kb:(s + 1) * kb], num_train=cache.num_train)
        yield t, x_BRD


def logits_fn(model):
    def fn(Xtr, ytr, Xte):
        cache = gated_prefill(model, Xtr, ytr, T_CAP)
        assert cache.num_loops == T_CAP
        out = {}
        for t, h in query_loops(model, cache, Xte):
            out[f"matched_{t + 1}"] = _decode(model, cache, t, h)
            out[f"dec8_{t + 1}"] = _decode(model, cache, T_CAP - 1, h)
        for t, h in query_loops(model, cache, Xte, kv_loop=T_CAP - 1):
            out[f"all8_{t + 1}"] = _decode(model, cache, T_CAP - 1, h)
        return out
    return fn


@torch.no_grad()
def main():
    m = load_ee("cuda")
    rows = []
    for did in OPENML_SMALL_CLS:
        X, y = load_openml(did)
        for si, (tr, te) in enumerate(splits(y, 3, max_train=2048)):
            clf = LoopICLClassifier(model=m, n_estimators=4, random_state=si, device="cuda")
            clf.fit(X.iloc[tr], y[tr])
            try:
                P = ensemble_proba(clf, X.iloc[te], logits_fn(m))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(did, si, "skip: OOM", flush=True)
                continue
            yi, ok = _encode_y(clf, np.asarray(y[te]))
            for key, p in P.items():
                arm, L = key.rsplit("_", 1)
                p = np.clip(p[ok].astype(np.float64), 1e-7, 1)
                p /= p.sum(1, keepdims=True)
                rows.append(dict(did=did, split=si, arm=arm, L=int(L),
                                 logloss=float(-np.log(p[np.arange(ok.sum()), yi[ok]]).mean()),
                                 acc=float((p.argmax(1) == yi[ok]).mean())))
            r5 = {r["arm"]: r["logloss"] for r in rows[-len(P):] if r["L"] == 5}
            print(did, si, "L=5", "  ".join(f"{k} {v:.4f}" for k, v in r5.items()), flush=True)
            torch.cuda.empty_cache()
        with open(RES, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("wrote", RES)


if __name__ == "__main__":
    main()
