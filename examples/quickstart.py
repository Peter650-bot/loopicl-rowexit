"""Cached LoopICL with per-row early exit, on one OpenML dataset (qsar-biodeg).

The train rows are looped once and cached (8 loops); each query row then stops at its own loop,
decided by the learned MLP gate or the training-free KL rule, scheduled in plain batches or depth buckets.

    python examples/quickstart.py
"""

import numpy as np
import torch

from loopicl_rowexit.data import load_openml, metrics, splits
from loopicl_rowexit.loopicl_cdb import run_bucketed
from loopicl_rowexit.loopicl_ext import ensemble_proba
from loopicl_rowexit.loopicl_rowgate import OUT, T_CAP, ThresholdGate, gated_prefill, load_ee, load_gate, run_rows
from loopicl.interface.classifier import LoopICLClassifier

torch.manual_seed(0)
model = load_ee("cuda")  # LoopICL early-exit checkpoint (backbone = released LoopICL)
X, y = load_openml(1494)
tr, te = next(splits(y, 1))
clf = LoopICLClassifier(model=model, n_estimators=4, random_state=0, device="cuda")
clf.fit(X.iloc[tr], y[tr])  # preprocessing + 4 ensemble members, as in LoopICL

cache = {}


def method(gate, scheduler, loops):
    def logits_fn(Xtr, ytr, Xte):  # called by ensemble_proba with all 4 members stacked
        if "c" not in cache:  # fit once: train rows loop 8 times, every loop's K/V is kept
            cache["c"] = gated_prefill(model, Xtr, ytr, T_CAP)
        c = cache["c"]
        if gate is None:
            r = run_rows(model, Xte, c)  # every query row runs all 8 loops
        elif scheduler == "plain":
            r = run_rows(model, Xte, c, gate=gate, tail=0.1)  # per-row exit, plain batch, tail cut
        else:
            r = run_bucketed(model, Xte, c, gate=gate, slots=32)  # per-row exit, depth buckets of 32 rows
        loops.append(r.exit_at.float().mean().item())
        return {0: r.logits}
    return logits_fn


gates = {"fixed 8 loops": None,
         "learned gate": load_gate(OUT / "gates" / "seq_pred_b0.01.pt"),
         "KL rule": ThresholdGate("kl_prev", 0.003)}
for name, gate in gates.items():
    for scheduler in (("plain",) if gate is None else ("plain", "buckets")):
        loops = []
        p = ensemble_proba(clf, X.iloc[te], method(gate, scheduler, loops))[0]
        full = np.zeros((len(te), int(y.max()) + 1))
        full[:, clf.classes_] = p
        m = metrics(full, y[te])
        print(f"{name:14s} {scheduler:8s} log-loss {m['logloss']:.4f}  acc {m['acc']:.3f}  mean query loops {loops[0]:.2f}")
