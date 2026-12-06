"""Per-row loop gate for cached LoopICL (early-exit checkpoint, frozen backbone).

Train rows loop alone and their per-loop K/V, inducing states and normalised embeddings are
cached (``gated_prefill``). Query rows then loop against that cache; because a query row only
attends to train rows, each query row can stop at its own loop and be dropped from the batch
(``run_rows``). A row that stops at loop t is decoded with the train embeddings of loop t, which
is exactly what the joint forward at ``num_loops=t`` does.

Train-row depth:
    mode "B": a fixed number of loops (T_CAP = 8, the backbone's training limit);
    mode "A": LoopICL's own dataset gate decides (stop when mean_B F_t > q), capped at T_CAP.

The per-row gate reads, for each query row at loop t (averaged over ensemble members):
    a fixed random projection of the row state, log(1 + its relative change), prediction entropy /
    max-prob / margin / KL(p_t || p_{t-1}), the train-row summary c_t and its change (from
    LoopICL's own gate compressor), a one-hot of t, log n_train and the number of classes.
It outputs a stop probability lambda_t (sequential) or, with ``upfront``, a distribution over
depths from loop-1 features. Training minimises, per row, the expected loss under the
gate's exit distribution plus beta * expected loops (see ``expected_loss``).

    python -m loopicl_rowexit.loopicl_rowgate collect --split train --n 2400 --seed 11
    python -m loopicl_rowexit.loopicl_rowgate collect --split val --n 300 --seed 22
    python -m loopicl_rowexit.loopicl_rowgate collect-openml
    python -m loopicl_rowexit.loopicl_rowgate headroom
    python -m loopicl_rowexit.loopicl_rowgate train
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import paths
from .loopicl_ext import LOOPICL_SRC, embed_test_rows, ensemble_proba  # noqa: F401 (sys.path)
from loopicl.interface.classifier import _DEFAULT_EE_WEIGHTS, LoopICLClassifier  # noqa: E402

ROOT = paths.ROOT
OUT = ROOT / "runs" / "loopicl_rowgate"
T_CAP = 8
PROJ = 64
N_PRED = 4
PRED_SLICE = slice(PROJ + 1, PROJ + 1 + N_PRED)
N_FEAT = PROJ + 1 + N_PRED + 16 + T_CAP + 2


def load_ee(device: str = "cuda"):
    m = LoopICLClassifier._load_checkpoint(_DEFAULT_EE_WEIGHTS, device).eval()
    if m.use_loop_residual_scaling:
        raise RuntimeError("residual scaling makes the trajectory depend on L")
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _proj(model) -> torch.Tensor:
    P = getattr(model, "_rowgate_P", None)
    if P is None:
        D = model._D
        P = torch.randn(D, PROJ, generator=torch.Generator().manual_seed(0)) / math.sqrt(D)
        P = P.to(next(model.parameters()).device)
        model._rowgate_P = P
    return P


# ---------------------------------------------------------------------------- train side
@torch.no_grad()
def gated_prefill(model, X_train: torch.Tensor, y_train: torch.Tensor, n_loops: int = T_CAP,
                  q: Optional[float] = None):
    """LoopICL ``prefill`` that also keeps, per loop, the normalised train embeddings (for
    decoding a query row that exits at that loop) and LoopICL's gate state. With ``q`` the train
    loops stop where LoopICL's dataset gate fires (same rule as ``LoopICLEarlyExit.forward``)."""
    cls = type(model)
    st = dict(t=0, surv=None, prev=None, lams=[], done=False, normed=[], c=[], cdf=[])

    def step(x_BRCE, x_BRD, **kw):
        if st["done"]:
            return x_BRCE, x_BRD, [], []
        out = cls._axial_step_chunked(model, x_BRCE, x_BRD, **kw)
        x = out[1]
        st["normed"].append(model.output_norm(x))
        lam, c = model.exit_gate(x, kw["num_train"], st["t"], st["prev"], st["lams"])
        st["prev"] = c
        st["c"].append(c.float())
        st["lams"].append(lam)
        st["surv"] = (1.0 - lam) if st["surv"] is None else st["surv"] * (1.0 - lam)
        cdf = (1.0 - st["surv"]).mean().item()
        st["cdf"].append(cdf)
        st["t"] += 1
        if q is not None and cdf > q:
            st["done"] = True
        return out

    model._axial_step_chunked = step
    try:
        cache = cls.prefill(model, X_train, y_train, num_loops=n_loops)
    finally:
        del model._axial_step_chunked
    cache.num_loops = st["t"]
    cache.train_normed = st["normed"]
    cache.gate_c = st["c"]
    cache.their_cdf = st["cdf"]
    cache.n_classes = int(y_train.max().item()) + 1
    cache.glob = [_glob_feats(cache, t) for t in range(cache.num_loops)]
    return cache


def _glob_feats(cache, t: int) -> torch.Tensor:
    """Table-level gate inputs at loop t (same for every query row): c_t, its change, one-hot t,
    log n_train, number of classes."""
    c = cache.gate_c[t].mean(0)
    dev = c.device
    dc = c - cache.gate_c[t - 1].mean(0) if t > 0 else torch.zeros_like(c)
    oh = F.one_hot(torch.tensor(min(t, T_CAP - 1), device=dev), T_CAP).float()
    size = torch.tensor([math.log(cache.num_train) / 8, cache.n_classes / 10], device=dev)
    return torch.cat([c, dc, oh, size])


# ---------------------------------------------------------------------------- query side
def _decode(model, cache, t: int, x_BRD: torch.Tensor) -> torch.Tensor:
    lg = model.many_class_decoder(cache.train_normed[t], model.output_norm(x_BRD), cache.y_BN)
    return torch.nan_to_num(lg.transpose(0, 1), nan=0.0)  # (B, M, K)


def row_features(model, cache, t: int, h: torch.Tensor, h_prev: torch.Tensor,
                 logits: Optional[torch.Tensor], logp_prev: Optional[torch.Tensor]):
    """(features (M, N_FEAT), logp (B, M, C) or None). Member-averaged; no labels, no other rows."""
    M = h.shape[1]
    dev = h.device
    C = cache.n_classes
    hf = h.float()
    proj = hf.mean(0) @ _proj(model)
    rel = ((hf - h_prev.float()).norm(dim=-1) / h_prev.float().norm(dim=-1).clamp_min(1e-6))
    rel = torch.log1p(rel).clamp(max=20.0).mean(0)  # log-scaled: loop 1 starts from a near-zero state
    logp = None
    if logits is not None:
        logp = torch.log_softmax(logits[..., :C].float(), -1)
        p = logp.exp()
        ent = -(p * logp).sum(-1) / math.log(max(C, 2))
        top = p.topk(min(2, C), -1).values
        maxp = top[..., 0]
        margin = top[..., 0] - top[..., 1] if C > 1 else torch.ones_like(maxp)
        kl = (p * (logp - logp_prev)).sum(-1) if logp_prev is not None else torch.zeros_like(maxp)
        pred = torch.stack([ent, maxp, margin, kl], -1).mean(0)
    else:
        pred = torch.zeros(M, N_PRED, device=dev)
    f = torch.cat([proj, rel[:, None], pred, cache.glob[t].expand(M, -1)], 1)
    return f, logp


@dataclass
class RowResult:
    logits: torch.Tensor  # (B, M, K)
    exit_at: torch.Tensor  # (M,) 1-based loop at which each row was decoded
    per_loop_logits: List[torch.Tensor] = field(default_factory=list)  # record mode
    per_loop_feats: List[torch.Tensor] = field(default_factory=list)  # record mode


@torch.no_grad()
def run_rows(model, X_test: torch.Tensor, cache, gate: Optional["RowGate"] = None, q: float = 0.5,
             depths: Optional[torch.Tensor] = None, record: bool = False, compact: bool = True,
             tail: float = 0.0) -> RowResult:
    """Query rows loop against the train cache; each row stops on its own.

    gate None and depths None: every row runs all ``cache.num_loops`` loops (= predict_cached).
    depths (M,): row i stops at loop depths[i] (tests). record: no early stop, keep per-loop
    logits and features of every row (data collection).
    tail: once no more than ``tail * M`` rows are still looping, they all stop (the loop count is
    set by the slowest row, and on a latency-bound GPU a nearly empty loop costs a full loop).
    """
    x_BRCE, x_BRD = embed_test_rows(model, X_test, cache)
    B, M = x_BRD.shape[:2]
    T = cache.num_loops
    dev = x_BRD.device
    emb = model.axial_embedder
    hb = emb.num_axial_blocks * emb.num_within_per_round
    kb = emb.num_axial_blocks * emb.num_icl_per_round
    active = torch.arange(M, device=dev)
    exit_at = torch.full((M,), T, dtype=torch.long, device=dev)
    surv = torch.ones(M, device=dev)
    out = None
    h_prev, logp_prev, upfront_depth = x_BRD, None, None
    res = RowResult(None, exit_at)
    use_gate = gate is not None and depths is None and not record
    done = torch.zeros(M, dtype=torch.bool, device=dev)
    for t in range(T):
        if model.loop_film is not None:
            x_BRD = model._apply_film(x_BRD, t)
        x_BRCE, x_BRD = model._axial_step_test_only(
            x_BRCE, x_BRD, within_hiddens=cache.within_hiddens[t * hb:(t + 1) * hb],
            icl_kvs=cache.icl_kvs[t * kb:(t + 1) * kb], num_train=cache.num_train)
        need_pred = record or (use_gate and gate.use_pred and (not gate.upfront or t == 0))
        logits = _decode(model, cache, t, x_BRD) if need_pred else None
        f = None
        if record or (use_gate and (not gate.upfront or t == 0)):
            f, logp = row_features(model, cache, t, x_BRD, h_prev, logits, logp_prev)
            logp_prev = logp
        if record:
            res.per_loop_logits.append(logits)
            res.per_loop_feats.append(f)
        if t == T - 1:
            stop = torch.ones(len(active), dtype=torch.bool, device=dev)
        elif depths is not None:
            stop = depths[active] == t + 1
        elif not use_gate:
            stop = torch.zeros(len(active), dtype=torch.bool, device=dev)
        elif gate.upfront:
            if t == 0:
                upfront_depth = gate.depth(f, q)
            stop = upfront_depth[active] == t + 1
        else:
            surv = surv * (1.0 - gate.hazard(f))
            stop = (1.0 - surv) > q
        if not compact:
            stop = stop & ~done
        n_left = int((~stop).sum()) - (int(done.sum()) if not compact else 0)  # the one host sync per loop
        if use_gate and tail > 0 and 0 < n_left <= tail * M:
            stop = torch.ones_like(stop) if compact else ~done
            n_left = 0
        h_prev = x_BRD
        if n_left < len(stop) - (int(done.sum()) if not compact else 0):
            idx = stop.nonzero().squeeze(1)
            lg = logits[:, idx] if logits is not None else _decode(model, cache, t, x_BRD[:, idx])
            if out is None:
                out = lg.new_zeros(B, M, lg.shape[-1])
            out[:, active[idx]] = lg
            exit_at[active[idx]] = t + 1
            if t == T - 1:
                break
            keep = (~stop).nonzero().squeeze(1)
            if compact:
                x_BRCE, x_BRD, h_prev = x_BRCE[:, keep], x_BRD[:, keep], h_prev[:, keep]
                surv = surv[keep]
                if logp_prev is not None:
                    logp_prev = logp_prev[:, keep]
                active = active[keep]
                if n_left == 0:
                    break
            else:  # test of compaction: rows keep looping but are never re-written
                done = done | stop
    res.logits = out
    return res


# ---------------------------------------------------------------------------- gate
class RowGate(nn.Module):
    def __init__(self, n_in: int = N_FEAT, hidden: int = 64, use_pred: bool = True, upfront: bool = False,
                 T: int = T_CAP):
        super().__init__()
        self.use_pred, self.upfront, self.T = use_pred, upfront, T
        self.register_buffer("mu", torch.zeros(n_in))
        self.register_buffer("sd", torch.ones(n_in))
        mask = torch.ones(n_in)
        if not use_pred:
            mask[PRED_SLICE] = 0
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, T if upfront else 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 0.0 if upfront else -1.5)

    def forward(self, f):
        return self.net(((f - self.mu) / self.sd) * self.mask)

    def hazard(self, f):
        return torch.sigmoid(self(f).squeeze(-1))

    def depth(self, f, q):
        cdf = torch.softmax(self(f), -1).cumsum(-1)
        return (cdf > q).float().argmax(-1) + 1

    def config(self):
        return dict(use_pred=self.use_pred, upfront=self.upfront, T=self.T)


class ThresholdGate(nn.Module):
    """Training-free per-row rule as a drop-in gate: stop at the first loop where the feature
    ``kind`` ("kl_prev": KL(p_t || p_{t-1}), from loop 2 on; "entropy") is below ``tau``.
    Matches ``threshold_stops`` used offline."""

    IDX = {"kl_prev": PROJ + 1 + 3, "entropy": PROJ + 1 + 0}
    OH0 = PROJ + 1 + N_PRED + 16  # one-hot slot of loop 1

    def __init__(self, kind: str, tau: float):
        super().__init__()
        self.kind, self.tau, self.use_pred, self.upfront = kind, tau, True, False

    def hazard(self, f):
        hit = f[:, self.IDX[self.kind]] < self.tau
        if self.kind == "kl_prev":
            hit = hit & (f[:, self.OH0] < 0.5)
        return hit.float()


def halting_dist(lam: torch.Tensor) -> torch.Tensor:
    """Hazards (N, T) -> exit distribution (N, T); leftover mass goes to the last loop."""
    one = torch.ones_like(lam[:, :1])
    surv_prev = torch.cat([one, torch.cumprod(1 - lam, 1)[:, :-1]], 1)
    p = lam * surv_prev
    return torch.cat([p[:, :-1], surv_prev[:, -1:]], 1)


def exit_probs(gate: RowGate, feats: torch.Tensor) -> torch.Tensor:
    """feats (N, T, F) -> exit distribution (N, T)."""
    if gate.upfront:
        return torch.softmax(gate(feats[:, 0]), -1)
    return halting_dist(gate.hazard(feats))


def stop_loop(gate: RowGate, feats: torch.Tensor, q: float) -> torch.Tensor:
    """Deterministic deployed rule (0-based loop index), identical to ``run_rows``."""
    p = exit_probs(gate, feats)
    cdf = p.cumsum(-1)
    cdf[:, -1] = 2.0
    return (cdf > q).float().argmax(-1)


def expected_loss(p, ce, beta):
    T = p.shape[1]
    loops = torch.arange(1, T + 1, device=p.device, dtype=p.dtype) / T
    return (p * ce).sum(1) + beta * (p * loops).sum(1)


# ---------------------------------------------------------------------------- data collection
def _encode_y(clf, y):
    cls = np.asarray(clf.classes_)
    idx = np.searchsorted(cls, y)
    ok = (idx < len(cls)) & (cls[np.minimum(idx, len(cls) - 1)] == y)
    return idx, ok


def collect_split(model, Xtr, ytr, Xte, yte, seed: int, max_rows: Optional[int] = 256, n_estimators: int = 4):
    """Per-loop ensemble CE / correctness / KL-to-final and per-row gate features for one table."""
    clf = LoopICLClassifier(model=model, n_estimators=n_estimators, random_state=seed, device="cuda")
    clf.fit(Xtr, ytr)
    yi, ok = _encode_y(clf, np.asarray(yte))
    rows = np.nonzero(ok)[0]
    if max_rows is not None and len(rows) > max_rows:
        rows = np.sort(np.random.default_rng(seed).choice(rows, max_rows, replace=False))
    if len(rows) == 0:
        return None
    Xq = Xte.iloc[rows] if hasattr(Xte, "iloc") else Xte[rows]
    side = {}

    def fn(Xtr_t, ytr_t, Xte_t):
        if side:
            raise RuntimeError("ensemble split over several batches; raise batch_size")
        cache = gated_prefill(model, Xtr_t, ytr_t, T_CAP)
        r = run_rows(model, Xte_t, cache, record=True)
        side["feats"] = torch.stack(r.per_loop_feats, 1).cpu()  # (M, T, F)
        side["cdf"] = np.asarray(cache.their_cdf, dtype=np.float32)
        side["n_train"] = cache.num_train
        return {t + 1: lg for t, lg in enumerate(r.per_loop_logits)}

    probs = ensemble_proba(clf, Xq, fn)
    P = np.stack([probs[t] for t in range(1, T_CAP + 1)], 1).astype(np.float64)  # (M, T, K)
    P = np.clip(P, 1e-7, 1)
    P /= P.sum(-1, keepdims=True)
    y = yi[rows]
    ce = -np.log(P[np.arange(len(rows)), :, y])  # (M, T)
    correct = (P.argmax(-1) == y[:, None])
    logP = np.log(P)
    klf = (P[:, -1:] * (logP[:, -1:] - logP)).sum(-1)  # KL(p_T || p_t)
    return dict(feats=side["feats"].numpy().astype(np.float16), ce=ce.astype(np.float32),
                correct=correct, klf=klf.astype(np.float32), cdf=side["cdf"], n_train=side["n_train"],
                n_classes=len(clf.classes_), probs=P.astype(np.float32))


class Store:
    """Append-only on-disk trajectory store (np.memmap, fixed row capacity)."""

    def __init__(self, d: Path, cap_rows: int, mode="w+"):
        d.mkdir(parents=True, exist_ok=True)
        self.d = d
        self.feats = np.lib.format.open_memmap(d / "feats.npy", mode, np.float16, (cap_rows, T_CAP, N_FEAT))
        self.ce = np.lib.format.open_memmap(d / "ce.npy", mode, np.float32, (cap_rows, T_CAP))
        self.correct = np.lib.format.open_memmap(d / "correct.npy", mode, np.bool_, (cap_rows, T_CAP))
        self.klf = np.lib.format.open_memmap(d / "klf.npy", mode, np.float32, (cap_rows, T_CAP))
        self.n = 0
        self.tables: List[dict] = []

    def add(self, r: dict, meta: dict):
        m = len(r["ce"])
        if self.n + m > len(self.ce):
            return False
        sl = slice(self.n, self.n + m)
        self.feats[sl], self.ce[sl], self.correct[sl], self.klf[sl] = r["feats"], r["ce"], r["correct"], r["klf"]
        self.tables.append(dict(start=self.n, n=m, cdf=r["cdf"].tolist(), n_train=r["n_train"],
                                n_classes=r["n_classes"], **meta))
        self.n += m
        return True

    def close(self):
        for a in (self.feats, self.ce, self.correct, self.klf):
            a.flush()
        (self.d / "tables.json").write_text(json.dumps(dict(n_rows=self.n, tables=self.tables)))


def load_store(d: Path):
    meta = json.loads((d / "tables.json").read_text())
    n = meta["n_rows"]
    ld = lambda k: np.load(d / f"{k}.npy", mmap_mode="r")[:n]  # noqa: E731
    tid = np.zeros(n, dtype=np.int64)
    for i, t in enumerate(meta["tables"]):
        tid[t["start"]:t["start"] + t["n"]] = i
    return dict(feats=ld("feats"), ce=ld("ce"), correct=ld("correct"), klf=ld("klf"), tid=tid,
                tables=meta["tables"])


def collect_prior(split: str, n_tables: int, seed: int, max_rows: int = 256, workers: int = 2):
    # The TabICL prior iterates over a Python set of strings (graph_lib/_dataset.py), whose order
    # follows the per-process string-hash seed; without a fixed PYTHONHASHSEED the tables differ
    # from run to run even with every RNG seeded.
    import os

    if os.environ.get("PYTHONHASHSEED") in (None, "", "random"):
        raise RuntimeError("set PYTHONHASHSEED (e.g. PYTHONHASHSEED=0) so the synthetic tables are reproducible")
    from tabicl.prior._genload import seed_worker

    from .prior import iter_tables, make_prior

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = load_ee()
    store = Store(OUT / split, n_tables * max_rows)
    ds = make_prior("cls", batch_size=8, min_seq_len=400, max_seq_len=2048, max_features=50)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=2,
                                         worker_init_fn=seed_worker, persistent_workers=True,
                                         generator=torch.Generator().manual_seed(seed))
    it = iter(loader)
    t0 = time.time()
    k = 0
    while k < n_tables:
        for X, y, ts in iter_tables(next(it)):
            if k >= n_tables:
                break
            X, y = X.float().numpy(), y.long().numpy()
            if len(np.unique(y[:ts])) < 2:
                continue
            r = collect_split(model, X[:ts], y[:ts], X[ts:], y[ts:], seed=k, max_rows=max_rows)
            if r is None:
                continue
            store.add(r, dict(table=k))
            k += 1
            if k % 50 == 0:
                el = time.time() - t0
                print(f"{split} {k}/{n_tables} rows {store.n} {el / k:.2f}s/table eta {el / k * (n_tables - k) / 60:.0f}m",
                      flush=True)
                store.close()
    store.close()
    print(f"done {split}: {k} tables, {store.n} rows, {(time.time() - t0) / 60:.1f} min", flush=True)


def collect_openml():
    from .data import OPENML_SMALL_CLS, load_openml, splits

    model = load_ee()
    store = Store(OUT / "openml", 66 * 5000)
    for did in OPENML_SMALL_CLS:
        X, y = load_openml(did)
        for si, (tr, te) in enumerate(splits(y, 3, max_train=2048)):
            r = collect_split(model, X.iloc[tr], y[tr], X.iloc[te], y[te], seed=si, max_rows=None)
            if not store.add(r, dict(did=int(did), split=si)):
                raise RuntimeError("openml store too small")
        print(did, "done", store.n, flush=True)
        store.close()
    store.close()


# ---------------------------------------------------------------------------- offline policies
def table_mean(v: np.ndarray, tid: np.ndarray) -> np.ndarray:
    """Per-table mean of a per-row quantity (tables weighted equally downstream)."""
    s = np.bincount(tid, weights=v)
    c = np.bincount(tid)
    return s[c > 0] / c[c > 0]


def evaluate_stops(S: dict, stop: np.ndarray) -> dict:
    """stop: (N,) 0-based loop per row -> table-averaged log-loss, acc, mean loops."""
    r = np.arange(len(stop))
    ce = np.asarray(S["ce"])[r, stop]
    acc = np.asarray(S["correct"])[r, stop].astype(np.float64)
    tid = S["tid"]
    return dict(logloss=table_mean(ce, tid).mean(), acc=table_mean(acc, tid).mean(),
                loops=table_mean(stop + 1.0, tid).mean())


def fixed_curve(S: dict) -> Dict[int, dict]:
    N = len(S["tid"])
    return {L: evaluate_stops(S, np.full(N, L - 1)) for L in range(1, T_CAP + 1)}


def interp_fixed(curve: Dict[int, dict], loops: float) -> float:
    xs = np.array(sorted(curve))
    ys = np.array([curve[L]["logloss"] for L in xs])
    return float(np.interp(loops, xs, ys))


def threshold_stops(score: np.ndarray, tau: float, below: bool = True, first_valid: int = 0) -> np.ndarray:
    """First loop t >= first_valid where score[:, t] < tau (or > tau); else the last loop."""
    hit = score < tau if below else score > tau
    hit[:, :first_valid] = False
    hit[:, -1] = True
    return hit.argmax(1)


def apply_tail(stop: np.ndarray, tid: np.ndarray, rho: float) -> np.ndarray:
    """Offline version of ``run_rows(tail=rho)``: per table, cut at the first loop after which no
    more than rho * n rows would still be looping."""
    if rho <= 0:
        return stop
    out = stop.copy()
    for t in np.unique(tid):
        i = tid == t
        n = i.sum()
        left = np.array([(stop[i] > k).sum() for k in range(T_CAP)])
        cut = np.nonzero(left <= rho * n)[0][0]
        out[i] = np.minimum(stop[i], cut)
    return out


def dataset_gate_stops(S: dict, q: float) -> np.ndarray:
    """LoopICL's own per-dataset rule, capped at T_CAP: every row of a table stops together."""
    td = np.array([next((i for i, c in enumerate(t["cdf"]) if c > q), T_CAP - 1) for t in S["tables"]])
    return td[S["tid"]]


def policy_table(S: dict, gates: Optional[Dict[str, RowGate]] = None, device="cuda") -> List[dict]:
    """Every policy family on one store; one row per (policy, knob)."""
    rows = []
    curve = fixed_curve(S)

    def add(policy, knob, stop):
        e = evaluate_stops(S, stop)
        rows.append(dict(policy=policy, knob=knob, **e, fixed_at_same_loops=interp_fixed(curve, e["loops"])))

    N = len(S["tid"])
    for L in range(1, T_CAP + 1):
        add("fixed", L, np.full(N, L - 1))
    for q in (0.3, 0.5, 0.7):
        add("dataset_gate", q, dataset_gate_stops(S, q))
    feats = np.asarray(S["feats"], dtype=np.float32)
    kl_prev = feats[:, :, PROJ + 1 + 3]
    ent = feats[:, :, PROJ + 1 + 0]
    for tau in (0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4):
        add("ceiling_kl_to_final", tau, threshold_stops(np.asarray(S["klf"]), tau))
        add("kl_prev", tau, threshold_stops(kl_prev, tau, first_valid=1))
    for tau in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        add("entropy", tau, threshold_stops(ent, tau))
    if gates:
        with torch.no_grad():
            for name, g in gates.items():
                g = g.to(device).eval()
                for q in (0.3, 0.5, 0.7):
                    st = []
                    for s in range(0, N, 65536):
                        f = torch.as_tensor(feats[s:s + 65536], device=device)
                        st.append(stop_loop(g, f, q).cpu().numpy())
                    add(name, q, np.concatenate(st))
    return rows


def headroom():
    out = ROOT / "results" / "loopicl" / "rowgate_headroom.csv"
    allrows = []
    for split in ("val", "openml"):
        d = OUT / split
        if not (d / "tables.json").exists():
            continue
        S = load_store(d)
        for r in policy_table(S):
            allrows.append(dict(data=split, **r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    print(f"wrote {out}")
    return allrows


# ---------------------------------------------------------------------------- training
def train_gate(S: dict, beta: float, use_pred: bool, upfront: bool, epochs: int = 30, lr: float = 2e-3,
               batch: int = 8192, device="cuda", seed: int = 0, val: Optional[dict] = None, log=None):
    torch.manual_seed(seed)
    feats = torch.as_tensor(np.asarray(S["feats"], dtype=np.float32))
    ce = torch.as_tensor(np.asarray(S["ce"]))
    tid = torch.as_tensor(S["tid"])
    w = 1.0 / torch.bincount(tid).float()[tid]  # tables weigh equally
    w = w / w.mean()
    g = RowGate(use_pred=use_pred, upfront=upfront)
    flat = feats.reshape(-1, N_FEAT)
    g.mu.copy_(flat.mean(0))
    g.sd.copy_(flat.std(0).clamp_min(1e-3))
    g = g.to(device)
    opt = torch.optim.Adam(g.parameters(), lr=lr)
    N = len(ce)
    best = (float("inf"), None, -1)
    for ep in range(epochs):
        g.train()
        perm = torch.randperm(N)
        tot = 0.0
        for s in range(0, N, batch):
            i = perm[s:s + batch]
            f, c, ww = feats[i].to(device), ce[i].to(device), w[i].to(device)
            loss = (expected_loss(exit_probs(g, f), c, beta) * ww).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(i)
        if val is not None:
            g.eval()
            v = val_objective(g, val, beta, device)
            if log:
                log(f"  ep {ep} train {tot / N:.4f} val_obj {v:.4f}")
            if v < best[0]:
                best = (v, {k: x.detach().clone() for k, x in g.state_dict().items()}, ep)
    if best[1] is not None:
        g.load_state_dict(best[1])
    g.eval()
    return g, best[2]


@torch.no_grad()
def val_objective(g: RowGate, S: dict, beta: float, device="cuda") -> float:
    """Deployed rule at q=0.5: table-averaged log-loss + beta * mean loops / T."""
    feats = np.asarray(S["feats"], dtype=np.float32)
    st = np.concatenate([stop_loop(g, torch.as_tensor(feats[s:s + 65536], device=device), 0.5).cpu().numpy()
                         for s in range(0, len(feats), 65536)])
    e = evaluate_stops(S, st)
    return e["logloss"] + beta * e["loops"] / T_CAP


def train_all(betas=(0.001, 0.003, 0.01, 0.03, 0.1)):
    tr, va = load_store(OUT / "train"), load_store(OUT / "val")
    gdir = OUT / "gates"
    gdir.mkdir(exist_ok=True)
    gates = {}
    logf = open(OUT / "train_log.txt", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    for upfront in (False, True):
        for use_pred in (True, False):
            for beta in betas:
                name = f"{'upfront' if upfront else 'seq'}_{'pred' if use_pred else 'nopred'}_b{beta}"
                t0 = time.time()
                log(f"train {name}")
                g, ep = train_gate(tr, beta, use_pred, upfront, val=va, log=log)
                torch.save(dict(state=g.state_dict(), config=g.config(), beta=beta, epoch=ep), gdir / f"{name}.pt")
                gates[name] = g
                log(f"  -> best epoch {ep}, {time.time() - t0:.0f}s")
    rows = []
    for split, S in (("val", va), ("train", tr)):
        for r in policy_table(S, gates):
            rows.append(dict(data=split, **r))
    out = ROOT / "results" / "loopicl" / "rowgate_prior.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"wrote {out}")


def load_gate(path: Path, device="cuda") -> RowGate:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    g = RowGate(**ck["config"])
    g.load_state_dict(ck["state"])
    return g.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "collect-openml", "headroom", "train"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-rows", type=int, default=256)
    a = ap.parse_args()
    if a.cmd == "collect":
        collect_prior(a.split, a.n, a.seed, a.max_rows)
    elif a.cmd == "collect-openml":
        collect_openml()
    elif a.cmd == "headroom":
        headroom()
    else:
        train_all()


if __name__ == "__main__":
    main()
