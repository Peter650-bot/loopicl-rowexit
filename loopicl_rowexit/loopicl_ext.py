"""Helpers around the released LoopICL (Balef & Eggensperger, arXiv 2609.36108).

LoopICL ships a per-loop train cache: ``prefill(num_loops=L)`` stores, for every loop, the
inducing hidden states of the within-column blocks and the K/V of the ICL blocks for the
training rows, and ``predict_cached`` loops the query rows against slice t of that cache.
This module adds:
  * ``embed_test_rows``: the query-row preprocessing of ``predict_cached`` (used by the per-row paths);
  * ``predict_cached_multi``: query-only loops with logits at every requested depth;
  * ``ensemble_proba``: ``LoopICLClassifier``'s ensemble with a pluggable model call;
  * ``openml_depth``: the depth curve on 22 OpenML datasets (full joint forward, L = 1..24).

The upstream code (``external/loopicl``, commit 4f762f5) is used unmodified via ``sys.path``.

    python -m loopicl_rowexit.loopicl_ext --out results/loopicl/openml_depth.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Sequence

import numpy as np
import torch

from .paths import LOOPICL_SRC, ROOT

from loopicl.interface.classifier import LoopICLClassifier, _softmax  # noqa: E402
from loopicl.models.loopicl.model import LoopICL  # noqa: E402

LOOPICL_COMMIT = "4f762f5"
DEFAULT_WEIGHTS = LOOPICL_SRC / "loopicl" / "weights" / "loopicl-cls-stage2-step-30000.ckpt"


# ---------------------------------------------------------------------------- model
def load_loopicl(device: str = "cuda", weights: Path = DEFAULT_WEIGHTS) -> LoopICL:
    model = LoopICLClassifier._load_checkpoint(str(weights), device)
    if model.use_loop_residual_scaling:
        raise RuntimeError("residual scaling makes the trajectory depend on L; prefix sharing is invalid")
    return model.eval()


def full_multi(model: LoopICL, X: torch.Tensor, y_train: torch.Tensor, n_train: int,
               depths: Sequence[int]) -> Dict[int, torch.Tensor]:
    """Full joint forward (train + test rows every loop), test logits at every depth."""
    L = max(depths)
    logits = model(X, y_train, single_eval_pos=n_train, num_loops=L, return_all_logits=True)
    return {d: logits[d - 1] for d in depths}


def embed_test_rows(model: LoopICL, X_test: torch.Tensor, cache):
    """Test-row preprocessing and initial embedding against a train cache, exactly as
    ``LoopICL.predict_cached`` does before its loop. Returns (x_BRCE, x_BRD)."""
    from loopicl.models.loopicl.model import _INFINITY_INDICATOR, _NAN_INDICATOR, _NEG_INF_INDICATOR

    B, M, C = X_test.shape
    x_RBC_test = X_test.transpose(0, 1)
    nan_ind = None
    if model.use_nan_indicators:
        nan_ind = (
            torch.isnan(x_RBC_test) * _NAN_INDICATOR
            + torch.isposinf(x_RBC_test) * _INFINITY_INDICATOR
            + torch.isneginf(x_RBC_test) * _NEG_INF_INDICATOR
        ).to(x_RBC_test.dtype).transpose(0, 1)
    finite = torch.isfinite(x_RBC_test)
    x_RBC_test = torch.where(finite, x_RBC_test, cache.feature_means.unsqueeze(0).expand(M, -1, -1))
    x_BRC_test = model.standard_scaler.transform(x_RBC_test, cache.scaler_params).transpose(0, 1)

    x_BRCE = model.x_embed(model._group_features(x_BRC_test, nan_ind))
    if cache.log_hist_cond is not None:
        x_BRCE = x_BRCE + cache.log_hist_cond.unsqueeze(1)
    if cache.disc_hist_cond is not None:
        x_BRCE = x_BRCE + cache.disc_hist_cond.unsqueeze(1)
    if model.use_fourier_ood:
        x_BRCE = x_BRCE + model.fourier_quantile_encoder(x_BRC_test, cache.x_sorted_BCN, cache.num_train)

    E = x_BRCE.shape[-1]
    Cl = model.axial_embedder.num_cls_tokens
    return x_BRCE, model._init_x_brd(B, M, x_BRCE, Cl, E)


@torch.no_grad()
def predict_cached_multi(model: LoopICL, X_test: torch.Tensor, cache, depths: Sequence[int]) -> Dict[int, torch.Tensor]:
    """Test-only loops over a train cache of ``cache.num_loops`` loops, logits at every depth.

    Mirrors ``LoopICL.predict_cached`` (same preprocessing and per-loop step); test loop t reads
    cache slice t. With max(depths) == cache.num_loops this is exactly ``predict_cached``.
    """
    model.eval()
    x_BRCE, x_BRD = embed_test_rows(model, X_test, cache)
    emb = model.axial_embedder
    hb = emb.num_axial_blocks * emb.num_within_per_round
    kb = emb.num_axial_blocks * emb.num_icl_per_round
    R_train = cache.num_loops
    if max(depths) > R_train:
        raise ValueError("query depth beyond the cached train depth")

    out: Dict[int, torch.Tensor] = {}
    want = set(int(d) for d in depths)
    for loop_i in range(max(want)):
        if model.loop_film is not None:
            x_BRD = model._apply_film(x_BRD, loop_i)
        s = loop_i
        x_BRCE, x_BRD = model._axial_step_test_only(
            x_BRCE, x_BRD,
            within_hiddens=cache.within_hiddens[s * hb:(s + 1) * hb],
            icl_kvs=cache.icl_kvs[s * kb:(s + 1) * kb],
            num_train=cache.num_train,
        )
        if loop_i + 1 in want:
            logits = model.many_class_decoder(cache.x_BRD_train_normed, model.output_norm(x_BRD), cache.y_BN)
            out[loop_i + 1] = torch.nan_to_num(logits.transpose(0, 1), nan=0.0)
    return out


def cached_multi(model: LoopICL, X_train: torch.Tensor, y_train: torch.Tensor, X_test: torch.Tensor,
                 R_train: int, depths: Sequence[int]) -> Dict[int, torch.Tensor]:
    cache = model.prefill(X_train, y_train, num_loops=R_train)
    return predict_cached_multi(model, X_test, cache, depths)


# ---------------------------------------------------------------------------- ensembling
LogitsFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Dict[int, torch.Tensor]]


def make_logits_fn(model: LoopICL, mode: str, depths: Sequence[int]) -> LogitsFn:
    """mode: "full" (joint forward, every depth from one pass) or "sym" (their cache: prefill L,
    query loops L, once per depth)."""
    depths = sorted(set(int(d) for d in depths))

    def fn(Xtr, ytr, Xte):
        if mode == "full":
            return full_multi(model, torch.cat([Xtr, Xte], 1), ytr, Xtr.shape[1], depths)
        if mode == "sym":
            return {d: cached_multi(model, Xtr, ytr, Xte, d, [d])[d] for d in depths}
        raise ValueError(mode)

    return fn


def ensemble_proba(clf: LoopICLClassifier, X, logits_fn: LogitsFn) -> Dict[int, np.ndarray]:
    """``LoopICLClassifier._predict_proba_impl`` (non-mixed-radix branch, no cache_context) with a
    pluggable model call, returning probabilities at every depth the call returns."""
    if getattr(clf, "_mr_bases", None) is not None:
        raise NotImplementedError("mixed-radix (> max_classes) path not supported")
    if clf.cache_context:
        raise ValueError("cache_context=True changes the ensemble (no fingerprint feature); keep it off")
    X_enc = clf.X_encoder_.transform(X)
    n_test = X_enc.shape[0]
    n_train = clf.ensemble_generator_.effective_n_train_
    use_prob_avg = clf.n_classes_ == 2 or clf.multiclass_strategy == "prob_avg"
    all_X, all_y, all_sh = [], [], []
    for norm_method, (X_ens, y_ens) in clf.ensemble_generator_.transform(X_enc).items():
        shuffles = clf.ensemble_generator_.class_shuffles_[norm_method]
        for i in range(X_ens.shape[0]):
            all_X.append(X_ens[i])
            all_y.append(y_ens[i])
            all_sh.append(np.asarray(shuffles[i], dtype=np.intp))
    n_est = len(all_X)
    bs = clf.batch_size or n_est
    device = clf._resolve_device()
    acc: Dict[int, np.ndarray] = {}
    with torch.no_grad():
        for s in range(0, n_est, bs):
            e = min(s + bs, n_est)
            Xtr = torch.as_tensor(np.stack([x[:n_train] for x in all_X[s:e]]).astype(np.float32), device=device)
            Xte = torch.as_tensor(np.stack([x[n_train:] for x in all_X[s:e]]).astype(np.float32), device=device)
            ytr = torch.as_tensor(np.stack(all_y[s:e]).astype(np.float32), device=device)
            for d, lg in logits_fn(Xtr, ytr, Xte).items():
                lg = lg.float().cpu().numpy()
                a = acc.setdefault(d, np.zeros((n_test, clf.n_classes_), dtype=np.float32))
                for i in range(e - s):
                    out = lg[i][..., all_sh[s + i]]
                    a += _softmax(out, temperature=clf.softmax_temperature) if use_prob_avg else out
    res = {}
    for d, a in acc.items():
        a = a / n_est
        if not use_prob_avg:
            a = _softmax(a, temperature=clf.softmax_temperature)
        a = a.astype(np.float64)
        res[d] = (a / a.sum(1, keepdims=True)).astype(np.float32)
    return res


# ---------------------------------------------------------------------------- OpenML depth curve
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24]


@torch.no_grad()
def openml_depth(out_csv: Path, depths: Sequence[int] = DEPTHS, dids: Optional[Iterable[int]] = None,
                 n_splits: int = 3, n_estimators: int = 4, max_train: int = 2048, device: str = "cuda",
                 weights: Path = DEFAULT_WEIGHTS):
    """Released LoopICL, full joint forward, log-loss at every depth (tag ``loopicl_full``)."""
    from .data import OPENML_NAMES, OPENML_SMALL_CLS, load_openml, metrics, splits

    model = load_loopicl(device, weights)
    tag = "loopicl_full"
    dids = list(dids or OPENML_SMALL_CLS)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    f = open(out_csv, "w", newline="")
    w = csv.writer(f)
    w.writerow(["tag", "did", "name", "split", "n_train", "n_test", "n_features", "n_classes", "R",
                "acc", "logloss", "auc", "sec"])
    for did in dids:
        X, y = load_openml(did)
        for si, (tr, te) in enumerate(splits(y, n_splits, max_train=max_train)):
            clf = LoopICLClassifier(model=model, n_estimators=n_estimators, random_state=si, device=device)
            clf.fit(X.iloc[tr], y[tr])
            torch.cuda.synchronize()
            t0 = time.time()
            probas = ensemble_proba(clf, X.iloc[te], make_logits_fn(model, "full", depths))
            torch.cuda.synchronize()
            sec = time.time() - t0
            for R in sorted(probas):
                full = np.zeros((len(te), int(y.max()) + 1))
                full[:, clf.classes_] = probas[R]
                m = metrics(full, y[te])
                w.writerow([tag, did, OPENML_NAMES.get(did, ""), si, len(tr), len(te), X.shape[1],
                            len(np.unique(y)), R, f"{m['acc']:.5f}", f"{m['logloss']:.5f}",
                            f"{m['auc']:.5f}", f"{sec:.2f}"])
            f.flush()
        print(f"[loopicl] {did} {OPENML_NAMES.get(did, '')} done", flush=True)
    f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/loopicl/openml_depth.csv")
    ap.add_argument("--depths", nargs="+", type=int, default=DEPTHS)
    ap.add_argument("--n-estimators", type=int, default=4)
    ap.add_argument("--dids", nargs="*", type=int, default=None)
    a = ap.parse_args()
    openml_depth(ROOT / a.out, a.depths, dids=a.dids, n_estimators=a.n_estimators)


if __name__ == "__main__":
    main()
