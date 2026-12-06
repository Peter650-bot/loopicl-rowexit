"""LoopICL: the cached path vs the full joint forward, query-row independence, and ensembling."""

import numpy as np
import pytest
import torch

from loopicl_rowexit.loopicl_ext import (
    cached_multi,
    ensemble_proba,
    full_multi,
    load_loopicl,
    make_logits_fn,
)
from conftest import DEVICE, random_table

ATOL = 1e-4  # logits; fp32, TF32 off (conftest)


@pytest.fixture(scope="module")
def loopicl():
    return load_loopicl(DEVICE)


def _table(seed=1, n_classes=4):
    X, y, ts = random_table("cls", B=2, T=300, H=9, train_size=220, n_classes=n_classes, seed=seed)
    return X, y[:, :ts], ts


@torch.no_grad()
def test_prefix_sharing(loopicl):
    """Per-loop logits from one L=6 pass equal separate forwards at num_loops=L."""
    X, y, ts = _table()
    multi = full_multi(loopicl, X, y, ts, [1, 3, 6])
    for L in (1, 3, 6):
        single = loopicl(X, y, single_eval_pos=ts, num_loops=L)
        assert (multi[L] - single).abs().max() < ATOL, L


@torch.no_grad()
@pytest.mark.parametrize("L", [1, 2, 4, 6])
def test_their_cache_equals_full(loopicl, L):
    X, y, ts = _table()
    full = full_multi(loopicl, X, y, ts, [L])[L]
    cache = loopicl.prefill(X[:, :ts], y, num_loops=L)
    theirs = loopicl.predict_cached(X[:, ts:], cache)
    ours = cached_multi(loopicl, X[:, :ts], y, X[:, ts:], R_train=L, depths=[L])[L]
    assert (theirs - full).abs().max() < ATOL, (theirs - full).abs().max()
    assert (ours - theirs).abs().max() < 1e-6


@torch.no_grad()
def test_test_rows_independent(loopicl):
    """Permuting or dropping other test rows leaves each test row's logits unchanged."""
    X, y, ts = _table(seed=2)
    base = full_multi(loopicl, X, y, ts, [6])[6]
    perm = torch.randperm(X.shape[1] - ts, generator=torch.Generator().manual_seed(0)).to(X.device)
    Xp = torch.cat([X[:, :ts], X[:, ts:][:, perm]], 1)
    assert (full_multi(loopicl, Xp, y, ts, [6])[6] - base[:, perm]).abs().max() < ATOL
    keep = 17
    Xs = X[:, : ts + keep]
    assert (full_multi(loopicl, Xs, y, ts, [6])[6] - base[:, :keep]).abs().max() < ATOL


@torch.no_grad()
def test_cache_exact_float64_real_data():
    """On real (discrete-valued) data fp32 cached and full differ by ~0.04 in logits: summation
    order in the scaler moves values ~2e-5 and LoopICL's soft log-histogram amplifies that.
    In float64 the two paths agree, so the cache itself is exact."""
    from loopicl_rowexit.data import load_openml, splits
    from loopicl.interface.classifier import LoopICLClassifier

    m = load_loopicl(DEVICE).double()
    X, y = load_openml(1494)  # qsar-biodeg
    tr, te = next(splits(y, 1))
    clf = LoopICLClassifier(model=m, n_estimators=2, random_state=0, device=DEVICE)
    clf.fit(X.iloc[tr], y[tr])
    cap = {}

    def grab(Xtr, ytr, Xte):
        cap.update(Xtr=Xtr.double(), ytr=ytr.double(), Xte=Xte.double())
        return {}

    ensemble_proba(clf, X.iloc[te], grab)
    Xtr, ytr, Xte = cap["Xtr"], cap["ytr"], cap["Xte"]
    for L in (1, 6):
        full = full_multi(m, torch.cat([Xtr, Xte], 1), ytr, Xtr.shape[1], [L])[L]
        cached = cached_multi(m, Xtr, ytr, Xte, L, [L])[L]
        assert (cached - full).abs().max() < 1e-8, (L, (cached - full).abs().max())


def test_ensemble_matches_classifier(loopicl):
    """The re-implemented ensembling reproduces LoopICLClassifier.predict_proba exactly."""
    from loopicl.interface.classifier import LoopICLClassifier

    rng = np.random.default_rng(0)
    for n_classes in (2, 3):
        X = rng.normal(size=(260, 7)).astype(np.float32)
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int) + (n_classes == 3) * (X[:, 2] > 1)
        clf = LoopICLClassifier(model=loopicl, n_estimators=4, random_state=0, device=DEVICE)
        clf.fit(X[:200], y[:200])
        for L in (2, 6):
            ref = clf.predict_proba(X[200:], num_loops=L)
            for mode in ("full", "sym"):
                ours = ensemble_proba(clf, X[200:], make_logits_fn(loopicl, mode, [L]))[L]
                assert np.abs(ours - ref).max() < 1e-4, (n_classes, L, mode, np.abs(ours - ref).max())

