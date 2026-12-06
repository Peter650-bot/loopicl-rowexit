"""Per-row exit on cached LoopICL: exactness against the joint forward, compaction, and that the
offline policy simulation (used for training / selection) reproduces the deployed decisions."""

import pytest
import torch

from loopicl_rowexit.loopicl_rowgate import RowGate, gated_prefill, load_ee, run_rows, stop_loop
from conftest import DEVICE, random_table

ATOL = 1e-4


@pytest.fixture(scope="module")
def ee():
    return load_ee(DEVICE)


def _table(seed=1, n_classes=4):
    X, y, ts = random_table("cls", B=2, T=300, H=9, train_size=220, n_classes=n_classes, seed=seed)
    return X, y[:, :ts], ts


def _random_gate(use_pred=True, upfront=False, seed=0):
    torch.manual_seed(seed)
    g = RowGate(use_pred=use_pred, upfront=upfront)
    for m in g.net:
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, std=0.3)
            torch.nn.init.normal_(m.bias, std=0.3)
    return g.to(DEVICE).eval()


@torch.no_grad()
@pytest.mark.parametrize("L", [1, 3, 8])
def test_fixed_depth_equals_joint_forward(ee, L):
    X, y, ts = _table()
    ref = ee(X, y, single_eval_pos=ts, num_loops=L, exit_q=1.0)
    c8 = gated_prefill(ee, X[:, :ts], y, 8)
    forced = run_rows(ee, X[:, ts:], c8, depths=torch.full((X.shape[1] - ts,), L, device=DEVICE))
    assert (forced.logits - ref).abs().max() < ATOL
    cL = gated_prefill(ee, X[:, :ts], y, L)
    plain = run_rows(ee, X[:, ts:], cL)
    assert (plain.logits - ref).abs().max() < ATOL
    assert (plain.logits - ee.predict_cached(X[:, ts:], ee.prefill(X[:, :ts], y, num_loops=L))).abs().max() < ATOL


@torch.no_grad()
def test_random_per_row_depths(ee):
    X, y, ts = _table(seed=2)
    allL = ee(X, y, single_eval_pos=ts, num_loops=8, return_all_logits=True, exit_q=1.0)
    M = X.shape[1] - ts
    d = torch.randint(1, 9, (M,), generator=torch.Generator().manual_seed(0)).to(DEVICE)
    r = run_rows(ee, X[:, ts:], gated_prefill(ee, X[:, :ts], y, 8), depths=d)
    ref = torch.stack([allL[int(d[i]) - 1][:, i] for i in range(M)], 1)
    assert (r.logits - ref).abs().max() < ATOL
    assert torch.equal(r.exit_at, d)


@torch.no_grad()
def test_dataset_gate_mode_equals_their_early_exit(ee):
    X, y, ts = _table(seed=3)
    for q in (0.3, 0.5, 0.7):
        ref = ee(X, y, single_eval_pos=ts, exit_q=q)
        c = gated_prefill(ee, X[:, :ts], y, 16, q=q)
        r = run_rows(ee, X[:, ts:], c)
        assert (r.logits - ref).abs().max() < ATOL, q


@torch.no_grad()
@pytest.mark.parametrize("use_pred,upfront", [(True, False), (False, False), (True, True), (False, True)])
def test_compaction_and_offline_simulation(ee, use_pred, upfront):
    X, y, ts = _table(seed=4)
    c = gated_prefill(ee, X[:, :ts], y, 8)
    rec = run_rows(ee, X[:, ts:], c, record=True)
    feats = torch.stack(rec.per_loop_feats, 1)
    g = _random_gate(use_pred, upfront)
    flat = feats.reshape(-1, feats.shape[-1])
    g.mu.copy_(flat.mean(0))
    g.sd.copy_(flat.std(0).clamp_min(1e-3))
    on = run_rows(ee, X[:, ts:], c, gate=g, q=0.5)
    off = run_rows(ee, X[:, ts:], c, gate=g, q=0.5, compact=False)
    assert torch.equal(on.exit_at, off.exit_at)
    assert (on.logits - off.logits).abs().max() < ATOL
    assert on.exit_at.unique().numel() > 1, "gate should spread rows over several loops"
    # offline: recorded features -> same stop loop as the deployed path
    st = stop_loop(g, feats, 0.5) + 1
    assert torch.equal(st, on.exit_at)
    # and the per-row logits equal the recorded per-loop logits at each row's exit loop
    ref = torch.stack([rec.per_loop_logits[int(on.exit_at[i]) - 1][:, i] for i in range(len(st))], 1)
    assert (on.logits - ref).abs().max() < ATOL


@torch.no_grad()
@pytest.mark.parametrize("rho", [0.1, 0.3])
def test_tail_cut_offline_matches_deployed(ee, rho):
    import numpy as np

    from loopicl_rowexit.loopicl_rowgate import apply_tail

    X, y, ts = _table(seed=5)
    c = gated_prefill(ee, X[:, :ts], y, 8)
    rec = run_rows(ee, X[:, ts:], c, record=True)
    feats = torch.stack(rec.per_loop_feats, 1)
    g = _random_gate(False, False, seed=1)
    flat = feats.reshape(-1, feats.shape[-1])
    g.mu.copy_(flat.mean(0))
    g.sd.copy_(flat.std(0).clamp_min(1e-3))
    on = run_rows(ee, X[:, ts:], c, gate=g, q=0.5, tail=rho)
    off = run_rows(ee, X[:, ts:], c, gate=g, q=0.5, tail=rho, compact=False)
    st = stop_loop(g, feats, 0.5).cpu().numpy()
    cut = apply_tail(st, np.zeros(len(st), dtype=np.int64), rho) + 1
    assert np.array_equal(cut, on.exit_at.cpu().numpy())
    assert torch.equal(on.exit_at, off.exit_at)
    assert (on.logits - off.logits).abs().max() < ATOL
