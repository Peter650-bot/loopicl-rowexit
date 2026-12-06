"""Continuous depth batching on cached LoopICL: a row's prediction and exit loop must not depend on
which other rows share its pool steps, so CDB must match ``run_rows`` row by row."""

import pytest
import torch

from loopicl_rowexit.loopicl_cdb import run_bucketed, run_cdb
from loopicl_rowexit.loopicl_rowgate import OUT, ThresholdGate, gated_prefill, load_ee, load_gate, run_rows
from conftest import DEVICE, random_table

ATOL = 1e-4


@pytest.fixture(scope="module")
def ee():
    return load_ee(DEVICE)


@pytest.fixture(scope="module")
def setup(ee):
    X, y, ts = random_table("cls", B=2, T=420, H=9, train_size=220, n_classes=4, seed=3)
    cache = gated_prefill(ee, X[:, :ts], y[:, :ts], 8)
    return X[:, ts:], cache


def _gate(name):
    if name.startswith("kl"):
        return ThresholdGate("kl_prev", float(name[2:]))
    p = OUT / "gates" / f"{name}.pt"
    if not p.exists():
        pytest.skip(f"trained gate {p} not found")
    return load_gate(p, DEVICE)


@torch.no_grad()
@pytest.mark.parametrize("mode", ["group", "pad", "auto"])
@pytest.mark.parametrize("slots,refill_min", [(16, 1), (37, 5), (64, 64), (1000, 1)])
def test_forced_depths_match_run_rows(ee, setup, slots, refill_min, mode):
    Xq, cache = setup
    M = Xq.shape[1]
    d = torch.randint(1, 9, (M,), generator=torch.Generator().manual_seed(0)).to(DEVICE)
    ref = run_rows(ee, Xq, cache, depths=d)
    r = run_cdb(ee, Xq, cache, depths=d, slots=slots, refill_min=refill_min, mode=mode)
    assert torch.equal(r.exit_at, d)
    assert (r.logits - ref.logits).abs().max() < ATOL
    assert r.row_loops == int(d.sum())
    assert max(r.row_loops / r.steps, 0) <= slots


@torch.no_grad()
@pytest.mark.parametrize("mode", ["group", "pad"])
@pytest.mark.parametrize("gate", ["seq_pred_b0.01", "seq_nopred_b0.01", "kl0.003"])
def test_gate_matches_run_rows(ee, setup, gate, mode):
    Xq, cache = setup
    g = _gate(gate)
    ref = run_rows(ee, Xq, cache, gate=g, tail=0.0)
    r = run_cdb(ee, Xq, cache, gate=g, slots=24, refill_min=3, mode=mode)
    assert 1 < ref.exit_at.float().mean() < 8, "gate should give a spread of depths"
    agree = (r.exit_at == ref.exit_at).float().mean().item()
    assert agree > 0.99
    same = r.exit_at == ref.exit_at
    assert (r.logits[:, same] - ref.logits[:, same]).abs().max() < ATOL


@torch.no_grad()
def test_no_gate_runs_all_loops(ee, setup):
    Xq, cache = setup
    ref = run_rows(ee, Xq, cache)
    r = run_cdb(ee, Xq, cache, slots=50)
    assert bool((r.exit_at == 8).all())
    assert (r.logits - ref.logits).abs().max() < ATOL


@torch.no_grad()
def test_mixed_depths_in_one_step(ee, setup):
    """With small refill cohorts the pool really holds several depths at once."""
    Xq, cache = setup
    M = Xq.shape[1]
    d = torch.randint(1, 9, (M,), generator=torch.Generator().manual_seed(1)).to(DEVICE)
    r = run_cdb(ee, Xq, cache, depths=d, slots=40, refill_min=5)
    admits = sorted(set(r.admit_step.tolist()))
    assert len(admits) > 2 * M // 40  # refilled far more often than static batches would start
    assert r.occupancy > 30  # the pool stays mostly full


@torch.no_grad()
def test_pad_mode_used_and_non_contiguous_depths(ee, setup):
    """Pad mode runs, including steps whose depths are not a run of loops (indexed cache copy)."""
    Xq, cache = setup
    M = Xq.shape[1]
    d = torch.where(torch.arange(M, device=DEVICE) % 2 == 0, 1, 8)  # leaves gaps between cohorts
    ref = run_rows(ee, Xq, cache, depths=d)
    r = run_cdb(ee, Xq, cache, depths=d, slots=30, refill_min=7, mode="pad")
    assert r.pad_steps > 0
    assert (r.logits - ref.logits).abs().max() < ATOL


@torch.no_grad()
@pytest.mark.parametrize("tail", [0.0, 0.1])
def test_static_refill_equals_run_rows_batches(ee, setup, tail):
    """refill="static" is the plain-batch baseline: same as run_rows on consecutive batches."""
    Xq, cache = setup
    g = _gate("seq_pred_b0.01")
    S = 48
    r = run_cdb(ee, Xq, cache, gate=g, slots=S, refill="static", tail=tail)
    for s in range(0, Xq.shape[1], S):
        ref = run_rows(ee, Xq[:, s:s + S], cache, gate=g, tail=tail)
        assert torch.equal(r.exit_at[s:s + S], ref.exit_at)
        assert (r.logits[:, s:s + S] - ref.logits).abs().max() < ATOL
    assert r.pad_steps == 0


@torch.no_grad()
@pytest.mark.parametrize("slots,min_fill", [(16, None), (40, 20), (1000, None)])
def test_bucketed_forced_depths(ee, setup, slots, min_fill):
    Xq, cache = setup
    M = Xq.shape[1]
    d = torch.randint(1, 9, (M,), generator=torch.Generator().manual_seed(2)).to(DEVICE)
    ref = run_rows(ee, Xq, cache, depths=d)
    r = run_bucketed(ee, Xq, cache, depths=d, slots=slots, min_fill=min_fill)
    assert torch.equal(r.exit_at, d)
    assert (r.logits - ref.logits).abs().max() < ATOL
    assert r.row_loops == int(d.sum())


@torch.no_grad()
@pytest.mark.parametrize("gate", ["seq_pred_b0.01", "seq_nopred_b0.01", "kl0.003"])
def test_bucketed_gate_matches_run_rows(ee, setup, gate):
    Xq, cache = setup
    g = _gate(gate)
    ref = run_rows(ee, Xq, cache, gate=g, tail=0.0)
    r = run_bucketed(ee, Xq, cache, gate=g, slots=24)
    agree = (r.exit_at == ref.exit_at).float().mean().item()
    assert agree > 0.99
    same = r.exit_at == ref.exit_at
    assert (r.logits[:, same] - ref.logits[:, same]).abs().max() < ATOL
