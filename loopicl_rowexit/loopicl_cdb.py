"""Continuous depth batching (CDB) for cached LoopICL with a per-row loop gate.

Idea from looped-LM serving (Schwethelm et al., arXiv 2608.09444) carried over to a looped
tabular model: instead of looping a fixed batch until its slowest row stops, keep a pool of up
to ``slots`` query rows. Every step advances each row in the pool by one loop; rows that the
per-row gate stops leave the pool, and their slots are refilled with new query rows from the
queue. Rows in the pool are therefore at different loop depths.

Why this works for LoopICL: a query row only attends to train rows (cached per loop by
``gated_prefill``) and never to other query rows, so a row's trajectory does not depend on
which other rows share its step. The only depth-dependent parts of a loop are the within-column
block (cached inducing states of loop t), the ICL block (cached train K/V of loop t), the
optional loop FiLM, and the decoder (train embeddings of loop t). Those run once per depth group;
everything else (cross-column block, readout, layer norms) runs once on the whole pool.

Rows are admitted in cohorts appended at the end of the pool, all rows advance one loop per
step, and removal keeps order, so the pool is always sorted by depth (oldest first) and every
depth group is a contiguous slice: no gathers, one host sync per step.

    python bench/bench_loopicl_cdb.py
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .loopicl_ext import embed_test_rows
from .loopicl_rowgate import N_PRED, _proj


@dataclass
class CDBResult:
    logits: torch.Tensor  # (B, M, K)
    exit_at: torch.Tensor  # (M,) 1-based loop at which each row was decoded
    steps: int = 0  # pool steps run
    row_loops: int = 0  # sum over steps of pool size (= useful row-loops)
    pad_steps: int = 0  # steps run in "pad" mode
    admit_step: np.ndarray = None  # (M,) step at which each row entered the pool
    done_step: np.ndarray = None  # (M,) step after which each row left the pool
    step_end: List[float] = field(default_factory=list)  # host time (s, from start) at the end of each step

    @property
    def occupancy(self) -> float:
        return self.row_loops / max(self.steps, 1)

    def done_time(self) -> np.ndarray:
        """(M,) seconds from the start until each row's prediction was ready."""
        return np.asarray(self.step_end)[self.done_step]


def _per_group(fn, x: torch.Tensor, groups):
    """Apply fn(x_slice, t) per contiguous depth group along dim 1 and stitch the results."""
    if len(groups) == 1:
        return fn(x, groups[0][0])
    return torch.cat([fn(x[:, s:e], t) for t, s, e in groups], 1)


def _body(model, x_BRCE: torch.Tensor, x_BRD: torch.Tensor, within_fn, icl_fn):
    """One loop of ``LoopICL._axial_step_test_only`` with the two cache-reading block calls
    supplied by the caller (within_fn(w, x), icl_fn(k, x)); everything else is row-wise."""
    emb = model.axial_embedder
    B, S, C, E = x_BRCE.shape
    Cl = emb.num_cls_tokens
    D = Cl * E
    wi = ci = ii = 0
    for i in range(emb.num_axial_blocks):
        for _ in range(emb.num_within_per_round):
            x_BRCE = within_fn(wi, x_BRCE)
            wi += 1
        for _ in range(emb.num_cross_per_round):
            x_BRCE = emb.cross_col_blocks[ci](x_BRCE)
            ci += 1
        if model.use_oneway:
            xd = x_BRD.reshape(B * S, Cl, E)
            x_BRD = model.cls_cross_attn_blocks[i](xd, x_BRCE.flatten(0, 1)).view(B, S, D)
        else:
            cls = emb.cls_tokens.view(1, 1, Cl, E).expand(B, S, -1, -1)
            cls_out = emb.readout_blocks[i](cls.flatten(0, 1), x_BRCE.flatten(0, 1))
            x_BRD = x_BRD + emb.row_ln(cls_out.view(B, S, D))
        x_BRD = emb.pre_icl_lns[i](x_BRD)
        for _ in range(emb.num_icl_per_round):
            x_BRD = icl_fn(ii, x_BRD)
            ii += 1
    return x_BRCE, x_BRD


def _kb_hb(model):
    emb = model.axial_embedder
    return (emb.num_axial_blocks * emb.num_icl_per_round, emb.num_axial_blocks * emb.num_within_per_round)


def _fast_stacks(model, cache) -> dict:
    """Everything a query loop reads from the train side, precomputed once per cache and stacked
    over the loop index t:
      within_k/v[w]  (T, B*C, M_ind, H, d)  K/V of the cached inducing states (normally re-projected
                                             by the within-column block on every call)
      icl_k/v[k]     (T, B, N, H, d)        cached ICL K/V (already projected by prefill)
      dec_k/dec_v    (T, B*nc, N, H, d)     decoder keys of the loop-t train embeddings and the
                                             folded one-hot labels (normally rebuilt per decode)
    """
    from loopicl.models.loopicl.layers import ManyClassDecoder

    st = getattr(cache, "_cdb_stacks", None)
    if st is not None:
        return st
    emb = model.axial_embedder
    T = cache.num_loops
    kb, hb = _kb_hb(model)
    st = dict(within_k=[], within_v=[], icl_k=[], icl_v=[])
    for w in range(hb):
        cb = emb.within_col_blocks[w].cross_attn_block2
        at = cb.attn
        ks, vs = [], []
        for t in range(T):
            h = cb.layernorm_kv(cache.within_hiddens[t * hb + w])
            ks.append(at.k_projection(h).view(*h.shape[:2], -1, at.head_dim))
            vs.append(at.v_projection(h).view(*h.shape[:2], -1, at.head_dim))
        st["within_k"].append(torch.stack(ks))
        st["within_v"].append(torch.stack(vs))
    for k in range(kb):
        st["icl_k"].append(torch.stack([cache.icl_kvs[t * kb + k].key for t in range(T)]))
        st["icl_v"].append(torch.stack([cache.icl_kvs[t * kb + k].value for t in range(T)]))
    dec = model.many_class_decoder
    if type(dec) is not ManyClassDecoder:
        raise NotImplementedError(f"fast decode written for ManyClassDecoder, got {type(dec).__name__}")
    H, d = dec.num_heads, dec.head_dim
    K = dec.max_num_classes
    nc = math.ceil(K / d)
    oh = F.one_hot(cache.y_BN.long(), num_classes=K).float()
    B, N = oh.shape[:2]
    v = F.pad(oh.unsqueeze(2).expand(-1, -1, H, -1), (0, nc * d - K))
    v = v.reshape(B, N, H, nc, d).permute(0, 3, 1, 2, 4).reshape(B * nc, N, H, d).contiguous()
    dk = []
    for t in range(T):
        kk = dec.k_projection(cache.train_normed[t]).view(B, N, H, d)
        dk.append(kk.unsqueeze(1).expand(-1, nc, -1, -1, -1).reshape(B * nc, N, H, d))
    st["dec_k"] = torch.stack(dk)
    st["dec_v"] = v.unsqueeze(0).expand(T, -1, -1, -1, -1)
    st["nc"], st["K"] = nc, K
    cache._cdb_stacks = st
    return st


def _within_fast(blk, x_BRCE, k, v):
    """``InducedSelfAttentionBlock(x, cached_hidden=h)`` with the K/V of h precomputed."""
    from loopicl.models.loopicl.layers import _batched_scaled_dot_product_attention as sdpa

    B, R, C, E = x_BRCE.shape
    x = x_BRCE.transpose(1, 2).contiguous().reshape(B * C, R, E)
    cb = blk.cross_attn_block2
    at = cb.attn
    q = at.q_projection(cb.layernorm_q(x)).view(B * C, R, -1, at.head_dim)
    o = sdpa(q, k, v, softmax_scaling_layer=at.softmax_scaling_layer)
    x = x + at.out_projection(o.reshape(B * C, R, at.head_dim * at.num_heads))
    if cb.post_norm_attn is not None:
        x = cb.post_norm_attn(x)
    x = x + cb.mlp(cb.layernorm2(x))
    if cb.post_norm_mlp is not None:
        x = cb.post_norm_mlp(x)
    return x.reshape(B, C, R, E).transpose(1, 2).contiguous()


def _icl_fast(model, blk, x_BRD, k, v, num_train):
    from loopicl.models.loopicl.kv_cache import KVCacheEntry

    return blk(x_BRD, num_train, cached_kv=KVCacheEntry(key=k, value=v))[0]


def _decode_fast(model, st, x_BRD, k, v):
    """Same as ``loopicl_rowgate._decode`` (B, M, K) with decoder keys / folded labels precomputed."""
    from loopicl.models.loopicl.layers import _batched_scaled_dot_product_attention as sdpa

    dec = model.many_class_decoder
    nc, K = st["nc"], st["K"]
    B, M = x_BRD.shape[:2]
    H, d = dec.num_heads, dec.head_dim
    q = dec.q_projection(model.output_norm(x_BRD)).view(B, M, H, d)
    q = q.unsqueeze(1).expand(-1, nc, -1, -1, -1).reshape(B * nc, M, H, d)
    o = sdpa(q, k, v, softmax_scaling_layer=dec.softmax_scaling_layer)
    o = o.reshape(B, nc, M, H, d).permute(0, 2, 3, 1, 4).reshape(B, M, H, nc * d)[..., :K].mean(2)
    return torch.nan_to_num(torch.log(torch.clamp(o, min=1e-5) + 3e-5), nan=0.0)


def mixed_step(model, x_BRCE: torch.Tensor, x_BRD: torch.Tensor, cache, groups, decode: bool):
    """One loop for a pool whose rows sit at different depths, one block call per depth group
    ("group" mode; with one group this is a plain cached loop). Mirrors
    ``LoopICL._axial_step_test_only`` plus the loop FiLM before it. groups: list of
    (t, start, end), 0-based loop t for rows [start, end). Returns (x_BRCE, x_BRD, logits or None)."""
    emb = model.axial_embedder
    st = _fast_stacks(model, cache)
    if model.loop_film is not None:
        x_BRD = _per_group(lambda x, t: model._apply_film(x, t), x_BRD, groups)
    x_BRCE, x_BRD = _body(
        model, x_BRCE, x_BRD,
        lambda w, x: _per_group(lambda xs, t: _within_fast(
            emb.within_col_blocks[w], xs, st["within_k"][w][t], st["within_v"][w][t]), x, groups),
        lambda k, x: _per_group(lambda xs, t: _icl_fast(
            model, emb.icl_blocks[k], xs, st["icl_k"][k][t], st["icl_v"][k][t], cache.num_train), x, groups))
    logits = None
    if decode:
        logits = _per_group(lambda xs, t: _decode_fast(model, st, xs, st["dec_k"][t], st["dec_v"][t]), x_BRD, groups)
    return x_BRCE, x_BRD, logits


def decode_groups(model, cache, x_BRD, groups):
    st = _fast_stacks(model, cache)
    return _per_group(lambda xs, t: _decode_fast(model, st, xs, st["dec_k"][t], st["dec_v"][t]), x_BRD, groups)


def _sel(a: torch.Tensor, ts: List[int]) -> torch.Tensor:
    """a (T, B, ...) -> (len(ts) * B, ...) for ascending loops ts; a view when ts is a run."""
    if ts[-1] - ts[0] == len(ts) - 1:
        s = a[ts[0]:ts[-1] + 1]
    else:
        s = a[torch.tensor(ts, device=a.device)]
    return s.reshape(-1, *a.shape[2:])


def padded_step(model, x_BRCE: torch.Tensor, x_BRD: torch.Tensor, cache, groups, decode: bool):
    """One loop for a mixed-depth pool in a single call per block ("pad" mode): depth groups are
    padded to the largest group and stacked on the batch axis, (G * B, Smax, ...), next to the
    matching per-loop caches. Returns (x_BRCE, x_BRD, logits (B, S, K) or None) in pool order."""
    emb = model.axial_embedder
    B, S = x_BRD.shape[:2]
    dev = x_BRD.device
    gs = sorted(groups)  # ascending depth, so a run of loops is a view of the stacked caches
    G = len(gs)
    Smax = max(e - s for _, s, e in gs)
    idx = np.empty(G * Smax, dtype=np.int64)
    pos = np.empty(S, dtype=np.int64)
    for g, (t, s, e) in enumerate(gs):
        n = e - s
        idx[g * Smax:g * Smax + n] = np.arange(s, e)
        idx[g * Smax + n:(g + 1) * Smax] = s  # padding repeats a real row; its output is dropped
        pos[s:e] = g * Smax + np.arange(n)
    idx_t = torch.from_numpy(idx).to(dev)
    pos_t = torch.from_numpy(pos).to(dev)
    ts = [t for t, _, _ in gs]

    def to_pad(x):
        y = x[:, idx_t].view(B, G, Smax, *x.shape[2:]).transpose(0, 1)
        return y.reshape(G * B, Smax, *x.shape[2:])

    def from_pad(y):
        y = y.reshape(G, B, Smax, *y.shape[2:]).transpose(0, 1).reshape(B, G * Smax, *y.shape[2:])
        return y[:, pos_t]

    st = _fast_stacks(model, cache)
    xe, xd = to_pad(x_BRCE), to_pad(x_BRD)
    if model.loop_film is not None:
        xd = torch.cat([model._apply_film(xd[g * B:(g + 1) * B], t) for g, t in enumerate(ts)], 0)
    xe, xd = _body(
        model, xe, xd,
        lambda w, x: _within_fast(emb.within_col_blocks[w], x, _sel(st["within_k"][w], ts), _sel(st["within_v"][w], ts)),
        lambda k, x: _icl_fast(model, emb.icl_blocks[k], x, _sel(st["icl_k"][k], ts), _sel(st["icl_v"][k], ts),
                               cache.num_train))
    logits = None
    if decode:
        logits = from_pad(_decode_fast(model, st, xd, _sel(st["dec_k"], ts), _sel(st["dec_v"], ts)))
    return from_pad(xe), from_pad(xd), logits


# Cost model for mode="auto" (RTX 2080, LoopICL 1 block): an extra depth group costs about
# C_GROUP ms per loop whichever way it is run (one more pass over a different train cache), an
# extra padded row about C_ROW ms per loop.
C_GROUP, C_ROW = 1.5, 0.06


def choose_mode(groups, mode: str) -> str:
    if len(groups) == 1:
        return "group"
    if mode != "auto":
        return mode
    S = groups[-1][2]
    Smax = max(e - s for _, s, e in groups)
    waste = len(groups) * Smax - S
    return "pad" if waste * C_ROW < (len(groups) - 1) * C_GROUP else "group"


def mixed_features(model, cache, depth: torch.Tensor, h, h_prev, logits, logp_prev):
    """``row_features`` for a pool with per-row depth (0-based). Returns (features, logp)."""
    M = h.shape[1]
    C = cache.n_classes
    hf = h.float()
    proj = hf.mean(0) @ _proj(model)
    rel = ((hf - h_prev.float()).norm(dim=-1) / h_prev.float().norm(dim=-1).clamp_min(1e-6))
    rel = torch.log1p(rel).clamp(max=20.0).mean(0)
    logp = None
    if logits is not None:
        logp = torch.log_softmax(logits[..., :C].float(), -1)
        p = logp.exp()
        ent = -(p * logp).sum(-1) / np.log(max(C, 2))
        top = p.topk(min(2, C), -1).values
        maxp = top[..., 0]
        margin = top[..., 0] - top[..., 1] if C > 1 else torch.ones_like(maxp)
        kl = (p * (logp - logp_prev)).sum(-1) if logp_prev is not None else torch.zeros_like(maxp)
        kl = torch.where(depth[None] == 0, torch.zeros_like(kl), kl)  # first loop has no previous prediction
        pred = torch.stack([ent, maxp, margin, kl], -1).mean(0)
    else:
        pred = torch.zeros(M, N_PRED, device=h.device)
    glob = _glob_table(cache)[depth]
    return torch.cat([proj, rel[:, None], pred, glob], 1), logp


def _glob_table(cache) -> torch.Tensor:
    g = getattr(cache, "_glob_T", None)
    if g is None:
        g = cache._glob_T = torch.stack(cache.glob)
    return g


@torch.no_grad()
def run_cdb(model, X_test: torch.Tensor, cache, gate=None, q: float = 0.5, slots: int = 256,
            refill_min: Optional[int] = None, depths: Optional[torch.Tensor] = None,
            tail: float = 0.0, mode: str = "auto", refill: str = "continuous") -> CDBResult:
    """All of X_test (B, M, C) is queued at time 0 and drained through a pool of ``slots`` rows.

    gate None and depths None: every row runs ``cache.num_loops`` loops.
    depths (M,): row i stops at loop depths[i] (tests).
    refill_min: new rows are admitted only when at least this many slots are free (or the pool
    is empty); larger values mean fewer, bigger cohorts (fewer depth groups per step).
    mode: "group" (one block call per depth group), "pad" (one call per block on depth groups
    padded to equal size) or "auto" (per step, whichever ``choose_mode`` predicts is cheaper).
    refill: "continuous" (CDB: freed slots are refilled as soon as ``refill_min`` are free) or
    "static" (the baseline: a new batch of ``slots`` rows enters only once the pool is empty, so a
    batch runs until its last row stops; same step code, so the comparison isolates the policy).
    tail: stop all remaining rows once no more than ``tail * n`` are left, where n is ``slots``
    (continuous: only in the final drain; stragglers otherwise share steps with new rows) or the
    size of the current batch (static, as ``run_rows(tail=...)``).
    """
    if refill not in ("continuous", "static"):
        raise ValueError(refill)
    if gate is not None and getattr(gate, "upfront", False):
        raise NotImplementedError("CDB supports sequential gates only")
    B, M = X_test.shape[:2]
    T = cache.num_loops
    dev = X_test.device
    refill_min = max(1, slots // 16) if refill_min is None else refill_min
    use_gate = gate is not None and depths is None
    need_pred = use_gate and gate.use_pred

    res = CDBResult(None, torch.full((M,), T, dtype=torch.long, device=dev))
    res.admit_step = np.zeros(M, dtype=np.int64)
    res.done_step = np.zeros(M, dtype=np.int64)
    out = None
    x_BRCE = x_BRD = h_prev = logp_prev = None
    rid = torch.empty(0, dtype=torch.long, device=dev)
    surv = torch.empty(0, device=dev)
    cohorts: List[List[int]] = []  # [depth, count], oldest (deepest) first
    nxt = 0
    batch_n = slots
    t0 = time.perf_counter()
    step = 0
    while nxt < M or cohorts:
        n_pool = sum(c for _, c in cohorts)
        free = slots - n_pool
        if nxt < M and (n_pool == 0 or (refill == "continuous" and free >= refill_min)):
            k = min(free, M - nxt)
            batch_n = k
            a, b = embed_test_rows(model, X_test[:, nxt:nxt + k], cache)
            new = torch.arange(nxt, nxt + k, device=dev)
            res.admit_step[nxt:nxt + k] = step
            if x_BRCE is None or n_pool == 0:
                x_BRCE, x_BRD, h_prev, rid = a, b, b, new
                surv = torch.ones(k, device=dev)
                logp_prev = None
            else:
                x_BRCE, x_BRD, h_prev = torch.cat([x_BRCE, a], 1), torch.cat([x_BRD, b], 1), torch.cat([h_prev, b], 1)
                rid = torch.cat([rid, new])
                surv = torch.cat([surv, torch.ones(k, device=dev)])
                if logp_prev is not None:
                    logp_prev = torch.cat([logp_prev, logp_prev.new_zeros(B, k, logp_prev.shape[-1])], 1)
            cohorts.append([0, k])
            nxt += k
        groups, s = [], 0
        for t, c in cohorts:
            groups.append((t, s, s + c))
            s += c
        depth = torch.cat([torch.full((c,), t, dtype=torch.long, device=dev) for t, c in cohorts])

        if choose_mode(groups, mode) == "pad":
            res.pad_steps += 1
            x_BRCE, x_BRD, logits = padded_step(model, x_BRCE, x_BRD, cache, groups, need_pred)
        else:
            x_BRCE, x_BRD, logits = mixed_step(model, x_BRCE, x_BRD, cache, groups, need_pred)
        last = depth == T - 1
        if depths is not None:
            stop = depths[rid] == depth + 1
        elif use_gate:
            f, logp = mixed_features(model, cache, depth, x_BRD, h_prev, logits, logp_prev)
            logp_prev = logp
            surv = surv * (1.0 - gate.hazard(f))
            stop = (1.0 - surv) > q
        else:
            stop = torch.zeros_like(last)
        stop = stop | last
        stop_h = stop.cpu().numpy()  # the one host sync per step
        n_left = int((~stop_h).sum())
        cut = tail * (batch_n if refill == "static" else slots)
        if use_gate and tail > 0 and (refill == "static" or nxt >= M) and 0 < n_left <= cut:
            stop_h[:] = True
            stop = torch.ones_like(stop)
            n_left = 0
        res.steps += 1
        res.row_loops += len(stop_h)
        res.step_end.append(time.perf_counter() - t0)
        h_prev = x_BRD
        if n_left < len(stop_h):
            idx = torch.from_numpy(np.nonzero(stop_h)[0]).to(dev)
            if logits is not None:
                lg = logits[:, idx]
            else:
                lg = decode_groups(model, cache, x_BRD[:, idx], _sub_groups(groups, stop_h))
            if out is None:
                out = lg.new_zeros(B, M, lg.shape[-1])
            r = rid[idx]
            out[:, r] = lg
            res.exit_at[r] = depth[idx] + 1
            res.done_step[r.cpu().numpy()] = step
            keep_h = np.nonzero(~stop_h)[0]
            keep = torch.from_numpy(keep_h).to(dev)
            x_BRCE, x_BRD, h_prev, rid, surv = x_BRCE[:, keep], x_BRD[:, keep], h_prev[:, keep], rid[keep], surv[keep]
            if logp_prev is not None:
                logp_prev = logp_prev[:, keep]
            new_c, s = [], 0
            for t, c in cohorts:
                c2 = int((~stop_h[s:s + c]).sum())
                s += c
                if c2:
                    new_c.append([t, c2])
            cohorts = new_c
        for c in cohorts:
            c[0] += 1
        step += 1
    res.logits = out
    return res


@torch.no_grad()
def run_bucketed(model, X_test: torch.Tensor, cache, gate=None, q: float = 0.5, slots: int = 256,
                 depths: Optional[torch.Tensor] = None, min_fill: Optional[int] = None) -> CDBResult:
    """Depth-bucketed batching: every step runs ONE depth on up to ``slots`` rows.

    Rows still looping after loop t wait in bucket t+1 (new rows enter bucket 0). Each step runs
    the deepest bucket that holds at least ``min_fill`` rows (default ``slots``); if none does,
    a fresh batch is admitted from the queue; once the queue is empty, partial buckets are
    drained deepest first. Like CDB, stragglers no longer hold a batch open (they are pooled with
    stragglers of other batches); unlike CDB, a step never mixes depths, so all its rows share one
    pass over the loop-t train cache, as in a plain batch.
    """
    if gate is not None and getattr(gate, "upfront", False):
        raise NotImplementedError("sequential gates only")
    B, M = X_test.shape[:2]
    T = cache.num_loops
    dev = X_test.device
    min_fill = slots if min_fill is None else min_fill
    use_gate = gate is not None and depths is None
    need_pred = use_gate and gate.use_pred
    res = CDBResult(None, torch.full((M,), T, dtype=torch.long, device=dev))
    res.admit_step = np.zeros(M, dtype=np.int64)
    res.done_step = np.zeros(M, dtype=np.int64)
    out = None
    keys = ("xe", "xd", "hp", "lp", "surv", "rid")
    buckets: List[Optional[dict]] = [None] * T  # bucket t: rows about to run loop t (0-based)

    def put(t, part):
        if buckets[t] is None:
            buckets[t] = part
        else:
            b = buckets[t]
            for k in keys:
                if b[k] is not None:
                    b[k] = torch.cat([b[k], part[k]], 1 if k in ("xe", "xd", "hp", "lp") else 0)

    def size(t):
        return 0 if buckets[t] is None else len(buckets[t]["rid"])

    def take(t, n):
        b = buckets[t]
        if n >= len(b["rid"]):
            buckets[t] = None
            return b
        dim = lambda k: 1 if k in ("xe", "xd", "hp", "lp") else 0  # noqa: E731
        head = {k: (None if b[k] is None else b[k].narrow(dim(k), 0, n)) for k in keys}
        buckets[t] = {k: (None if b[k] is None else b[k].narrow(dim(k), n, b[k].shape[dim(k)] - n)) for k in keys}
        return head

    nxt = 0
    t0 = time.perf_counter()
    step = 0
    while True:
        full = [t for t in range(T) if size(t) >= min_fill]
        if full:
            t = full[-1]
        elif nxt < M:
            k = min(slots, M - nxt)
            a, b = embed_test_rows(model, X_test[:, nxt:nxt + k], cache)
            res.admit_step[nxt:nxt + k] = step
            put(0, dict(xe=a, xd=b, hp=b, lp=None, surv=torch.ones(k, device=dev),
                        rid=torch.arange(nxt, nxt + k, device=dev)))
            nxt += k
            t = 0
        else:
            ne = [t for t in range(T) if size(t) > 0]
            if not ne:
                break
            t = ne[-1]
        cur = take(t, slots)
        n = len(cur["rid"])
        xe, xd, logits = mixed_step(model, cur["xe"], cur["xd"], cache, [(t, 0, n)], need_pred)
        depth = torch.full((n,), t, dtype=torch.long, device=dev)
        lp, surv = cur["lp"], cur["surv"]
        if depths is not None:
            stop = depths[cur["rid"]] == t + 1
        elif use_gate:
            f, lp = mixed_features(model, cache, depth, xd, cur["hp"], logits, lp)
            surv = surv * (1.0 - gate.hazard(f))
            stop = (1.0 - surv) > q
        else:
            stop = torch.zeros(n, dtype=torch.bool, device=dev)
        if t == T - 1:
            stop = torch.ones_like(stop)
        stop_h = stop.cpu().numpy()  # the one host sync per step
        res.steps += 1
        res.row_loops += n
        res.step_end.append(time.perf_counter() - t0)
        if stop_h.any():
            idx = torch.from_numpy(np.nonzero(stop_h)[0]).to(dev)
            lg = logits[:, idx] if logits is not None else decode_groups(model, cache, xd[:, idx], [(t, 0, len(idx))])
            if out is None:
                out = lg.new_zeros(B, M, lg.shape[-1])
            r = cur["rid"][idx]
            out[:, r] = lg
            res.exit_at[r] = t + 1
            res.done_step[r.cpu().numpy()] = step
        if not stop_h.all():
            keep = torch.from_numpy(np.nonzero(~stop_h)[0]).to(dev)
            put(t + 1, dict(xe=xe[:, keep], xd=xd[:, keep], hp=xd[:, keep],
                            lp=None if lp is None else lp[:, keep], surv=surv[keep], rid=cur["rid"][keep]))
        step += 1
    res.logits = out
    return res


def _sub_groups(groups, mask: np.ndarray):
    """Depth groups of the rows selected by mask (kept contiguous, order preserved)."""
    out, s = [], 0
    for t, a, b in groups:
        c = int(mask[a:b].sum())
        if c:
            out.append((t, s, s + c))
            s += c
    return out


@torch.no_grad()
def run_static(model, X_test: torch.Tensor, cache, batch: int, **kw):
    """Baseline: split the queue into fixed batches of ``batch`` rows and run ``run_rows`` on each
    (finished rows are dropped from their batch, but a batch ends only when its last row stops).
    Returns (logits, exit_at, done_time per row in seconds from start)."""
    from .loopicl_rowgate import run_rows

    M = X_test.shape[1]
    t0 = time.perf_counter()
    lgs, ex, dt = [], [], np.zeros(M)
    for s in range(0, M, batch):
        r = run_rows(model, X_test[:, s:s + batch], cache, **kw)
        lgs.append(r.logits)
        ex.append(r.exit_at)
        torch.cuda.synchronize()
        dt[s:s + batch] = time.perf_counter() - t0
    return torch.cat(lgs, 1), torch.cat(ex), dt
