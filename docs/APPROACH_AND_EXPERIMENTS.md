# Faster Looped In-Context Learning for Tables: Per-Row Exits on a Cached LoopICL

Every number below is printed by `python -m loopicl_rowexit.tables` from the CSVs in `results/loopicl/`; `scripts/reproduce.sh` regenerates those CSVs.

**Summary.**
- LoopICL is a small tabular model that re-runs one block in a loop, and more loops make it more accurate.
- We let **each query row stop looping on its own**, against a cache of the labelled rows. This matches LoopICL's own early-exit accuracy with **35 % fewer query loops**.
- A new **depth-bucket scheduler** recovers the time that small batches waste.
- With both, cached LoopICL serves query rows up to **2.2× faster than fixed 8 loops**, at about the same log-loss.

---

## 1 Approach

### 1.1 Background: LoopICL
LoopICL (arXiv 2609.36108) is a 3.26M-parameter axial transformer. It applies one shared block L times ("loops").
- **Train rows** (labelled, in context) and **query rows** (to predict) are processed together.
- Query rows attend only to train rows, never to each other.
- Labels are re-injected at every loop.

Two things ship with the released code:
- **Per-loop cache.** `prefill()` loops the train rows once and stores each loop's keys/values. Query rows then loop against that cache.
- **Dataset-level early-exit gate.** A 19.5K-parameter gate on a separate checkpoint, with a backbone byte-identical to the released model. It reads only train rows and picks **one** depth for the whole dataset (threshold q = 0.5).
  - Its cached path ignores the gate and always runs all 16 loops.

### 1.2 Gate-aware cached prefill
We run LoopICL's gate inside `prefill()` on the train rows. The train rows stop exactly where the full forward pass would stop, and the query rows then loop that many times against the cache.
- We also store the normalised train embeddings **at every loop**, so a query row that exits at loop t is decoded against the loop-t train rows.

### 1.3 Per-row loop gate (main method)
Query rows never see each other, so each one can leave the batch at its own loop while the rest keep looping on the same cache. The results are identical to running each row alone (checked by tests).

**Gate.** An MLP of about 10K parameters, applied to each query row after each loop t. Its inputs are averaged over the 4 ensemble members:
- the row's state: a fixed random projection, plus log(1 + its relative change);
- its prediction: entropy, max-probability, margin, and KL(p_t ‖ p_{t−1}). The variant without these features ("nopred") is nearly as good;
- context: LoopICL's train-row summary and its change, a one-hot of t, log n_train, and the number of classes.

**Training objective** (PonderNet-style). The gate's per-loop stop probabilities λ_t give each row a distribution over its exit loop:
- p_t = λ_t ∏_{s<t}(1−λ_s), with any leftover probability placed on the cap T = 8.
- Loss: **L = Σ_t p_t · CE_t + β · Σ_t p_t · t/T**, where β is the price per loop.
- At inference a row stops at the median of this distribution. This removes the mismatch between how LoopICL's own gate is trained and how its stop rule is applied.

**Data.** The backbone is frozen. The gate is trained on loop trajectories from synthetic tables (the TabICL prior generator; 400–2,048 rows; 2,400 training tables, 435K rows). Variants are selected on 300 held-out synthetic tables, and OpenML is used only for the final test.

**Deployment modes.**
- **A:** train rows loop to the dataset gate's depth.
- **B:** train rows loop 8 times.
- In both, query rows exit per row.
- **Tail cut (t0.1):** once ≤ 10 % of a batch is still looping, those rows stop.

### 1.4 Training-free rule
As a baseline that needs no training, a row stops once **KL(p_t ‖ p_{t−1}) < τ**, i.e. when its prediction has stopped changing.

### 1.5 Depth-bucket scheduling (new)
With per-row exits, a plain batch loops until its slowest row stops, and small batches are latency-bound. Depth buckets fix this:
- A row that is still active after loop t waits in bucket t+1.
- Each step runs **one depth** on S rows: the deepest full bucket, or else a fresh batch from the queue.
- Because every step is a single depth, it reads only one shared train cache.

We contrast this with continuous depth batching (CDB, arXiv 2608.09444, built for looped LMs). CDB mixes depths in one step and refills slots as soon as they free up.

---

## 2 Experimental setup

| | |
|---|---|
| Model | Released LoopICL / early-exit checkpoint (same backbone), fp32, 4 ensemble members, backbone frozen |
| Accuracy benchmark | 22 small OpenML classification datasets × 3 splits (66 splits), ≤ 2,048 train rows |
| Speed benchmark | 5 OpenML datasets (40982, 23, 1462, 1494, 31), 800–1,552 train rows, a queue of query rows (test rows resampled) |
| Metrics | log-loss (primary), accuracy, ms, rows/s, average query loops |
| Statistics | 95 % paired-bootstrap CIs; geometric means over datasets for speed |
| Hardware | 1× RTX 2080 (8 GB) |
| Exactness | `tests/` (cache, per-row exit, schedulers); see the README |

The exactness tests check that the following match their reference paths exactly:
- fixed-depth and random per-row depths vs the joint forward pass;
- the gate-aware cache vs LoopICL's early-exit forward;
- compaction on vs off;
- offline gate decisions vs deployed ones;
- the scheduler's exit loops vs plain batches (agreement 1.000).

---

## 3 Results

### 3.1 Looping helps LoopICL (OpenML log-loss, full loops)

| L | 1 | 2 | 4 | 6 (default) | **8** | 12 | 16 | 24 |
|---|---|---|---|---|---|---|---|---|
| log-loss | 0.3850 | 0.3638 | 0.3438 | 0.3399 | **0.3385** | 0.3390 | 0.3403 | 0.3459 |

- L = 8 beats the default L = 6: −0.0013 [−0.0021, −0.0006].
- Gains stop after 8 loops, which is also the backbone's training limit. We therefore cap depth at 8.

### 3.2 Gate-aware cache is exact

On all 66 splits the cached version gives the same exit loop and the same predictions up to fp32 rounding (max |Δp| = 1.9·10⁻⁶).
- One fit+predict call costs the same as without the cache (259 vs 252 ms).
- The query-row half alone takes **45 ms, 5.6× cheaper**. That is the per-batch cost once the train rows are cached ("fit once, predict many").

### 3.3 Per-row gate (OpenML, 66 splits)

| Method | Query loops | Query cost (ms) | Log-loss | Δ vs LoopICL gate (cached) | Δ vs fixed depth at same loops |
|---|---|---|---|---|---|
| Fixed L = 8, cached | 8 | 64.2 | 0.3385 | −0.0010 [−0.0018, −0.0004] | — |
| LoopICL dataset gate q=0.5, cached | 5.41 | 46.1 | 0.3396 | — | −0.0001 [−0.0004, 0.0000] |
| **Per-row gate (β=0.01), mode B, t0.1** | **3.51** | **39.3** | **0.3395** | −0.0000 [−0.0008, +0.0007] | **−0.0030 [−0.0050, −0.0014]** |
| Per-row gate (β=0.01), mode B, no tail | 3.55 | 43.2 | 0.3391 | −0.0005 [−0.0013, +0.0003] | −0.0034 [−0.0053, −0.0018] |
| Per-row gate (β=0.03), mode B, t0.1 | 2.60 | 29.6 | 0.3422 | +0.0027 [+0.0010, +0.0045] | −0.0047 [−0.0075, −0.0022] |
| Per-row gate (β=0.01), mode A, t0.1 | 3.45 | 37.7 | 0.3401 | +0.0005 [0.0000, +0.0011] | −0.0028 [−0.0046, −0.0013] |
| Training-free KL < 0.003, t0.1 | 3.33 | 36.4 | 0.3401 | +0.0006 [−0.0005, +0.0017] | −0.0023 [−0.0043, −0.0006] |

**Findings.**
- **Per-row stopping beats fixed depth** at equal average loops (−0.003 log-loss; the CI excludes 0).
- It **matches LoopICL's gate with 35 % fewer query loops** (3.5 vs 5.4).
- The learned gate beats the training-free KL rule only slightly, and not significantly: −0.0007 [−0.0015, +0.0001] at matched loops.
- The label-free ceiling (a row stops when it is within KL 0.001 of its loop-8 prediction) reaches L = 8 log-loss at 2.8 loops. That leaves some room for a better gate.

### 3.4 Scheduling per-row exits (5 datasets, 2,048-row queue)

Speed-up over plain batches using the same gate:

| Batch S | Gate | CDB | **Depth buckets** | Buckets vs all rows at 8 loops |
|---|---|---|---|---|
| 16 | learned | 0.93× | **1.32×** | 1.48× |
| 32 | learned | 0.87× | **1.31×** | 1.47× |
| 64 | learned | 0.82× | **1.28×** | 1.59× |
| 32 | KL rule | 0.91× | **1.41×** | 1.70× |
| 256 | KL rule | 0.99× | 1.08× | 1.99× |
| 1,024 | KL rule | 0.98× | 1.00× | 2.10× |

**Findings.**
- **CDB is slower for tabular ICL at every size.** All query rows share one train cache per loop, so a step that mixes G depths reads G caches. For example, one step over 32 rows spread across 8 depths costs 2.1× a step over 32 rows at one depth (7.2 vs 3.4 ms with the depth groups padded into one call, as CDB does here; 4.6× with one call per depth; `bench/bench_mixed_step.py`).
- **Depth buckets give 1.28–1.41× at small batches (S ≤ 64)**, at the better no-tail log-loss. At S ≥ 256 they tie plain batches.

### 3.5 Batch-size sweep (5 datasets, 8,192 query rows, rows/s, geometric mean)

| S | Fixed 8 + cache | Dataset gate, no cache | Dataset gate + cache | Per-row gate + cache | **KL rule + cache** | KL rule + buckets |
|---|---|---|---|---|---|---|
| 32 | 1,233 | 113 | 1,711 | 1,440 | 1,660 | **2,080** |
| 128 | 2,733 | 412 | 3,707 | 4,232 | 4,915 | **5,331** |
| 512 | 3,117 | 1,302 | 4,328 | 5,747 | **6,623** | 6,625 |
| 2,048 | 3,239 | 2,783 | 4,585 | 6,282 | **7,089** | 6,958 |

**Findings.**
- **The cache gives 11–18× at 32 rows and 1.2–2.6× at 2,048.**
- **Per-row stopping is fastest at every batch size ≥ 128.** The KL rule is **2.2× faster than fixed 8 loops** at 2,048 rows.
- **A linear cost model fits per-batch time almost exactly** (R² ≈ 1.00 for S ≥ 256): time = fixed cost + cost per row × S.
  - Cached variants are within 1–3 % of their speed ceiling by 2,048 rows.
  - Only the no-cache variant keeps improving: it re-runs the train rows on every call, a fixed cost of about 280 ms per call in the same fit.
- **Practical setting** on an 8 GB GPU: about 1,024 rows per batch. Every cached variant then reaches ≥ 97 % of its peak speed, at about 1.3 GB of extra memory (1.25 MB per query row; 1.8–2.1 GB with buckets). At 256 rows the per-row variants reach 83–88 %.

---

## 4 Negative results (brief)

| Idea | Outcome |
|---|---|
| **Per-row stopping in a one-shot call** | Not faster (mode A: 254 vs 255 ms). Train-row loops are about 75 % of the time, and they cannot stop per row because every query row reads them. |
| **CDB scheduling** | 0.82–0.99× (see §3.4). |

Two further negative results come from the parent project; their code is **not** in this repository:

| Idea | Outcome |
|---|---|
| **Asymmetric depth** (train rows ≤ 2 loops, query rows L loops) | 3–8.5× faster, but it destroys the accuracy that looping buys (zero-shot, L=8: 0.9255 vs 0.3385). Two fine-tuning recipes recover at most one loop's worth, at one loop's cost. |
| **In-loop pseudo-labels** (unlabelled rows join the context with their current soft predictions, refreshed every loop) | Accuracy is unchanged at every label count. Log-loss is worse with few labels (+0.104 [+0.023, +0.182] at 32 labels) and neutral with many, at 2.1× the time. The rerun baseline (arXiv 2506.15329) does not help either. |
