# Per-row early exit for cached LoopICL

LoopICL ([arXiv 2609.36108](https://arxiv.org/abs/2609.36108)) is a 3.26M-parameter tabular in-context learner that re-runs one block in a loop; more loops make it more accurate (up to 8). This repository makes those loops cheaper at prediction time, in three steps:

1. **Gate-aware cached prefill.** The labelled (train) rows loop once and every loop's keys/values are cached. LoopICL's own dataset-level early-exit gate runs inside that prefill, so the cache stops exactly where LoopICL's own forward pass would stop.
2. **Per-row exit.** Query rows only attend to the cached train rows, never to each other, so each query row can stop at its own loop. Two stop rules:
   - a learned **MLP gate** (about 10K parameters, PonderNet-style objective, trained on synthetic tables with the backbone frozen);
   - a training-free **KL rule**: stop once KL(p_t ‖ p_{t−1}) < 0.003.
3. **Depth buckets.** A scheduler for small batches: rows still looping after loop t wait in bucket t+1, and every step runs one depth on a full batch, so stragglers no longer hold a batch open.

On 22 OpenML datasets (66 splits), per-row exit matches LoopICL's own early exit with **35 % fewer query loops** (3.5 vs 5.4) and beats fixed depth at equal loops (−0.003 log-loss). Cached and with per-row exit, LoopICL serves query rows **2.2× faster than fixed 8 loops** at about the same log-loss. Depth buckets add **1.28–1.41×** at batches of ≤ 64 rows.

The full write-up (method, setup, every table) is [`docs/APPROACH_AND_EXPERIMENTS.md`](docs/APPROACH_AND_EXPERIMENTS.md).

## Setup

Needs Linux, an NVIDIA GPU with a CUDA 12.8-capable driver, Python 3.12, git and about 4 GB of disk.

```bash
scripts/setup.sh
```

The script:
- clones the two upstream repositories at pinned commits into `external/`, and checks the LoopICL weights against `scripts/weights.sha256`:
  - [LoopICL](https://github.com/amirbalef/loopicl) @ `4f762f5`: model code and released weights, used unmodified;
  - [TabICL](https://github.com/soda-inria/tabicl) @ `d83091b`: the synthetic prior, only needed to regenerate the gate's training data;
- builds `.venv` with the exact package versions in `requirements.txt` (torch 2.11.0 for CUDA 12.8), using `uv` if available.

OpenML datasets are downloaded on first use into `data_cache/`.

## Quick start

```bash
.venv/bin/python examples/quickstart.py
```

This fits LoopICL on one OpenML dataset, caches the train rows once, and predicts the query rows with fixed 8 loops, the learned gate and the KL rule, in plain batches and in depth buckets.

The pieces, in `loopicl_rowexit/`:

| What | Where |
|---|---|
| Gate-aware cached prefill (stores K/V, inducing states and train embeddings for every loop) | `loopicl_rowgate.gated_prefill` |
| Per-row exit in a plain batch, with compaction and the optional tail cut | `loopicl_rowgate.run_rows` |
| Learned MLP gate; its features, training objective and training loop | `loopicl_rowgate.RowGate`, `row_features`, `expected_loss`, `train_gate` |
| Training-free KL rule (drop-in gate) | `loopicl_rowgate.ThresholdGate("kl_prev", 0.003)` |
| Depth buckets | `loopicl_cdb.run_bucketed` |
| Plain batches and continuous depth batching (CDB) on the same step code, for comparison | `loopicl_cdb.run_cdb` |
| Trained gates (all 20 of the grid; the main one is `seq_pred_b0.01`) | `runs/loopicl_rowgate/gates/*.pt` |

## Reproducing the results

Every CSV behind the write-up ships in `results/loopicl/`. This command prints every table of the write-up from them:

```bash
.venv/bin/python -m loopicl_rowexit.tables
```

To regenerate the CSVs, run `scripts/reproduce.sh`. With no arguments it runs the tests and every experiment, using the shipped gates:

```bash
scripts/reproduce.sh                                            # tests, then every experiment (~2 h on an RTX 2080)
scripts/reproduce.sh gate-data-download gate-train rowgate      # rebuild the shipped gates exactly, then re-evaluate them
git diff --stat results/ runs/                                  # what changed
```

The gates can be rebuilt in two ways:
- **Exactly** (`gate-data-download gate-train`): downloads the trajectories the shipped gates were trained on (release `v1.0`, 467 MB; `gh` must be logged in while the repository is private) and retrains all 20 gates. Training is deterministic: it gives the shipped weights bit for bit.
- **From new synthetic tables** (`gate-data gate-train`): regenerates the trajectories with the TabICL prior. The shipped trajectories cannot be regenerated bit for bit: they were collected before `PYTHONHASHSEED` was pinned, and the prior's output depends on it. With the pin (now set by `reproduce.sh` and required by the collector), new collections are deterministic, but they are different tables, so the gates come out different.

| Stage | Write-up section | Script | Output in `results/loopicl/` |
|---|---|---|---|
| `tests` | exactness | `pytest tests` | |
| `depth` | 3.1 looping helps | `python -m loopicl_rowexit.loopicl_ext` | `openml_depth.csv` |
| `ee-cache` | 3.2 gate-aware cache | `bench/eval_loopicl_ee_cache.py` | `early_exit_cache.csv` |
| `gate-data-download` | shipped gate training data, headroom | `gh release download` + `loopicl_rowgate headroom` | `runs/loopicl_rowgate/{openml,val,train}/`, `rowgate_headroom.csv` |
| `gate-data` | new gate training data, headroom | `python -m loopicl_rowexit.loopicl_rowgate collect … / headroom` | `runs/loopicl_rowgate/{openml,val,train}/`, `rowgate_headroom.csv` |
| `gate-train` | gate selection on held-out synthetic tables | `python -m loopicl_rowexit.loopicl_rowgate train` | `runs/loopicl_rowgate/gates/`, `rowgate_prior.csv` |
| `rowgate` | 3.3 per-row gate | `bench/eval_loopicl_rowgate.py` + `report_rowgate` | `rowgate.csv`, `rowgate_summary.csv`, `rowgate_pareto.png` |
| `sched` | 3.4 scheduling | `bench/bench_loopicl_cdb.py` + `report_cdb` | `cdb.csv` |
| `batchsize` | 3.5 batch-size sweep | `bench/bench_loopicl_batchsize.py` + `report_batchsize` | `batchsize.csv`, `batchsize_summary.csv`, `batchsize.png` |
| `ctxloop` | which loop's context a query row reads | `bench/eval_loopicl_ctxloop.py` | `ctxloop.csv` |
| `figures` | schematic figures | `plot_variants_schema`, `plot_schemas_detail` | `variants_*.{png,pdf,drawio}` |
| `tables` | all of section 3 | `python -m loopicl_rowexit.tables` | printed |

Two other scripts are not part of the default run: `bench/bench_loopicl_rowgate_batch.py` (query cost per batch size, `rowgate_batch.csv`) and `bench/bench_mixed_step.py` (cost of a mixed-depth step, `mixed_step.csv`). `bench/eval_loopicl_ee.py` re-runs LoopICL's own early exit against fixed depth (`early_exit.csv`).

**What to expect when re-running.**
- *Accuracy* (log-loss, accuracy, exit loops) depends only on the code, the weights, the data splits and the seeds, all of which are fixed.
- *Gate training* is seeded (training seed 0; train tables seed 11, validation tables seed 22, with `PYTHONHASHSEED=0`) and deterministic on a given set of trajectories.
- *Timings* (ms, rows/s) are from one RTX 2080 (8 GB). On other GPUs the absolute numbers change; the comparisons between methods are what the write-up relies on.

**Reproduction check** (fresh clone of this repository, `scripts/setup.sh`, then `scripts/reproduce.sh`, same RTX 2080):

| What | Result |
|---|---|
| Tests | 48 passed |
| `openml_depth.csv`, `early_exit_cache.csv`, `ctxloop.csv`, `rowgate.csv` (shipped gates) | identical to the shipped files in every accuracy column (log-loss, accuracy, AUC, exit and query loops: max difference 0.0) |
| OpenML trajectories (`collect-openml`) | bit-identical |
| Gates retrained from the release trajectories | bit-identical to the shipped gates (all 20 files) |
| `cdb.csv`, `batchsize.csv` | identical per-row decisions (loops, bucket fill, exit-loop agreement, out-of-memory cases); speed-ups within ±0.05× of the shipped ones; absolute rows/s 3–11 % higher in the re-run |
| Gates trained on *new* synthetic tables (an independent re-collection) | same conclusions: main gate 0.3391 log-loss at 3.49 query loops (shipped 0.3395 at 3.51), −0.0036 [−0.0060, −0.0017] vs fixed depth at equal loops. With these gates the learned gate's edge over the KL rule is significant (−0.0013 [−0.0023, −0.0002]); with the shipped gates it is not. |

## Layout

```
loopicl_rowexit/   method code (cache, per-row gate, schedulers), reports, figures, tables
bench/             experiment scripts, one per CSV
tests/             exactness tests against LoopICL's own forward pass
examples/          quickstart
results/loopicl/   every result CSV and figure of the write-up
runs/loopicl_rowgate/gates/   trained gates (+ train_log.txt)
scripts/           setup.sh, reproduce.sh, checksums of the weights and the trajectories
docs/              APPROACH_AND_EXPERIMENTS.md
```

## Upstream code

LoopICL and TabICL are cloned at pinned commits by `scripts/setup.sh` and are not redistributed here; their licences apply to them. The CDB baseline follows the idea of arXiv 2608.09444 (looped-LM serving).
