#!/usr/bin/env bash
# Re-run every experiment behind docs/APPROACH_AND_EXPERIMENTS.md. Outputs overwrite results/loopicl/
# (compare with `git diff --stat results/`), then `python -m loopicl_rowexit.tables` prints the tables.
#
#   scripts/reproduce.sh                 # all stages except gate re-training (uses the shipped gates)
#   scripts/reproduce.sh gate-data gate-train rowgate tables   # chosen stages, in this order
#
# Stages (wall-clock on one RTX 2080 8 GB):
#   tests       exactness tests                                         ~5 min
#   depth       3.1  depth curve, released LoopICL, L = 1..24            ~25 min -> openml_depth.csv
#   ee-cache    3.2  LoopICL's gate with/without the per-loop cache      ~15 min -> early_exit_cache.csv
#   gate-data-download  the exact trajectories the shipped gates were trained on   ~5 min
#               (GitHub release asset, 467 MB)                                    -> runs/loopicl_rowgate/{openml,val,train}
#   gate-data   new trajectories: OpenML, 300 val + 2,400 train prior tables ~35 min -> runs/loopicl_rowgate/{openml,val,train}
#               + label-free headroom check                                       -> rowgate_headroom.csv
#   gate-train  20 gates (2 kinds x 2 feature sets x 5 betas), selection  ~10 min -> runs/loopicl_rowgate/gates/*.pt, rowgate_prior.csv
#               (overwrites the shipped gates)
#   rowgate     3.3  per-row gate / KL rule vs fixed depth and LoopICL's gate ~45 min -> rowgate.csv, rowgate_summary.csv
#   sched       3.4  plain batches vs CDB vs depth buckets               ~30 min -> cdb.csv
#   batchsize   3.5  batch-size sweep of every variant                   ~1.5 h  -> batchsize.csv, batchsize_summary.csv
#   ctxloop     which loop's context a query row reads                  ~15 min -> ctxloop.csv
#   figures     schematic figures (CPU; also checks the schedule simulator against the scheduler code)
#   tables      print every table of the write-up from results/loopicl/
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0  # the synthetic prior iterates over a set of strings (see collect_prior)
PY=${PY:-.venv/bin/python}
mkdir -p runs
stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(tests depth ee-cache rowgate sched batchsize ctxloop figures tables)

TRAJ=loopicl_rowgate_trajectories.tar.zst
run() { echo "== $(date +%T) $*"; "$@"; }
for s in "${stages[@]}"; do
  case $s in
    tests)      run $PY -m pytest -q tests ;;
    depth)      run $PY -m loopicl_rowexit.loopicl_ext --out results/loopicl/openml_depth.csv ;;
    ee-cache)   run $PY bench/eval_loopicl_ee_cache.py ;;
    gate-data-download)
                mkdir -p runs/loopicl_rowgate
                run gh release download v1.0 --repo "${REPO:-Peter650-bot/loopicl-rowexit}" --pattern "$TRAJ" --dir runs --clobber
                (cd runs && sha256sum -c ../scripts/trajectories.sha256)
                run tar --zstd -xf "runs/$TRAJ" -C runs/loopicl_rowgate
                run $PY -m loopicl_rowexit.loopicl_rowgate headroom ;;
    gate-data)  run $PY -m loopicl_rowexit.loopicl_rowgate collect-openml
                run $PY -m loopicl_rowexit.loopicl_rowgate collect --split val --n 300 --seed 22
                run $PY -m loopicl_rowexit.loopicl_rowgate headroom
                run $PY -m loopicl_rowexit.loopicl_rowgate collect --split train --n 2400 --seed 11 ;;
    gate-train) run $PY -m loopicl_rowexit.loopicl_rowgate train ;;
    rowgate)    run $PY bench/eval_loopicl_rowgate.py --gates seq_pred_b0.01 seq_nopred_b0.01 seq_pred_b0.03 \
                    --rules kl_prev:0.003 kl_prev:0.001
                run $PY -m loopicl_rowexit.report_rowgate ;;
    sched)      run $PY bench/bench_loopicl_cdb.py
                run $PY -m loopicl_rowexit.report_cdb ;;
    batchsize)  run $PY bench/bench_loopicl_batchsize.py
                run $PY -m loopicl_rowexit.report_batchsize ;;
    ctxloop)    run $PY bench/eval_loopicl_ctxloop.py ;;
    figures)    run $PY -m loopicl_rowexit.plot_variants_schema
                run $PY -m loopicl_rowexit.plot_schemas_detail ;;
    tables)     run $PY -m loopicl_rowexit.tables ;;
    *) echo "unknown stage $s" >&2; exit 1 ;;
  esac
done
