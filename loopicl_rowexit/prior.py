"""The original TabICLv2 synthetic prior (``graph_scm``), configured like the v2 stage-2 script.

All prior options are taken from ``external/tabicl/scripts/train_v2_clf_stage2.sh`` (or the
regression counterpart) parsed through the upstream training argument parser, so every
default matches upstream; only the table-size range, feature range, batch size and
number of workers are overridden for the pilot/full tracks.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Optional

from . import paths

V2_STAGE2_PRIOR_ARGS = {
    "cls": """--prior_type graph_scm --batch_size_per_gp 1 --min_features 1 --max_features 100
              --max_classes 10 --min_seq_len 400 --max_seq_len 10240 --log_seq_len True
              --min_train_size 0.79 --max_train_size 0.81 --seq_len_per_gp True --graph_noise False
              --filter_unpredictable_graphs True --filter_unpredictable_datasets True
              --allow_act_warping False --min_n_nodes 2 --max_n_nodes 32 --cauchy_dag_offset 0.0""",
}


def _script_prior_args(task: str) -> str:
    """Extract the prior arguments from the upstream stage-2 script for ``task``."""
    script = paths.TABICL_ROOT / "scripts" / f"train_v2_{'clf' if task == 'cls' else 'reg'}_stage2.sh"
    keep = {
        "prior_type", "batch_size_per_gp", "min_features", "max_features", "max_classes", "min_seq_len",
        "max_seq_len", "log_seq_len", "min_train_size", "max_train_size", "seq_len_per_gp", "graph_noise",
        "filter_unpredictable_graphs", "filter_unpredictable_datasets", "allow_act_warping", "min_n_nodes",
        "max_n_nodes", "cauchy_dag_offset", "regression_method", "num_quantiles", "replay_small",
        "log_n_features", "disallow_y_warping", "remove_trivial_datasets",
    }
    toks = shlex.split(Path(script).read_text().replace("\\\n", " "), comments=True)
    out = []
    for i, t in enumerate(toks):
        if t.startswith("--") and t[2:] in keep and i + 1 < len(toks):
            out += [t, toks[i + 1]]
    return " ".join(out)


def prior_namespace(task: str = "cls", **overrides):
    from tabicl.train._train_config import build_parser

    args = build_parser().parse_args(shlex.split(_script_prior_args(task)))
    for k, v in overrides.items():
        if not hasattr(args, k):
            raise AttributeError(f"unknown prior/train option {k}")
        setattr(args, k, v)
    return args


def make_prior(
    task: str = "cls",
    batch_size: int = 8,
    min_seq_len: int = 400,
    max_seq_len: int = 2048,
    max_features: int = 50,
    min_features: Optional[int] = None,
    device: str = "cpu",
    **overrides,
):
    """Return an upstream ``PriorDataset`` (infinite iterator of batches)."""
    from tabicl.prior._dataset import PriorDataset
    from tabicl.prior.graph_lib._config import PriorConfig

    a = prior_namespace(task, **overrides)
    return PriorDataset(
        regression=(task == "reg"),
        batch_size=batch_size,
        batch_size_per_gp=a.batch_size_per_gp,
        min_features=a.min_features if min_features is None else min_features,
        max_features=max_features,
        max_classes=a.max_classes,
        min_seq_len=min_seq_len,
        max_seq_len=max_seq_len,
        log_seq_len=a.log_seq_len,
        log_n_features=a.log_n_features,
        seq_len_per_gp=a.seq_len_per_gp,
        min_train_size=a.min_train_size,
        max_train_size=a.max_train_size,
        replay_small=a.replay_small,
        prior_type=a.prior_type,
        config=PriorConfig.from_args(a),
        device=device,
        n_jobs=1,
    )


def iter_tables(batch):
    """Split an upstream prior batch into per-table tensors (X (T,H), y (T,), train_size)."""
    X, y, d, seq_lens, train_sizes = batch
    for i in range(len(seq_lens)):
        Xi = X[i] if not getattr(X, "is_nested", False) else X.unbind()[i]
        yi = y[i] if not getattr(y, "is_nested", False) else y.unbind()[i]
        T = int(seq_lens[i])
        yield Xi[:T, : int(d[i])], yi[:T], int(train_sizes[i])
