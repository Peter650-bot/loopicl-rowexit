"""OpenML benchmark (22 small classification datasets), splits, metrics and paired bootstrap CIs."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from .paths import ROOT

DATA_CACHE = ROOT / "data_cache"

# 22 small OpenML classification datasets (<= 10 classes, n <= ~2.2K, d <= 80).
OPENML_SMALL_CLS = {
    11: "balance-scale",
    15: "breast-w",
    23: "cmc",
    29: "credit-approval",
    31: "credit-g",
    37: "diabetes",
    50: "tic-tac-toe",
    54: "vehicle",
    188: "eucalyptus",
    458: "analcatdata_authorship",
    469: "analcatdata_dmft",
    1049: "pc4",
    1063: "kc2",
    1068: "pc1",
    1462: "banknote-authentication",
    1464: "blood-transfusion",
    1480: "ilpd",
    1494: "qsar-biodeg",
    1510: "wdbc",
    40982: "steel-plates-fault",
    40994: "climate-model-simulation-crashes",
    40975: "car",
}
OPENML_NAMES = dict(OPENML_SMALL_CLS)


def load_openml(did: int):
    """(X DataFrame, y ndarray) with on-disk cache."""
    import pandas as pd
    from sklearn.datasets import fetch_openml

    DATA_CACHE.mkdir(exist_ok=True)
    f = DATA_CACHE / f"openml_{did}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            bunch = fetch_openml(data_id=did, as_frame=True, parser="auto", data_home=str(DATA_CACHE / "sk"))
        except TypeError:  # sklearn's pandas ARFF parser vs pandas 3
            bunch = fetch_openml(data_id=did, as_frame=True, parser="liac-arff", data_home=str(DATA_CACHE / "sk"))
    X, y = bunch.data, bunch.target
    y = np.asarray(pd.factorize(y.astype(str))[0])
    pd.to_pickle((X, y), f)
    return X, y


def splits(y: np.ndarray, n_splits: int, test_size: float = 0.2, seed: int = 0, max_train: int = 2048,
           max_test: Optional[int] = None):
    from sklearn.model_selection import StratifiedShuffleSplit

    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    for tr, te in sss.split(np.zeros(len(y)), y):
        if len(tr) > max_train:
            tr = np.random.default_rng(seed).choice(tr, max_train, replace=False)
        if max_test is not None and len(te) > max_test:
            te = np.random.default_rng(seed + 1).choice(te, max_test, replace=False)
        yield tr, te


def metrics(proba: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score

    proba = np.clip(proba, 1e-7, 1)
    proba = proba / proba.sum(1, keepdims=True)
    labels = np.arange(proba.shape[1])
    out = {"acc": float((proba.argmax(1) == y).mean()), "logloss": float(log_loss(y, proba, labels=labels))}
    try:
        out["auc"] = float(
            roc_auc_score(y, proba[:, 1]) if proba.shape[1] == 2 else roc_auc_score(y, proba, multi_class="ovr", labels=labels)
        )
    except ValueError:
        out["auc"] = float("nan")
    return out


def boot_ci(d: np.ndarray, n=5000, seed=0):
    """Mean and 95 % bootstrap CI of paired differences ``d``."""
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
