import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import loopicl_rowexit.paths  # noqa: E402,F401  (puts the pinned LoopICL / TabICL checkouts on sys.path)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def random_table(task, B=2, T=300, H=12, train_size=220, n_classes=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(B, T, H, generator=g)
    # a learnable signal so logits are not degenerate
    w = torch.randn(H, generator=g)
    s = X @ w
    if task == "cls":
        y = torch.bucketize(s, torch.quantile(s.flatten(), torch.linspace(0, 1, n_classes + 1)[1:-1])).float()
    else:
        y = s + 0.1 * torch.randn(B, T, generator=g)
    return X.to(DEVICE), y.to(DEVICE), train_size
