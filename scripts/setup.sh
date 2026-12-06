#!/usr/bin/env bash
# Clone the two pinned upstream repositories into external/ and build the Python environment.
#   external/loopicl  LoopICL model code + released weights (used unmodified)
#   external/tabicl   TabICL synthetic prior (only to regenerate the gate's training data)
set -euo pipefail
cd "$(dirname "$0")/.."

clone() {  # url dir full-commit
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" fetch -q origin
  git -C "$2" -c advice.detachedHead=false checkout -q "$3"
  [ "$(git -C "$2" rev-parse HEAD)" = "$3" ] || { echo "$2 is not at $3" >&2; exit 1; }
}
mkdir -p external
clone https://github.com/amirbalef/loopicl.git external/loopicl 4f762f5438efac0c8b49a9d93fbbaf32a70560a1
clone https://github.com/soda-inria/tabicl.git external/tabicl d83091b845a8c5f7c087bd54964f755a9e560f45
sha256sum -c scripts/weights.sha256

TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
if command -v uv >/dev/null; then
  [ -d .venv ] || uv venv -q --python 3.12 .venv
  uv pip install -q --python .venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url "$TORCH_INDEX" -r requirements.txt
  uv pip install -q --python .venv/bin/python --no-deps -e .
else
  [ -d .venv ] || python3.12 -m venv .venv
  .venv/bin/pip install -q --extra-index-url "$TORCH_INDEX" -r requirements.txt
  .venv/bin/pip install -q --no-deps -e .
fi
.venv/bin/python -c "import torch, loopicl_rowexit.loopicl_rowgate; print('ok: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
