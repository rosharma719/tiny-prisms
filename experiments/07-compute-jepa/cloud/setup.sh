#!/usr/bin/env bash
# Set up a rented Linux GPU machine for the Compute-JEPA runs.
# Uses no keys or logins. If the repository is private, sign in to GitHub on the
# machine yourself first (or copy the repository over), then run this.
set -euo pipefail
REPO_URL=${REPO_URL:-https://github.com/rosharma719/new-ml-ideas.git}
BRANCH=${BRANCH:-claude/project-thread-yda8uh}
DIR=${DIR:-$HOME/new-ml-ideas}

if [ ! -d "$DIR/.git" ]; then
  git clone --branch "$BRANCH" "$REPO_URL" "$DIR"
else
  git -C "$DIR" fetch origin "$BRANCH"
  git -C "$DIR" checkout "$BRANCH"
  git -C "$DIR" pull --ff-only origin "$BRANCH"
fi
cd "$DIR"

# Reuse the machine's own PyTorch when it already sees the GPU (most GPU images
# ship one); otherwise install PyTorch from PyPI into a virtual environment.
if python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "Using the PyTorch already installed on this machine."
  python3 -m venv --system-site-packages .venv
  . .venv/bin/activate
else
  python3 -m venv .venv
  . .venv/bin/activate
  pip install --upgrade pip
  pip install "torch>=2.7" numpy
fi
python - <<'PY'
import os, torch
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none found",
      "| CPU cores:", os.cpu_count())
PY
echo "Set up in $DIR. Next: bash experiments/07-compute-jepa/cloud/launch.sh --price-per-hour <price>"
