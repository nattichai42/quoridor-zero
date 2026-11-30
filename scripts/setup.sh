#!/usr/bin/env bash
# Set up qzero on a fresh Linux machine (e.g. a rented GPU box).
# Installs Rust if missing, creates .venv, installs PyTorch and builds the Rust core.
#
#   bash scripts/setup.sh            # PyTorch from PyPI (CUDA build on Linux x86_64)
#   TORCH_INDEX=https://download.pytorch.org/whl/cpu bash scripts/setup.sh   # CPU-only
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v cargo >/dev/null 2>&1; then
  echo "Installing Rust toolchain (rustup)..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
if [ -n "${TORCH_INDEX:-}" ]; then
  pip install torch --index-url "$TORCH_INDEX"
else
  pip install torch
fi
pip install maturin numpy websockets pytest
maturin develop --release

python - <<'EOF'
import torch, qzero
print("qzero OK; torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
EOF
echo "Done. Activate with: source .venv/bin/activate"
