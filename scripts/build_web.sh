#!/usr/bin/env bash
# Build the static website (in-browser engine) into dist/.
#
#   bash scripts/build_web.sh                 # uses web/model.onnx
#   MODEL=path/to/model.onnx bash scripts/build_web.sh
#
# Needs: Rust with the wasm32-unknown-unknown target, and wasm-bindgen-cli 0.2.100
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version 0.2.100 --locked
# Serve dist/ with any static web server, e.g.  python3 -m http.server -d dist 8000
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-web/model.onnx}"
OUT="${OUT:-dist}"

if [ ! -f "$MODEL" ]; then
  echo "No network at $MODEL. Export one with: qzero-export --model <checkpoint.pt> --out $MODEL" >&2
  exit 1
fi

cargo build --release -p qzero-wasm --target wasm32-unknown-unknown
rm -rf "$OUT"
mkdir -p "$OUT/pkg"
wasm-bindgen --target web --no-typescript --out-dir "$OUT/pkg" \
  target/wasm32-unknown-unknown/release/qzero_wasm.wasm
cp python/qzero/web/index.html "$OUT/index.html"
cp web/engine-worker.js "$OUT/engine-worker.js"
cp "$MODEL" "$OUT/model.onnx"
cp web/_headers "$OUT/_headers"
touch "$OUT/.nojekyll"
echo "Built $OUT/ ($(du -sh "$OUT" | cut -f1)): index.html, engine-worker.js, pkg/, model.onnx"
