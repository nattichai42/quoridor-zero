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
cp web/coi-serviceworker.min.js "$OUT/coi-serviceworker.min.js"
# Cross-origin isolation on hosts that cannot send headers (GitHub Pages): the service
# worker must load before anything else on the page.
sed -i 's|<head>|<head>\n<script src="coi-serviceworker.min.js"></script>|' "$OUT/index.html"
# Smaller/faster network variants (fp16 for WebGPU, int8 for CPU) + reference outputs.
PY="${PYTHON:-python3}"
if "$PY" -c "import onnx, onnxruntime, onnxconverter_common" 2>/dev/null; then
  "$PY" -W ignore scripts/web_models.py "$OUT/model.onnx" "$OUT" --calibration web/calibration.npz > "$OUT/model-report.log"
  echo "Network variants: $(ls "$OUT"/model*.onnx | xargs -n1 basename | tr '\n' ' ')"
else
  echo "Note: onnx/onnxruntime/onnxconverter-common not installed; shipping only model.onnx" >&2
fi
touch "$OUT/.nojekyll"
echo "Built $OUT/ ($(du -sh "$OUT" | cut -f1)): index.html, engine-worker.js, pkg/, model.onnx"
