"""Make the website's network variants from model.onnx.

    python scripts/web_models.py web/model.onnx dist/ --calibration web/calibration.npz

Writes into the output directory:

* model.onnx       the full-precision network (copied; fallback for every backend)
* model-fp16.onnx  16-bit weights and maths for WebGPU (inputs/outputs stay 32-bit)
* model-int8.onnx  8-bit network for the CPU (WebAssembly) path, calibrated on real
                   positions; only written if it agrees closely with model.onnx
* model-check.json reference outputs for two positions: the page compares each
                   variant against them when it loads and falls back if they differ

Needs only numpy, onnx, onnxruntime and onnxconverter-common (no PyTorch / Rust).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

NUM_ACTIONS = 209
# Acceptance limits for the 8-bit network (over all calibration positions).
INT8_MIN_TOP1 = 0.95  # same best move (among legal moves) as the full network
INT8_MAX_KL = 0.03  # mean KL divergence of the move distributions
INT8_MAX_VALUE_MAE = 0.03  # mean absolute value difference (value range -1..1)


def legal_mask(planes: np.ndarray) -> np.ndarray:
    """Legal-move mask (side-to-move frame) read from input planes 8-10."""
    n = planes.shape[0]
    mask = np.zeros((n, NUM_ACTIONS), bool)
    mask[:, :81] = planes[:, 10].reshape(n, 81) > 0.5
    mask[:, 81:145] = planes[:, 8, :8, :8].reshape(n, 64) > 0.5
    mask[:, 145:] = planes[:, 9, :8, :8].reshape(n, 64) > 0.5
    return mask


def run(path: Path, x: np.ndarray, batch: int = 256):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    ls, vs = [], []
    for i in range(0, len(x), batch):
        l, v = sess.run(None, {"planes": x[i : i + batch]})
        ls.append(l)
        vs.append(v)
    return np.concatenate(ls).astype(np.float32), np.concatenate(vs).astype(np.float32)


def compare(ref, other, mask) -> dict:
    rl, rv = ref
    ol, ov = other
    big = -1e9

    def log_softmax(l):
        l = np.where(mask, l, big)
        l = l - l.max(axis=1, keepdims=True)
        return l - np.log(np.exp(l).sum(axis=1, keepdims=True))

    lp, lq = log_softmax(rl), log_softmax(ol)
    p = np.exp(lp)
    kl = np.where(mask, p * (lp - lq), 0.0).sum(axis=1)
    top1 = (np.where(mask, rl, big).argmax(1) == np.where(mask, ol, big).argmax(1)).mean()
    return {
        "top1_agreement": float(top1),
        "mean_kl": float(kl.mean()),
        "value_mae": float(np.abs(rv - ov).mean()),
        "value_max_err": float(np.abs(rv - ov).max()),
    }


def make_int8(src: Path, dst: Path, calib: np.ndarray) -> None:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, x):
            self.batches = iter([{"planes": x[i : i + 32]} for i in range(0, len(x), 32)])

        def get_next(self):
            return next(self.batches, None)

    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        quantize_static(
            str(pre),
            str(dst),
            Reader(calib),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        )


def make_fp16(src: Path, dst: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(src))
    model16 = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model16, str(dst))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--calibration", type=Path, default=Path("web/calibration.npz"))
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.model.resolve() != (out / "model.onnx").resolve():
        shutil.copy(args.model, out / "model.onnx")
    planes = np.load(args.calibration)["planes"].astype(np.float32)
    mask = legal_mask(planes)
    ref = run(out / "model.onnx", planes)
    report = {"positions": int(len(planes))}

    # Reference outputs for the in-browser check: the start position and a mid-game one.
    picks = [0, len(planes) // 3]
    check = {
        "shape": [len(picks), *planes.shape[1:]],
        "planes": planes[picks].ravel().round(6).tolist(),
        "logits": ref[0][picks].ravel().round(5).tolist(),
        "value": ref[1][picks].round(5).tolist(),
        # The page loads network files as model*.onnx?v=<version>, so a browser never
        # pairs a cached older network with these reference outputs.
        "version": hashlib.sha256((out / "model.onnx").read_bytes()).hexdigest()[:12],
        "name": os.environ.get("QZ_MODEL_NAME", ""),
    }
    (out / "model-check.json").write_text(json.dumps(check))

    # 16-bit for WebGPU.
    fp16 = out / "model-fp16.onnx"
    try:
        make_fp16(out / "model.onnx", fp16)
        try:
            report["fp16"] = compare(ref, run(fp16, planes), mask)
        except Exception as e:  # CPU onnxruntime may lack some fp16 kernels; the browser checks it
            report["fp16"] = {"note": f"not checked on CPU ({type(e).__name__})"}
    except Exception as e:
        fp16.unlink(missing_ok=True)
        report["fp16"] = {"skipped": str(e)}

    # 8-bit for the CPU path, kept only if it is accurate enough.
    int8 = out / "model-int8.onnx"
    try:
        rng = np.random.default_rng(0)
        calib = planes[rng.permutation(len(planes))[:512]]
        make_int8(out / "model.onnx", int8, calib)
        m = compare(ref, run(int8, planes), mask)
        ok = m["top1_agreement"] >= INT8_MIN_TOP1 and m["mean_kl"] <= INT8_MAX_KL and m["value_mae"] <= INT8_MAX_VALUE_MAE
        m["accepted"] = bool(ok)
        report["int8"] = m
        if not ok:
            int8.unlink()
    except Exception as e:
        int8.unlink(missing_ok=True)
        report["int8"] = {"skipped": f"{type(e).__name__}: {e}"}

    for name in ("model.onnx", "model-fp16.onnx", "model-int8.onnx"):
        f = out / name
        if f.exists():
            report.setdefault("sizes_mb", {})[name] = round(f.stat().st_size / 1e6, 2)
    (out / "model-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
