"""Export a checkpoint to ONNX for the browser engine.

    qzero-export --model runs/main/latest.pt --out web/model.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ._core import NUM_PLANES, State
from .net import load_model


class _PolicyValue(torch.nn.Module):
    """Only the policy and value outputs (what the search uses), traced cleanly."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, planes: torch.Tensor):
        return self.net(planes, aux=False)


def export(model_path: str, out: str, opset: int = 17) -> Path:
    net, ckpt = load_model(model_path, "cpu")
    model = _PolicyValue(net).eval()
    dummy = torch.from_numpy(np.stack([State().encode()] * 2))
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        input_names=["planes"],
        output_names=["logits", "value"],
        dynamic_axes={"planes": {0: "batch"}, "logits": {0: "batch"}, "value": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, (dummy,), str(out_path), dynamo=False, **kwargs)
    except TypeError:  # older torch without the `dynamo` argument
        torch.onnx.export(model, (dummy,), str(out_path), **kwargs)
    return out_path


def verify(model_path: str, onnx_path: str, n: int = 16) -> float:
    """Max absolute difference between PyTorch and onnxruntime on random positions."""
    import onnxruntime as ort

    model, _ = load_model(model_path, "cpu")
    rng = np.random.default_rng(0)
    planes = []
    for _ in range(n):
        st = State()
        for _ in range(int(rng.integers(0, 40))):
            legal = st.legal_actions()
            if not legal or st.winner is not None:
                break
            st.play(int(legal[rng.integers(len(legal))]))
        planes.append(st.encode())
    x = np.stack(planes).astype(np.float32)
    with torch.no_grad():
        tl, tv = model(torch.from_numpy(x))
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ol, ov = sess.run(None, {"planes": x})
    return float(max(np.abs(ol - tl.numpy()).max(), np.abs(ov - tv.numpy()).max()))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint (.pt)")
    ap.add_argument("--out", default="web/model.onnx")
    ap.add_argument("--verify", action="store_true", help="compare against PyTorch with onnxruntime")
    args = ap.parse_args(argv)
    path = export(args.model, args.out)
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB, {NUM_PLANES} input planes)")
    if args.verify:
        print(f"max |torch - onnx| = {verify(args.model, str(path)):.2e}")


if __name__ == "__main__":
    main()
