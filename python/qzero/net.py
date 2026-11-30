"""Policy/value residual network and helpers for running it."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._core import NUM_ACTIONS, NUM_PLANES, mirror_action


@dataclass
class NetConfig:
    blocks: int = 6
    channels: int = 64
    head_channels: int = 32
    value_hidden: int = 128
    in_planes: int = NUM_PLANES

    def to_dict(self) -> dict:
        return asdict(self)


class GlobalPoolBias(nn.Module):
    """Adds a per-channel bias computed from global mean/max pooling (as in KataGo).

    Walls placed anywhere on the board change the race everywhere, so a cheap
    global summary helps the otherwise local convolutions.
    """

    def __init__(self, channels: int, pooled_from: int):
        super().__init__()
        self.fc = nn.Linear(2 * pooled_from, channels)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([g.mean(dim=(2, 3)), g.amax(dim=(2, 3))], dim=1)
        return x + self.fc(pooled)[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, c: int, global_pool: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.gpool = GlobalPoolBias(c, c) if global_pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        if self.gpool is not None:
            y = self.gpool(y, y)
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class QNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        cfg = cfg or NetConfig()
        self.cfg = cfg
        c, hc = cfg.channels, cfg.head_channels
        self.stem = nn.Sequential(
            nn.Conv2d(cfg.in_planes, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)
        )
        # Every third block gets a global pooling bias.
        self.blocks = nn.Sequential(*[ResBlock(c, global_pool=(i % 3 == 2)) for i in range(cfg.blocks)])
        # Policy head: 3 output maps (pawn destination, horizontal wall, vertical wall).
        self.p_conv = nn.Conv2d(c, hc, 1, bias=False)
        self.p_bn = nn.BatchNorm2d(hc)
        self.p_gpool = GlobalPoolBias(hc, hc)
        self.p_out = nn.Conv2d(hc, 3, 1)
        # Value head.
        self.v_conv = nn.Conv2d(c, hc, 1, bias=False)
        self.v_bn = nn.BatchNorm2d(hc)
        self.v_fc1 = nn.Linear(2 * hc, cfg.value_hidden)
        self.v_fc2 = nn.Linear(cfg.value_hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.blocks(self.stem(x))
        p = F.relu(self.p_bn(self.p_conv(x)))
        p = F.relu(self.p_gpool(p, p))
        p = self.p_out(p)  # (B, 3, 9, 9)
        b = p.shape[0]
        logits = torch.cat(
            [p[:, 0].reshape(b, 81), p[:, 1, :8, :8].reshape(b, 64), p[:, 2, :8, :8].reshape(b, 64)], dim=1
        )
        v = F.relu(self.v_bn(self.v_conv(x)))
        v = torch.cat([v.mean(dim=(2, 3)), v.amax(dim=(2, 3))], dim=1)
        v = torch.tanh(self.v_fc2(F.relu(self.v_fc1(v)))).squeeze(1)
        return logits, v


# ---------------------------------------------------------------------------
# Left-right mirror augmentation
# ---------------------------------------------------------------------------

# Planes whose wall slots live in the top-left 8x8 corner of the 9x9 map.
WALL_PLANES = (2, 3, 8, 9)


def _mirror_indices() -> tuple[np.ndarray, np.ndarray]:
    policy = np.array([mirror_action(a) for a in range(NUM_ACTIONS)], dtype=np.int64)
    planes = np.arange(NUM_PLANES * 81, dtype=np.int64).reshape(NUM_PLANES, 9, 9).copy()
    out = planes.copy()
    for k in range(NUM_PLANES):
        if k in WALL_PLANES:
            out[k, :8, :8] = planes[k, :8, :8][:, ::-1]
            out[k, :, 8] = planes[k, :, 8]
            out[k, 8, :] = planes[k, 8, :]
        else:
            out[k] = planes[k][:, ::-1]
    return out.reshape(-1), policy


MIRROR_PLANES, MIRROR_POLICY = _mirror_indices()


def mirror_batch(planes: torch.Tensor, policy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror a batch of positions (B, C, 9, 9) and policy targets (B, 209)."""
    b = planes.shape[0]
    pi = torch.as_tensor(MIRROR_PLANES, device=planes.device)
    po = torch.as_tensor(MIRROR_POLICY, device=policy.device)
    return planes.reshape(b, -1)[:, pi].reshape_as(planes), policy[:, po]


# ---------------------------------------------------------------------------
# Checkpoints and inference
# ---------------------------------------------------------------------------


def save_checkpoint(path, model: QNet, **extra) -> None:
    torch.save({"net_config": model.cfg.to_dict(), "model": model.state_dict(), **extra}, path)


def load_model(path, device: str | torch.device = "cpu") -> tuple[QNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = QNet(NetConfig(**ckpt["net_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Evaluator:
    """Runs the network on numpy batches coming from the Rust search."""

    def __init__(self, model: QNet, device: torch.device | str = "cpu", half: bool | None = None):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.half = (self.device.type == "cuda") if half is None else half

    @classmethod
    def from_checkpoint(cls, path, device: str = "auto") -> "Evaluator":
        dev = pick_device(device)
        model, _ = load_model(path, dev)
        return cls(model, dev)

    @torch.inference_mode()
    def __call__(self, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(planes).to(self.device, non_blocking=True)
        if self.half:
            with torch.autocast(device_type=self.device.type, dtype=torch.float16):
                logits, v = self.model(x)
        else:
            logits, v = self.model(x)
        return (
            np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(v.float().cpu().numpy(), dtype=np.float32),
        )


class UniformEvaluator:
    """Network stand-in: uniform policy, value 0 (pure MCTS with random priors)."""

    def __call__(self, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = planes.shape[0]
        return np.zeros((n, NUM_ACTIONS), np.float32), np.zeros(n, np.float32)
