"""AlphaZero training loop: self-play -> replay buffer -> SGD -> repeat.

Everything lives in a run directory, so an interrupted run resumes where it
stopped:

    runs/<name>/config.json        settings for this run
    runs/<name>/latest.pt          newest network (+ optimizer state)
    runs/<name>/iter_XXXX.pt       snapshots every --snapshot-every iterations
    runs/<name>/data/iter_XXXX.npz self-play samples of each iteration
    runs/<name>/log.jsonl          one JSON line of metrics per iteration

Usage:
    qzero-train --run runs/main --preset gpu
    qzero-train --run runs/smoke --preset cpu --iterations 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._core import NUM_ACTIONS, NUM_PLANES, SelfPlay
from .control import StopControl
from .net import (
    AUX_PREFIX,
    AUX_SCALE,
    INFER_MODES,
    Evaluator,
    NetConfig,
    QNet,
    benchmark_inference_modes,
    inference_copy,
    load_weights,
    mirror_batch,
    pick_device,
    save_checkpoint,
)

PRESETS: dict[str, dict] = {
    # Small enough to make progress on a laptop CPU in a few hours.
    "cpu": dict(
        blocks=4, channels=48, games=128, full_visits=96, fast_visits=24, full_prob=0.25,
        samples_per_iter=3000, batch_size=256, window=60_000, lr=2e-3,
        eval_every=2, eval_games=20, eval_visits=64,
    ),
    # A single consumer/datacenter GPU (e.g. RTX 3090/4090, A10, L4).
    "gpu": dict(
        blocks=10, channels=128, games=1024, full_visits=400, fast_visits=80, full_prob=0.25,
        samples_per_iter=40_000, batch_size=1024, window=1_000_000, lr=1e-3,
        eval_every=5, eval_games=40, eval_visits=200,
    ),
    # Bigger net for long runs on a strong GPU (A100/H100).
    "large": dict(
        blocks=15, channels=192, games=2048, full_visits=600, fast_visits=100, full_prob=0.25,
        samples_per_iter=100_000, batch_size=2048, window=2_500_000, lr=1e-3,
        eval_every=5, eval_games=40, eval_visits=400,
    ),
}

DEFAULTS = dict(
    iterations=1_000_000,
    temp_plies=8,
    temperature=1.0,
    max_plies=200,
    cpuct=1.8,
    dirichlet_alpha_total=10.0,
    dirichlet_frac=0.25,
    leaves_per_game=1,
    sample_reuse=4.0,
    weight_decay=1e-4,
    value_weight=1.0,
    q_weight=0.25,
    snapshot_every=10,
    eval_opponent="heuristic:2",
    device="auto",
    seed=0,
    compile=False,
    aux_weight=0.15,  # game length + margin predictions (0 = off)
    forced_playouts_k=2.0,  # KataGo forced playouts in full searches (0 = off)
    prune_policy=True,  # KataGo policy target pruning
    bootstrap_games=1000,
    bootstrap_epochs=2.0,
    adjudicate=True,
)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------


class ReplayBuffer:
    """Sliding window over the most recent self-play samples (planes kept as float16).

    Each sample: planes, policy, z (result), q (search value), moves_left and
    margin (NaN for data recorded before those targets existed)."""

    FIELDS = 6

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.chunks: list[tuple[np.ndarray, ...]] = []
        self.size = 0
        self._cat = None

    def add(self, planes, policy, z, q, moves_left=None, margin=None) -> None:
        n = len(z)
        nan = np.full(n, np.nan, np.float32)
        self.chunks.append((
            planes.astype(np.float16), policy.astype(np.float16), z.astype(np.float32), q.astype(np.float32),
            nan if moves_left is None else moves_left.astype(np.float32),
            nan.copy() if margin is None else margin.astype(np.float32),
        ))
        self.size += n
        while self.chunks and self.size - len(self.chunks[0][2]) >= self.capacity:
            self.size -= len(self.chunks.pop(0)[2])
        self._cat = None

    def _concat(self):
        if self._cat is None:
            self._cat = tuple(np.concatenate([c[i] for c in self.chunks]) for i in range(self.FIELDS))
        return self._cat

    def sample(self, n: int, rng: np.random.Generator):
        cat = self._concat()
        idx = rng.integers(0, len(cat[2]), size=n)
        return tuple(a[idx] for a in cat)


def load_samples(path) -> tuple:
    """A saved data file as buffer fields (older files lack moves_left/margin: None)."""
    d = np.load(path)
    aux = tuple(d[k] if k in d.files else None for k in ("moves_left", "margin"))
    return (d["planes"], d["policy"], d["z"], d["q"], *aux)


def save_samples(path, planes, policy, z, q, moves_left, margin) -> None:
    np.savez_compressed(path, planes=planes.astype(np.float16), policy=policy.astype(np.float16), z=z, q=q,
                        moves_left=moves_left.astype(np.float32), margin=margin.astype(np.float32))


# ---------------------------------------------------------------------------
# Self-play
# ---------------------------------------------------------------------------


class GpuMonitor:
    """Samples GPU utilisation (via NVML, if available) in a background thread."""

    def __init__(self, devices, interval: float = 2.0):
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = None
        idx = [d.index or 0 for d in devices if d.type == "cuda"]
        if not idx:
            return
        try:
            import pynvml  # provided by the nvidia-ml-py package

            pynvml.nvmlInit()
            handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in idx]
        except Exception:
            return

        def loop():
            while not self._stop.wait(interval):
                try:
                    u = [pynvml.nvmlDeviceGetUtilizationRates(h).gpu for h in handles]
                    self.samples.append(sum(u) / len(u))
                except Exception:
                    return

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> float | None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
        return sum(self.samples) / len(self.samples) if self.samples else None


def run_selfplay(groups: list[SelfPlay], evaluators: list, target_samples: int, log_every: float = 30.0,
                 should_stop=None, deadline: float | None = None):
    """Play until `target_samples` new training samples exist.

    `groups[i]` is evaluated by `evaluators[i]`. With more than one group, each
    group runs in its own thread: tree search (Rust, releases the GIL) of one
    group overlaps with network evaluation of the others, and groups assigned
    to different GPUs evaluate in parallel.

    Stops early (keeping what was played so far) when `should_stop()` returns
    true or the wall-clock time passes `deadline`.

    Returns (data, results, evals, elapsed, timing) where timing holds the
    fraction of worker time spent waiting on the network vs. searching.
    """
    parts: list[list[np.ndarray]] = [[] for _ in range(ReplayBuffer.FIELDS)]
    results: list = []
    lock = threading.Lock()
    stop = threading.Event()
    errors: list[BaseException] = []
    tot = {"n": 0, "evals": 0, "net_s": 0.0, "search_s": 0.0}
    start = time.time()

    def worker(sp: SelfPlay, evaluator) -> None:
        try:
            while not stop.is_set():
                t0 = time.perf_counter()
                planes = sp.prepare()
                t1 = time.perf_counter()
                out = evaluator(planes)
                t2 = time.perf_counter()
                sp.apply(*out)
                fields = sp.take_samples()  # planes, policy, z, q, moves_left, margin
                res = sp.take_results()
                t3 = time.perf_counter()
                with lock:
                    if len(fields[2]):
                        for lst, a in zip(parts, fields):
                            lst.append(a)
                        tot["n"] += len(fields[2])
                    results.extend(res)
                    tot["evals"] += len(planes)
                    tot["net_s"] += t2 - t1
                    tot["search_s"] += (t1 - t0) + (t3 - t2)
                    if tot["n"] >= target_samples:
                        stop.set()
        except BaseException as e:  # surface errors from worker threads
            errors.append(e)
            stop.set()

    def poll_stop() -> None:
        if not stop.is_set() and (
            (should_stop is not None and should_stop()) or (deadline is not None and time.time() >= deadline)
        ):
            stop.set()

    def progress() -> None:
        el = time.time() - start
        print(f"  self-play: {tot['n']}/{target_samples} samples, {len(results)} games, "
              f"{tot['evals'] / max(el, 1e-9):,.0f} evals/s", flush=True)

    if len(groups) == 1:
        # One group (CPU / MPS default): a single worker thread, main thread reports progress.
        last = start
        t = threading.Thread(target=worker, args=(groups[0], evaluators[0]), daemon=True)
        t.start()
        while t.is_alive():
            t.join(timeout=1.0)
            poll_stop()
            if time.time() - last > log_every and t.is_alive():
                last = time.time()
                progress()
    else:
        threads = [threading.Thread(target=worker, args=(sp, ev), daemon=True) for sp, ev in zip(groups, evaluators)]
        for t in threads:
            t.start()
        last = start
        while any(t.is_alive() for t in threads):
            threads[0].join(timeout=1.0)
            poll_stop()
            if time.time() - last > log_every and any(t.is_alive() for t in threads):
                last = time.time()
                progress()
        for t in threads:
            t.join()
    if errors:
        raise errors[0]
    elapsed = time.time() - start
    busy = tot["net_s"] + tot["search_s"]
    timing = {"net_frac": tot["net_s"] / busy if busy else 0.0, "search_frac": tot["search_s"] / busy if busy else 0.0}
    if parts[2]:
        data = tuple(np.concatenate(x) for x in parts)
    else:
        data = (np.zeros((0, NUM_PLANES, 9, 9), np.float32), np.zeros((0, NUM_ACTIONS), np.float32),
                *(np.zeros(0, np.float32) for _ in range(4)))
    return data, results, tot["evals"], elapsed, timing


# Settings that decide how self-play games are played (shared with workers).
SELFPLAY_KEYS = ("full_visits", "fast_visits", "full_prob", "temp_plies", "temperature", "max_plies", "adjudicate",
                 "leaves_per_game", "cpuct", "dirichlet_alpha_total", "dirichlet_frac", "forced_playouts_k",
                 "prune_policy")


def selfplay_settings(cfg: dict) -> dict:
    merged = {**DEFAULTS, **PRESETS["gpu"], **cfg}
    return {k: merged[k] for k in SELFPLAY_KEYS}


def make_selfplay_groups(settings: dict, games: int, devices: list, per_device: int, models: list,
                         infer_mode: str, seed: int) -> tuple[list, list]:
    """`games` parallel games per device, split into `per_device` groups (two for
    pipelining: one searches while the other waits for the network). Returns
    (groups, evaluators); `models[i]` evaluates on `devices[i]`."""
    groups, evaluators = [], []
    for di, dev in enumerate(devices):
        ev = Evaluator(models[di], dev, mode=infer_mode)
        for g in range(per_device):
            groups.append(SelfPlay(max(1, games // per_device), seed=seed + di * per_device + g, **settings))
            evaluators.append(ev)
    return groups, evaluators


def generate_bootstrap(games: int, rng: np.random.Generator, max_plies: int = 200):
    """Games of the alpha-beta baseline against itself, as a warm start.

    Self-play from a random network spends a long time wandering before games
    end decisively. Imitating a simple shortest-path player for a moment skips
    that phase; self-play then takes over and quickly moves past it.
    Use --bootstrap-games 0 for a pure "tabula rasa" run.
    """
    from ._core import NUM_ACTIONS, State, flip_action

    planes_l, policy_l, z_l, ml_l, mg_l = [], [], [], [], []
    for _ in range(games):
        st = State()
        recs = []
        while st.winner is None and st.ply < max_plies:
            a = st.heuristic_move(depth=1, noise=0.6 if st.ply < 6 else 0.3, seed=int(rng.integers(1 << 62)))
            pol = np.zeros(NUM_ACTIONS, np.float32)
            pol[flip_action(a) if st.to_move == 1 else a] = 1.0
            recs.append((st.encode(), pol, st.to_move, st.ply))
            st.play(a)
        winner = st.winner
        if winner is None:
            winner = st.to_move if st.heuristic_eval() > 0 else 1 - st.to_move
        margin = max(0.0, float(st.distance(1 - winner) - st.distance(winner)))
        for planes, pol, mover, ply in recs:
            planes_l.append(planes)
            policy_l.append(pol)
            z_l.append(1.0 if mover == winner else -1.0)
            ml_l.append(float(st.ply - ply))
            mg_l.append(margin if mover == winner else -margin)
    z = np.array(z_l, np.float32)
    return (np.stack(planes_l), np.stack(policy_l), z, z.copy(),
            np.array(ml_l, np.float32), np.array(mg_l, np.float32))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_steps(model, opt, buf: ReplayBuffer, steps: int, cfg: dict, device, rng, scaler=None) -> dict:
    model.train()
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "policy_entropy": 0.0}
    aux_err = np.zeros(2)  # summed absolute errors (plies, steps) and count of samples with targets
    aux_n = 0
    aux_w = cfg.get("aux_weight", 0.0)
    scale = torch.tensor(AUX_SCALE, device=device)
    bs = cfg["batch_size"]
    for _ in range(steps):
        planes, policy, z, q, moves_left, margin = buf.sample(bs, rng)
        x = torch.from_numpy(planes).to(device).float()
        at = torch.from_numpy(np.stack([moves_left, margin], axis=1)).to(device) / scale
        has = ~torch.isnan(at[:, 0])
        pt = torch.from_numpy(policy).to(device).float()
        vt = torch.from_numpy((1 - cfg["q_weight"]) * z + cfg["q_weight"] * q).to(device)
        # Mirror half of the batch left-right (Quoridor is symmetric under it).
        half = bs // 2
        xm, pm = mirror_batch(x[:half], pt[:half])
        x = torch.cat([xm, x[half:]])
        pt = torch.cat([pm, pt[half:]])
        pt = pt / pt.sum(dim=1, keepdim=True).clamp_min(1e-6)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler is not None):
            logits, v, aux = model(x, aux=True)
            logp = F.log_softmax(logits.float(), dim=1)
            policy_loss = -(pt * logp).sum(dim=1).mean()
            value_loss = F.mse_loss(v.float(), vt)
            loss = policy_loss + cfg["value_weight"] * value_loss
            if aux_w > 0 and bool(has.any()):
                # Game length and margin (both unchanged by the left-right mirror).
                ap, atg = aux.float()[has], at[has]
                loss = loss + aux_w * F.smooth_l1_loss(ap, atg, reduction="none").sum(dim=1).mean()
                aux_err += ((ap - atg).abs() * scale).sum(dim=0).detach().cpu().numpy()
                aux_n += int(has.sum())
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        totals["policy_loss"] += policy_loss.item()
        totals["value_loss"] += value_loss.item()
        totals["policy_entropy"] += -(pt * torch.log(pt.clamp_min(1e-8))).sum(dim=1).mean().item()
    model.eval()
    out = {k: v / max(steps, 1) for k, v in totals.items()}
    if aux_n:
        out["moves_left_err"], out["margin_err"] = (aux_err / aux_n).tolist()
    return out


def evaluate_vs(model, device, opponent: str, games: int, visits: int, seed: int) -> dict:
    from .evaluate import make_policy, match
    from .player import MctsPlayer

    player = MctsPlayer(Evaluator(model, device), visits=visits, batch=16, seed=seed)

    def me(state, ply, rng):
        return player.choose(state, temperature=1.0 if ply < 2 else 0.0, rng=rng)

    return match(me, make_policy(opponent, visits, str(device)), games, seed=seed)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


# Flags that only affect the current invocation and are not saved in config.json.
SESSION_ONLY = ("run", "preset", "max_hours", "prune_data", "stop_url", "publish_repo", "publish_every",
                "publish_games", "publish_threshold", "publish_keep", "hub", "hub_max_stale", "sync", "take_over")


class HubLink:
    """The trainer's side of distributed self-play (see hub.py).

    Shares the current network after every iteration (in the background), and
    collects the games workers uploaded since the last iteration.
    """

    def __init__(self, hub, run: Path, max_stale: int = 10, log=print):
        self.hub = hub
        self.run = run
        self.max_stale = max_stale
        self.log = log
        self._thread: threading.Thread | None = None
        self.shared = 0

    def share(self, model, iteration: int, cfg: dict) -> None:
        """Upload the network for the workers (skipped while the previous upload runs)."""
        if self._thread is not None and self._thread.is_alive():
            return
        d = self.run / "hub"
        d.mkdir(exist_ok=True)
        pt = d / "latest.pt"
        save_checkpoint(pt, model, iteration=iteration)
        info = {"iteration": iteration, "run": self.run.name, "selfplay": selfplay_settings(cfg)}
        compact = self.shared > 0 and self.shared % 20 == 0

        def work():
            try:
                self.hub.publish_net(pt, info)
                if compact:
                    self.hub.compact()
            except Exception as e:  # workers keep using the previous network
                self.log(f"Hub: could not share network {iteration} ({type(e).__name__}: {e})")

        self.shared += 1
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def wait(self, timeout: float = 300.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def collect(self, iteration: int) -> tuple[tuple | None, dict]:
        """Download the workers' new games into the run's data folder and remove
        them from the hub. Games from networks more than `max_stale` iterations
        old are dropped. Returns (fields or None, summary)."""
        summary = {"files": 0, "samples": 0, "workers": 0, "dropped_stale": 0}
        try:
            shards = self.hub.shards()
        except Exception as e:
            self.log(f"Hub: could not list worker games ({type(e).__name__}: {e})")
            return None, summary
        stale = [s for s in shards if s.net_iteration < iteration - self.max_stale]
        parts, used, workers = [], [], set()
        tmp = self.run / "hub" / "incoming"
        tmp.mkdir(parents=True, exist_ok=True)
        for s in shards:
            if s in stale:
                continue
            local = tmp / Path(s.path).name
            try:
                if self.hub.download_shard(s, local):
                    parts.append(load_samples(local))
                    workers.add(s.worker)
                used.append(s)
            except Exception as e:  # unreadable file: skip it this time
                self.log(f"Hub: skipped {s.path} ({type(e).__name__}: {e})")
            finally:
                local.unlink(missing_ok=True)
        fields = None
        if parts:
            fields = tuple(np.concatenate([p[i] for p in parts]) for i in range(ReplayBuffer.FIELDS))
            save_samples(self.run / "data" / f"iter_{iteration:04d}_hub{int(time.time())}.npz", *fields)
            summary.update(files=len(parts), samples=int(len(fields[2])), workers=len(workers))
        summary["dropped_stale"] = len(stale)
        try:
            self.hub.delete_shards(used + stale)
        except Exception as e:  # deleted next time; already-used files are recognised by name
            self.log(f"Hub: could not remove used game files ({type(e).__name__}: {e})")
        return fields, summary


def prune_data(run: Path, window: int) -> int:
    """Delete self-play files that are no longer inside the replay window.

    Keeps the newest files until they hold at least `window` samples.
    Returns the number of files deleted.
    """
    files = sorted((run / "data").glob("iter_*.npz"), reverse=True)
    kept_samples = 0
    deleted = 0
    for i, f in enumerate(files):
        if kept_samples >= window and i > 0:
            f.unlink()
            deleted += 1
            continue
        with np.load(f) as d:
            kept_samples += len(d["z"])
    return deleted


def build_config(args) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(PRESETS[args.preset])
    for k, v in vars(args).items():
        if k in SESSION_ONLY or v is None:
            continue
        cfg[k] = v
    cfg["preset"] = args.preset
    return cfg


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory (created or resumed)")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="gpu")
    # Any of these overrides the preset / defaults.
    for name, typ in [
        ("iterations", int), ("blocks", int), ("channels", int), ("games", int), ("full_visits", int),
        ("fast_visits", int), ("full_prob", float), ("samples_per_iter", int), ("batch_size", int),
        ("window", int), ("lr", float), ("weight_decay", float), ("sample_reuse", float),
        ("temp_plies", int), ("temperature", float), ("max_plies", int), ("cpuct", float),
        ("dirichlet_alpha_total", float), ("dirichlet_frac", float), ("leaves_per_game", int),
        ("value_weight", float), ("q_weight", float), ("aux_weight", float),
        ("forced_playouts_k", float), ("eval_every", int), ("eval_games", int),
        ("eval_visits", int), ("eval_opponent", str), ("snapshot_every", int), ("device", str), ("seed", int),
        ("bootstrap_games", int), ("bootstrap_epochs", float), ("gpus", str),
        ("infer_mode", str),
    ]:
        ap.add_argument("--" + name.replace("_", "-"), dest=name, type=typ, default=None)
    ap.add_argument("--compile", action="store_true", default=None, help="torch.compile the network (CUDA)")
    ap.add_argument("--max-hours", dest="max_hours", type=float, default=None,
                    help="stop after the last iteration that fits in this many hours (for time-limited sessions)")
    ap.add_argument("--stop-url", dest="stop_url", default=None,
                    help="URL of a small text file; changing its text stops the run gracefully "
                         "(e.g. control/STOP in the GitHub repository, for Kaggle)")
    ap.add_argument("--prune-data", dest="prune_data", action="store_true", default=None,
                    help="delete self-play files that have left the replay window (saves disk)")
    ap.add_argument("--pipeline", dest="pipeline", action=argparse.BooleanOptionalAction, default=None,
                    help="overlap tree search and network evaluation with two game groups (default: on for CUDA)")
    ap.add_argument("--no-prune-policy", dest="prune_policy", action="store_false", default=None,
                    help="train on raw visit counts instead of removing forced playouts from the policy target")
    ap.add_argument("--no-adjudicate", dest="adjudicate", action="store_false", default=None,
                    help="score games that hit --max-plies as draws instead of giving them to the race leader")
    ap.add_argument("--hub", default=None,
                    help="distributed self-play: share the network with workers and train on their games too. "
                         "A Hugging Face dataset 'user/name' (token in HF_TOKEN) or 'dir:<folder>'")
    ap.add_argument("--sync", action="store_true", default=None,
                    help="keep this run on the hub too (needs --hub): continue it on any machine; "
                         "a newer copy on the hub is downloaded first")
    ap.add_argument("--take-over", dest="take_over", action="store_true", default=None,
                    help="with --sync: start even if the hub says another trainer is running this run")
    ap.add_argument("--hub-max-stale", dest="hub_max_stale", type=int, default=10,
                    help="ignore worker games played by networks more than this many iterations old")
    ap.add_argument("--publish-repo", dest="publish_repo", default=None,
                    help="owner/repo: publish each better network as a GitHub release while training "
                         "(needs a token in GITHUB_TOKEN or QZ_GITHUB_TOKEN)")
    ap.add_argument("--publish-every", dest="publish_every", type=int, default=5,
                    help="iterations between checks against the last published network")
    ap.add_argument("--publish-games", dest="publish_games", type=int, default=40)
    ap.add_argument("--publish-threshold", dest="publish_threshold", type=float, default=0.55,
                    help="score needed against the last published network")
    ap.add_argument("--publish-keep", dest="publish_keep", type=int, default=10,
                    help="network releases to keep (older ones are deleted)")
    args = ap.parse_args(argv)
    session_start = time.time()

    run = Path(args.run)
    (run / "data").mkdir(parents=True, exist_ok=True)

    hub, sync = None, None
    if args.hub:
        from .hub import open_hub

        try:
            hub = open_hub(args.hub)
        except Exception as e:
            if args.sync:  # never start a fresh run that would then overwrite the shared one
                raise SystemExit(f"Not starting: --sync needs the hub, which could not be opened ({e})")
            print(f"Hub off: could not open {args.hub} ({type(e).__name__}: {e})", flush=True)
    if args.sync:
        if hub is None:
            raise SystemExit("--sync needs --hub")
        from .portable import RunBusy, RunSync

        # QZ_RUN_OWNER: a fixed trainer name, so a job its platform restarts may resume its own run.
        sync = RunSync(hub, run, owner=os.environ.get("QZ_RUN_OWNER") or None)
        try:
            sync.claim(take_over=bool(args.take_over))
        except RunBusy as e:
            raise SystemExit(f"Not starting: {e}")
        restored = sync.restore_if_newer()  # errors stop here, before anything is overwritten
        if restored is None:
            from .portable import local_iteration

            if local_iteration(run) >= 0:
                sync.push(local_iteration(run))  # on the hub right away, not only after the first iteration
            print(f"Run '{run.name}': the local copy is the newest; it is kept on {hub!r} as training goes on",
                  flush=True)
        import atexit

        def final_sync() -> None:  # also after an error: frees the run for the next trainer
            if not sync_done:
                try:
                    # The last saved checkpoint, not an iteration that was cut off mid-way.
                    from .portable import local_iteration

                    sync.release(max(local_iteration(run), 0))
                except Exception:
                    pass

        atexit.register(final_sync)
    sync_done = False

    cfg_path = run / "config.json"
    if cfg_path.exists():
        # Resuming: keep the saved settings, apply only flags given explicitly.
        # The architecture is fixed for the lifetime of a run.
        cfg = json.loads(cfg_path.read_text())
        # Settings added since the run started take their default values.
        for k, v in DEFAULTS.items():
            cfg.setdefault(k, v)
        for k, v in vars(args).items():
            if k not in SESSION_ONLY + ("blocks", "channels") and v is not None:
                cfg[k] = v
    else:
        cfg = build_config(args)
    cfg_path.write_text(json.dumps(cfg, indent=2))

    device = pick_device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = QNet(NetConfig(blocks=cfg["blocks"], channels=cfg["channels"])).to(device)
    # Two parameter groups: the main network and the extra-prediction layers, so
    # optimizer states saved before those layers existed still load.
    main_params = [p for n, p in model.named_parameters() if not n.startswith(AUX_PREFIX)]
    aux_params = [p for n, p in model.named_parameters() if n.startswith(AUX_PREFIX)]
    opt = torch.optim.AdamW(main_params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    iteration = 0
    latest = run / "latest.pt"
    ckpt = torch.load(latest, map_location=device, weights_only=False) if latest.exists() else None
    opt_state = ckpt.get("optimizer") if ckpt else None
    if opt_state is None or len(opt_state["param_groups"]) == 2:
        opt.add_param_group({"params": aux_params})
    if ckpt is not None:
        missing = load_weights(model, ckpt["model"])
        if opt_state is not None:
            opt.load_state_dict(opt_state)
        if len(opt.param_groups) == 1:
            opt.add_param_group({"params": aux_params})
        iteration = ckpt.get("iteration", 0)
        print(f"Resumed {run} at iteration {iteration}")
        if missing:
            print("Added game-length and margin predictions to this network (new layers start untrained).")
    for g in opt.param_groups:
        g["lr"] = cfg["lr"]
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"Device {device}, network {cfg['blocks']}x{cfg['channels']} ({params / 1e6:.2f}M params)")

    # Self-play devices: every visible GPU by default (training stays on the first).
    devices = [device]
    if device.type == "cuda":
        n_gpu = torch.cuda.device_count()
        want = cfg.get("gpus", "auto")
        n_use = n_gpu if want in (None, "auto") else max(1, min(int(want), n_gpu))
        devices = [torch.device("cuda", i) for i in range(n_use)]
    pipeline = cfg.get("pipeline")
    if pipeline is None:
        pipeline = device.type == "cuda"
    per_device = 2 if pipeline and cfg["games"] >= 2 else 1

    # Inference precision for self-play. "auto" times the candidates on this GPU,
    # checks their outputs against fp32 and keeps the fastest.
    infer_mode = cfg.get("infer_mode") or "auto"
    if infer_mode not in INFER_MODES + ("auto",):
        raise SystemExit(f"--infer-mode must be one of auto, {', '.join(INFER_MODES)}")
    if infer_mode == "auto":
        if device.type == "cuda":
            print("Choosing inference mode:")
            infer_mode = benchmark_inference_modes(
                model, devices[0], batch=max(1, cfg["games"] // per_device), modes=("autocast", "fp16")
            )
        else:
            infer_mode = "fp32"
    print(f"Self-play inference: {infer_mode}")

    # Separate inference copies of the network for every self-play device,
    # rebuilt from the training network after each training phase.
    infer_models: list = []

    def refresh_inference() -> None:
        infer_models.clear()
        for d in devices:
            m = inference_copy(model, d, infer_mode)
            infer_models.append(torch.compile(m) if cfg.get("compile") else m)
        for ev in evaluators:
            ev.model = infer_models[devices.index(ev.device) if ev.device in devices else 0]

    if len(devices) > 1:
        print(f"Self-play on {len(devices)} GPUs: " + ", ".join(torch.cuda.get_device_name(d) for d in devices))

    buf = ReplayBuffer(cfg["window"])
    data_files = sorted((run / "data").glob("iter_*.npz"))
    loaded = 0
    for f in reversed(data_files):
        if loaded >= cfg["window"]:
            break
        fields = load_samples(f)
        n = len(fields[2])
        tmp = ReplayBuffer(n + 1)
        tmp.add(*fields)
        buf.chunks.insert(0, tmp.chunks[0])
        buf.size += n
        loaded += n
    if loaded:
        print(f"Loaded {loaded} samples from {len(data_files)} data files")

    # `games` is the number of parallel games per self-play device.
    evaluators: list = []
    refresh_inference()
    groups, evaluators[:] = make_selfplay_groups(
        selfplay_settings(cfg), cfg["games"], devices, per_device, infer_models, infer_mode,
        seed=(cfg["seed"] * 1000 + iteration) * 64,
    )

    if iteration == 0 and cfg.get("bootstrap_games", 0) > 0 and not (run / "data" / "bootstrap.npz").exists():
        t0 = time.time()
        print(f"Warm start: {cfg['bootstrap_games']} baseline games...", flush=True)
        boot = generate_bootstrap(cfg["bootstrap_games"], rng, cfg["max_plies"])
        save_samples(run / "data" / "bootstrap.npz", *boot)
        bz = boot[2]
        bbuf = ReplayBuffer(len(bz))
        bbuf.add(*boot)
        steps = max(1, math.ceil(len(bz) * cfg["bootstrap_epochs"] / cfg["batch_size"]))
        losses = train_steps(model, opt, bbuf, steps, {**cfg, "q_weight": 0.0}, device, rng, scaler)
        save_checkpoint(run / "bootstrap.pt", model, iteration=0, config=cfg)
        refresh_inference()
        print(
            f"Warm start done: {len(bz)} positions, {steps} steps, policy {losses['policy_loss']:.3f}, "
            f"value {losses['value_loss']:.3f}, {time.time() - t0:.0f}s",
            flush=True,
        )

    publisher = None
    if args.publish_repo:
        from .publish import Publisher, github_token

        if not github_token():
            print("Publishing off: --publish-repo needs a GitHub token in GITHUB_TOKEN or QZ_GITHUB_TOKEN", flush=True)
        else:
            publisher = Publisher(args.publish_repo, run, games=args.publish_games, visits=cfg["eval_visits"],
                                  threshold=args.publish_threshold, keep=args.publish_keep)
            print(f"Publishing to {args.publish_repo} releases: every {args.publish_every} iterations, "
                  f"if it scores {args.publish_threshold:.0%}+ against the last published network", flush=True)

    link = None
    if hub is not None:
        link = HubLink(hub, run, max_stale=args.hub_max_stale)
        link.share(model, iteration, cfg)
        print(f"Distributed self-play via {hub!r}: workers get each new network and their games "
              "are added every iteration", flush=True)

    stop = StopControl(run / "STOP", args.stop_url)
    if args.stop_url:
        print(f"Stop switch: change the text at {args.stop_url} to stop gracefully", flush=True)
    end = iteration + cfg["iterations"]
    reserve = 300.0  # seconds kept for training, saving and evaluation after self-play
    while iteration < end:
        if stop.check():
            print("Stopped before starting a new iteration. Checkpoint is saved; rerun to resume.", flush=True)
            break
        deadline = None
        if args.max_hours is not None:
            deadline = session_start + args.max_hours * 3600 - reserve
            if time.time() > deadline - 120:
                used = (time.time() - session_start) / 3600
                print(f"Stopping: {used:.2f} h used of --max-hours {args.max_hours}. "
                      "Checkpoint is saved; rerun to resume.", flush=True)
                break
        iteration += 1
        t0 = time.time()
        # Games from workers count towards this iteration: less self-play here.
        hub_fields, hub_summary = link.collect(iteration) if link is not None else (None, None)
        hub_n = len(hub_fields[2]) if hub_fields is not None else 0
        target = cfg["samples_per_iter"]
        if hub_n:
            target = max(target // 4, target - hub_n)
        monitor = GpuMonitor(devices)
        fields, results, evals, sp_time, timing = run_selfplay(
            groups, evaluators, target, should_stop=stop.check, deadline=deadline
        )
        z = fields[2]
        gpu_util = monitor.stop()
        cut_short = len(z) < target
        if len(z) == 0:
            iteration -= 1
            if hub_n:
                buf.add(*hub_fields)  # already saved; trained on next time
            print("Stopped before any new samples were produced. Checkpoint is saved; rerun to resume.", flush=True)
            break
        save_samples(run / "data" / f"iter_{iteration:04d}.npz", *fields)
        buf.add(*fields)
        if hub_n:
            buf.add(*hub_fields)

        steps = max(1, math.ceil((len(z) + hub_n) * cfg["sample_reuse"] / cfg["batch_size"]))
        t1 = time.time()
        losses = train_steps(model, opt, buf, steps, cfg, device, rng, scaler)
        refresh_inference()
        train_time = time.time() - t1

        ckpt_extra = dict(iteration=iteration, optimizer=opt.state_dict(), config=cfg)
        save_checkpoint(run / "latest.tmp", model, **ckpt_extra)
        os.replace(run / "latest.tmp", latest)
        if iteration % cfg["snapshot_every"] == 0:
            save_checkpoint(run / f"iter_{iteration:04d}.pt", model, iteration=iteration, config=cfg)
        if link is not None:
            link.share(model, iteration, cfg)

        finished = results
        p1_wins = sum(1 for w, _, _ in finished if w == 0)
        draws = sum(1 for w, _, _ in finished if w is None)
        adjudicated = sum(1 for _, _, adj in finished if adj)
        record = {
            "iteration": iteration,
            "samples": int(len(z)),
            "buffer": buf.size,
            "games": len(finished),
            "avg_plies": float(np.mean([n for _, n, _ in finished])) if finished else 0.0,
            "p1_win_rate": p1_wins / max(len(finished), 1),
            "draw_rate": draws / max(len(finished), 1),
            "adjudicated_rate": adjudicated / max(len(finished), 1),
            "evals_per_s": evals / max(sp_time, 1e-9),
            "selfplay_s": sp_time,
            "selfplay_devices": len(devices),
            "net_frac": timing["net_frac"],
            "search_frac": timing["search_frac"],
            "gpu_util": gpu_util,
            "train_steps": steps,
            "train_s": train_time,
            **losses,
        }
        if hub_summary is not None:
            record["hub"] = hub_summary
        if cut_short:
            record["partial"] = True
        if cfg["eval_every"] > 0 and iteration % cfg["eval_every"] == 0 and not cut_short:
            r = evaluate_vs(model, device, cfg["eval_opponent"], cfg["eval_games"], cfg["eval_visits"], seed=iteration)
            record["eval"] = {"opponent": cfg["eval_opponent"], **r}
        if publisher is not None and iteration % max(args.publish_every, 1) == 0 and not cut_short:
            try:
                stats = {"self-play games this iteration": record["games"],
                         "policy loss": f"{losses['policy_loss']:.3f}", "value loss": f"{losses['value_loss']:.3f}"}
                record["publish"] = publisher.maybe_publish(model, device, iteration, cfg, stats)
            except Exception as e:  # never let publishing stop training
                record["publish"] = {"error": f"{type(e).__name__}: {e}"}
        record["total_s"] = time.time() - t0
        with open(run / "log.jsonl", "a") as fh:
            fh.write(json.dumps(record) + "\n")
        msg = (
            f"iter {iteration}: {record['games']} games (avg {record['avg_plies']:.0f} plies, "
            f"capped {record['adjudicated_rate']:.0%}), policy {losses['policy_loss']:.3f} "
            f"(target entropy {losses['policy_entropy']:.3f}), value {losses['value_loss']:.3f}, "
            + (f"length ±{losses['moves_left_err']:.1f} plies, margin ±{losses['margin_err']:.2f}, "
               if "moves_left_err" in losses else "")
            + f"{record['evals_per_s']:,.0f} evals/s, {record['total_s']:.0f}s"
            f" | time: net {timing['net_frac']:.0%} / search {timing['search_frac']:.0%}"
            + (f", GPU busy {gpu_util:.0f}%" if gpu_util is not None else "")
            + (f", {len(devices)} GPUs" if len(devices) > 1 else "")
        )
        if hub_summary is not None and (hub_summary["samples"] or hub_summary["dropped_stale"]):
            msg += (f" | + {hub_summary['samples']:,} worker samples ({hub_summary['files']} files, "
                    f"{hub_summary['workers']} workers)")
            if hub_summary["dropped_stale"]:
                msg += f", {hub_summary['dropped_stale']} old files dropped"
        if "eval" in record:
            e = record["eval"]
            msg += f" | vs {e['opponent']}: {e['wins']}W {e['losses']}L {e['draws']}D (Elo {e['elo']:+.0f})"
        if "publish" in record:
            p = record["publish"]
            if "error" in p:
                msg += f" | publish failed ({p['error'][:160]}), will retry"
            else:
                if "vs" in p:
                    msg += f" | vs {p['vs']}: {p['wins']}W {p['losses']}L {p['draws']}D ({p['score']:.0%})"
                msg += f" -> published {p['published']}" if p["published"] else " -> not better, kept"
        if cut_short:
            msg += f" | ended early with {len(z)} samples"
        print(msg, flush=True)
        # Keep enough time after self-play for training (+ evaluation) and saving.
        # (The largest value seen is kept, so iterations with an evaluation are covered.)
        reserve = max(reserve, 1.5 * (time.time() - t0 - sp_time) + 120.0)
        if args.prune_data:
            prune_data(run, cfg["window"])
        if sync is not None:
            sync.push(iteration, seconds_per_iteration=time.time() - t0)
        if cut_short:
            why = stop.reason or "time limit (--max-hours)"
            print(f"Stopped ({why}). Checkpoint is saved; rerun to resume.", flush=True)
            break
    if link is not None:
        link.wait()  # let the last network reach the workers
    if sync is not None:
        from .portable import local_iteration

        sync.release(max(local_iteration(run), 0))
        sync_done = True
        print(f"Run '{run.name}' saved on {hub!r} at iteration {iteration}: it can continue on any machine",
              flush=True)


if __name__ == "__main__":
    main()
