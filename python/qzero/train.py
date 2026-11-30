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
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._core import SelfPlay
from .net import Evaluator, NetConfig, QNet, mirror_batch, pick_device, save_checkpoint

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
    bootstrap_games=1000,
    bootstrap_epochs=2.0,
    adjudicate=True,
)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------


class ReplayBuffer:
    """Sliding window over the most recent self-play samples (planes kept as float16)."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.size = 0
        self._cat = None

    def add(self, planes, policy, z, q) -> None:
        self.chunks.append((planes.astype(np.float16), policy.astype(np.float16), z.astype(np.float32), q.astype(np.float32)))
        self.size += len(z)
        while self.chunks and self.size - len(self.chunks[0][2]) >= self.capacity:
            self.size -= len(self.chunks.pop(0)[2])
        self._cat = None

    def _concat(self):
        if self._cat is None:
            self._cat = tuple(np.concatenate([c[i] for c in self.chunks]) for i in range(4))
        return self._cat

    def sample(self, n: int, rng: np.random.Generator):
        planes, policy, z, q = self._concat()
        idx = rng.integers(0, len(z), size=n)
        return planes[idx], policy[idx], z[idx], q[idx]


# ---------------------------------------------------------------------------
# Self-play
# ---------------------------------------------------------------------------


def run_selfplay(groups: list[SelfPlay], evaluator: Evaluator, target_samples: int, log_every: float = 30.0):
    """Play until `target_samples` new training samples exist.

    With two groups the CPU work of one group (tree search in Rust, which
    releases the GIL) overlaps with the network evaluation of the other.
    """
    planes_l, policy_l, z_l, q_l = [], [], [], []
    results = []
    counts = {"n": 0, "evals": 0}
    start = last = time.time()

    def collect(sp: SelfPlay) -> None:
        f, p, z, q = sp.take_samples()
        if len(z):
            planes_l.append(f)
            policy_l.append(p)
            z_l.append(z)
            q_l.append(q)
            counts["n"] += len(z)
        results.extend(sp.take_results())

    def step(sp: SelfPlay, out) -> np.ndarray:
        sp.apply(*out)
        return sp.prepare()

    if len(groups) == 1:
        sp = groups[0]
        while counts["n"] < target_samples:
            planes = sp.prepare()
            sp.apply(*evaluator(planes))
            counts["evals"] += len(planes)
            collect(sp)
            if time.time() - last > log_every:
                last = time.time()
                print(f"  self-play: {counts['n']}/{target_samples} samples, {len(results)} games, "
                      f"{counts['evals'] / (last - start):,.0f} evals/s", flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as ex:
            cur = 0
            planes = groups[0].prepare()
            fut = ex.submit(groups[1].prepare)
            while True:
                out = evaluator(planes)  # GPU works on group `cur` ...
                counts["evals"] += len(planes)
                planes = fut.result()  # ... while the other group searched
                other = 1 - cur
                collect(groups[other])
                fut = ex.submit(step, groups[cur], out)
                cur = other
                if counts["n"] >= target_samples:
                    break
                if time.time() - last > log_every:
                    last = time.time()
                    print(f"  self-play: {counts['n']}/{target_samples} samples, {len(results)} games, "
                          f"{counts['evals'] / (last - start):,.0f} evals/s", flush=True)
            # Leave both groups idle and fully applied: finish the in-flight step,
            # then evaluate and apply the batch we are holding.
            pending = fut.result()
            collect(groups[1 - cur])
            groups[cur].apply(*evaluator(planes))
            collect(groups[cur])
            # The other group has a prepared batch waiting; evaluate it too.
            groups[1 - cur].apply(*evaluator(pending))
            collect(groups[1 - cur])
    elapsed = time.time() - start
    data = tuple(np.concatenate(x) for x in (planes_l, policy_l, z_l, q_l))
    return data, results, counts["evals"], elapsed


def generate_bootstrap(games: int, rng: np.random.Generator, max_plies: int = 200):
    """Games of the alpha-beta baseline against itself, as a warm start.

    Self-play from a random network spends a long time wandering before games
    end decisively. Imitating a simple shortest-path player for a moment skips
    that phase; self-play then takes over and quickly moves past it.
    Use --bootstrap-games 0 for a pure "tabula rasa" run.
    """
    from ._core import NUM_ACTIONS, State, flip_action

    planes_l, policy_l, z_l = [], [], []
    for _ in range(games):
        st = State()
        recs = []
        while st.winner is None and st.ply < max_plies:
            a = st.heuristic_move(depth=1, noise=0.6 if st.ply < 6 else 0.3, seed=int(rng.integers(1 << 62)))
            pol = np.zeros(NUM_ACTIONS, np.float32)
            pol[flip_action(a) if st.to_move == 1 else a] = 1.0
            recs.append((st.encode(), pol, st.to_move))
            st.play(a)
        winner = st.winner
        if winner is None:
            winner = st.to_move if st.heuristic_eval() > 0 else 1 - st.to_move
        for planes, pol, mover in recs:
            planes_l.append(planes)
            policy_l.append(pol)
            z_l.append(1.0 if mover == winner else -1.0)
    z = np.array(z_l, np.float32)
    return np.stack(planes_l), np.stack(policy_l), z, z.copy()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_steps(model, opt, buf: ReplayBuffer, steps: int, cfg: dict, device, rng, scaler=None) -> dict:
    model.train()
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "policy_entropy": 0.0}
    bs = cfg["batch_size"]
    for _ in range(steps):
        planes, policy, z, q = buf.sample(bs, rng)
        x = torch.from_numpy(planes).to(device).float()
        pt = torch.from_numpy(policy).to(device).float()
        vt = torch.from_numpy((1 - cfg["q_weight"]) * z + cfg["q_weight"] * q).to(device)
        # Mirror half of the batch left-right (Quoridor is symmetric under it).
        half = bs // 2
        xm, pm = mirror_batch(x[:half], pt[:half])
        x = torch.cat([xm, x[half:]])
        pt = torch.cat([pm, pt[half:]])
        pt = pt / pt.sum(dim=1, keepdim=True).clamp_min(1e-6)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler is not None):
            logits, v = model(x)
            logp = F.log_softmax(logits.float(), dim=1)
            policy_loss = -(pt * logp).sum(dim=1).mean()
            value_loss = F.mse_loss(v.float(), vt)
            loss = policy_loss + cfg["value_weight"] * value_loss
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
    return {k: v / max(steps, 1) for k, v in totals.items()}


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
SESSION_ONLY = ("run", "preset", "max_hours", "prune_data")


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
        ("value_weight", float), ("q_weight", float), ("eval_every", int), ("eval_games", int),
        ("eval_visits", int), ("eval_opponent", str), ("snapshot_every", int), ("device", str), ("seed", int),
        ("bootstrap_games", int), ("bootstrap_epochs", float),
    ]:
        ap.add_argument("--" + name.replace("_", "-"), dest=name, type=typ, default=None)
    ap.add_argument("--compile", action="store_true", default=None, help="torch.compile the network (CUDA)")
    ap.add_argument("--max-hours", dest="max_hours", type=float, default=None,
                    help="stop after the last iteration that fits in this many hours (for time-limited sessions)")
    ap.add_argument("--prune-data", dest="prune_data", action="store_true", default=None,
                    help="delete self-play files that have left the replay window (saves disk)")
    ap.add_argument("--pipeline", dest="pipeline", action=argparse.BooleanOptionalAction, default=None,
                    help="overlap tree search and network evaluation with two game groups (default: on for CUDA)")
    ap.add_argument("--no-adjudicate", dest="adjudicate", action="store_false", default=None,
                    help="score games that hit --max-plies as draws instead of giving them to the race leader")
    args = ap.parse_args(argv)
    session_start = time.time()

    run = Path(args.run)
    (run / "data").mkdir(parents=True, exist_ok=True)
    cfg_path = run / "config.json"
    if cfg_path.exists():
        # Resuming: keep the saved settings, apply only flags given explicitly.
        # The architecture is fixed for the lifetime of a run.
        cfg = json.loads(cfg_path.read_text())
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
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    iteration = 0
    latest = run / "latest.pt"
    if latest.exists():
        ckpt = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        iteration = ckpt.get("iteration", 0)
        print(f"Resumed {run} at iteration {iteration}")
    for g in opt.param_groups:
        g["lr"] = cfg["lr"]
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"Device {device}, network {cfg['blocks']}x{cfg['channels']} ({params / 1e6:.2f}M params)")

    infer_model = torch.compile(model) if cfg.get("compile") else model
    evaluator = Evaluator(infer_model, device)

    buf = ReplayBuffer(cfg["window"])
    data_files = sorted((run / "data").glob("iter_*.npz"))
    loaded = 0
    for f in reversed(data_files):
        if loaded >= cfg["window"]:
            break
        d = np.load(f)
        buf.chunks.insert(0, (d["planes"], d["policy"], d["z"], d["q"]))
        buf.size += len(d["z"])
        loaded += len(d["z"])
    if loaded:
        print(f"Loaded {loaded} samples from {len(data_files)} data files")

    pipeline = cfg.get("pipeline")
    if pipeline is None:
        pipeline = device.type == "cuda"
    n_groups = 2 if pipeline and cfg["games"] >= 2 else 1
    groups = [
        SelfPlay(
            cfg["games"] // n_groups,
            full_visits=cfg["full_visits"],
            fast_visits=cfg["fast_visits"],
            full_prob=cfg["full_prob"],
            temp_plies=cfg["temp_plies"],
            temperature=cfg["temperature"],
            max_plies=cfg["max_plies"],
            adjudicate=cfg.get("adjudicate", True),
            leaves_per_game=cfg["leaves_per_game"],
            cpuct=cfg["cpuct"],
            dirichlet_alpha_total=cfg["dirichlet_alpha_total"],
            dirichlet_frac=cfg["dirichlet_frac"],
            seed=(cfg["seed"] * 1000 + iteration) * 2 + g,
        )
        for g in range(n_groups)
    ]

    if iteration == 0 and cfg.get("bootstrap_games", 0) > 0 and not (run / "data" / "bootstrap.npz").exists():
        t0 = time.time()
        print(f"Warm start: {cfg['bootstrap_games']} baseline games...", flush=True)
        bplanes, bpolicy, bz, bq = generate_bootstrap(cfg["bootstrap_games"], rng, cfg["max_plies"])
        np.savez_compressed(run / "data" / "bootstrap.npz", planes=bplanes.astype(np.float16), policy=bpolicy.astype(np.float16), z=bz, q=bq)
        bbuf = ReplayBuffer(len(bz))
        bbuf.add(bplanes, bpolicy, bz, bq)
        steps = max(1, math.ceil(len(bz) * cfg["bootstrap_epochs"] / cfg["batch_size"]))
        losses = train_steps(model, opt, bbuf, steps, {**cfg, "q_weight": 0.0}, device, rng, scaler)
        save_checkpoint(run / "bootstrap.pt", model, iteration=0, config=cfg)
        print(
            f"Warm start done: {len(bz)} positions, {steps} steps, policy {losses['policy_loss']:.3f}, "
            f"value {losses['value_loss']:.3f}, {time.time() - t0:.0f}s",
            flush=True,
        )

    end = iteration + cfg["iterations"]
    last_iter_s = 0.0
    while iteration < end:
        if args.max_hours is not None:
            used = time.time() - session_start
            if used + 1.15 * last_iter_s > args.max_hours * 3600:
                print(
                    f"Stopping: {used / 3600:.2f} h used, next iteration (~{last_iter_s / 60:.0f} min) "
                    f"would exceed --max-hours {args.max_hours}. Checkpoint is saved; rerun to resume.",
                    flush=True,
                )
                break
        iteration += 1
        t0 = time.time()
        (planes, policy, z, q), results, evals, sp_time = run_selfplay(groups, evaluator, cfg["samples_per_iter"])
        np.savez_compressed(run / "data" / f"iter_{iteration:04d}.npz", planes=planes.astype(np.float16),
                 policy=policy.astype(np.float16), z=z, q=q)
        buf.add(planes, policy, z, q)

        steps = max(1, math.ceil(len(z) * cfg["sample_reuse"] / cfg["batch_size"]))
        t1 = time.time()
        losses = train_steps(model, opt, buf, steps, cfg, device, rng, scaler)
        train_time = time.time() - t1

        ckpt_extra = dict(iteration=iteration, optimizer=opt.state_dict(), config=cfg)
        save_checkpoint(run / "latest.tmp", model, **ckpt_extra)
        os.replace(run / "latest.tmp", latest)
        if iteration % cfg["snapshot_every"] == 0:
            save_checkpoint(run / f"iter_{iteration:04d}.pt", model, iteration=iteration, config=cfg)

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
            "train_steps": steps,
            "train_s": train_time,
            **losses,
        }
        if cfg["eval_every"] > 0 and iteration % cfg["eval_every"] == 0:
            r = evaluate_vs(model, device, cfg["eval_opponent"], cfg["eval_games"], cfg["eval_visits"], seed=iteration)
            record["eval"] = {"opponent": cfg["eval_opponent"], **r}
        record["total_s"] = time.time() - t0
        with open(run / "log.jsonl", "a") as fh:
            fh.write(json.dumps(record) + "\n")
        msg = (
            f"iter {iteration}: {record['games']} games (avg {record['avg_plies']:.0f} plies, "
            f"capped {record['adjudicated_rate']:.0%}), policy {losses['policy_loss']:.3f} "
            f"(target entropy {losses['policy_entropy']:.3f}), value {losses['value_loss']:.3f}, "
            f"{record['evals_per_s']:,.0f} evals/s, {record['total_s']:.0f}s"
        )
        if "eval" in record:
            e = record["eval"]
            msg += f" | vs {e['opponent']}: {e['wins']}W {e['losses']}L {e['draws']}D (Elo {e['elo']:+.0f})"
        print(msg, flush=True)
        last_iter_s = time.time() - t0
        if args.prune_data:
            prune_data(run, cfg["window"])


if __name__ == "__main__":
    main()
