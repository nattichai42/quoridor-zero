"""Self-play worker for distributed training: plays games with the trainer's
current network and uploads them for the trainer (``qzero-train --hub``).

    HF_TOKEN=... qzero-worker --hub <user>/qzero-selfplay            # Colab, a Mac, any GPU
    qzero-worker --hub <user>/qzero-selfplay --init-model main-latest.pt
                                       # first time, before the trainer has shared a network

Every ``--upload-minutes`` (10) it uploads the games finished so far and
switches to the trainer's newest network. Games still being played carry on
with the new network. Stop with Ctrl+C (twice to abort), ``--max-hours``, or
``--stop-url``; finished games are uploaded before it exits.
"""

from __future__ import annotations

import argparse
import secrets
import socket
import sys
import tempfile
import time
from pathlib import Path

import torch

from .control import StopControl
from .hub import open_hub
from .net import benchmark_inference_modes, inference_copy, load_model, pick_device, save_checkpoint
from .train import make_selfplay_groups, run_selfplay, save_samples, selfplay_settings


def default_games(device: torch.device) -> int:
    """Parallel games per device: enough to keep the network busy."""
    return {"cuda": 1024, "mps": 512}.get(device.type, 128)


def log(msg: str) -> None:
    print(msg, flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hub", required=True, help="Hugging Face dataset 'user/name' (token in HF_TOKEN) or 'dir:<folder>'")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--games", type=int, default=None, help="parallel games per device (default: 1024 CUDA, 512 MPS, 128 CPU)")
    ap.add_argument("--infer-mode", default="auto", choices=["auto", "fp32", "autocast", "fp16"])
    ap.add_argument("--upload-minutes", type=float, default=10.0, help="upload finished games this often")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--stop-url", default=None, help="stop when the text at this URL changes")
    ap.add_argument("--name", default=None, help="worker name in file names (default: host name + random suffix)")
    ap.add_argument("--init-model", default=None,
                    help="checkpoint to share if the hub has no network yet (e.g. the trainer's latest)")
    args = ap.parse_args(argv)

    hub = open_hub(args.hub)
    name = args.name or f"{socket.gethostname().split('.')[0]}-{secrets.token_hex(2)}"
    work = Path(tempfile.mkdtemp(prefix="qzero-worker-"))
    stop = StopControl(work / "STOP", args.stop_url)
    end = time.time() + args.max_hours * 3600 if args.max_hours else None

    def time_left() -> bool:
        return not stop.check() and (end is None or time.time() < end)

    if args.init_model and hub.net_info() is None:
        net, ck = load_model(args.init_model, "cpu")
        it = int(ck.get("iteration", 0))
        pt = work / "init.pt"
        save_checkpoint(pt, net, iteration=it)
        hub.publish_net(pt, {"iteration": it, "run": "init", "selfplay": selfplay_settings(ck.get("config") or {})})
        log(f"Shared {args.init_model} (iteration {it}) as the starting network")

    info = hub.net_info()
    while info is None and time_left():
        log(f"Waiting for the trainer to share a network on {hub!r} (checking every minute)...")
        time.sleep(60)
        info = hub.net_info()
    if info is None:
        return

    dev0 = pick_device(args.device)
    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())] if dev0.type == "cuda" else [dev0]
    games = args.games or default_games(dev0)
    per_device = 2 if dev0.type == "cuda" else 1  # pipelining on CUDA
    infer_mode = args.infer_mode
    log(f"Worker {name}: {len(devices)} x {dev0.type}, {games} parallel games per device, hub {hub!r}")

    groups, evaluators, settings, current = None, None, None, None
    pending: list[tuple[Path, int, int]] = []  # shards not uploaded yet: (file, network iteration, samples)
    seed = secrets.randbits(40)
    totals = {"samples": 0, "games": 0}
    try:
        while True:
            # Newest network (keep the current one if the hub cannot be reached).
            try:
                info = hub.net_info() or info
                if info["iteration"] != current:
                    pt = work / "net.pt"
                    if hub.download_net(pt):
                        net, _ = load_model(pt, dev0)
                        if infer_mode == "auto":
                            infer_mode = "fp32"
                            if dev0.type in ("cuda", "mps"):
                                modes = ("autocast", "fp16") if dev0.type == "cuda" else ("fp32", "autocast", "fp16")
                                infer_mode = benchmark_inference_modes(net, dev0, batch=max(1, games // per_device),
                                                                       modes=modes, log=log)
                        models = [inference_copy(net, d, infer_mode) for d in devices]
                        if groups is None or info.get("selfplay") != settings:
                            settings = info.get("selfplay") or selfplay_settings({})
                            groups, evaluators = make_selfplay_groups(settings, games, devices, per_device, models,
                                                                      infer_mode, seed)
                        else:
                            for ev in evaluators:
                                ev.model = models[devices.index(ev.device)]
                        current = info["iteration"]
                        log(f"Playing with network iteration {current} ({infer_mode})")
            except Exception as e:
                if groups is None:
                    raise
                log(f"Could not check for a new network ({type(e).__name__}: {e}); keeping iteration {current}")

            deadline = time.time() + args.upload_minutes * 60
            if end is not None:
                deadline = min(deadline, end)
            fields, results, evals, sp_time, _ = run_selfplay(
                groups, evaluators, 10**12, log_every=120, should_stop=stop.check, deadline=deadline
            )
            n = len(fields[2])
            if n:
                f = work / f"shard-{time.time():.0f}.npz"
                save_samples(f, *fields)
                pending.append((f, current, n))
                totals["samples"] += n
                totals["games"] += len(results)
            uploaded = 0
            for item in list(pending):
                try:
                    hub.upload_shard(item[0], name, item[1], item[2])
                    item[0].unlink(missing_ok=True)
                    pending.remove(item)
                    uploaded += item[2]
                except Exception as e:  # keep it and retry next round
                    log(f"Upload failed ({type(e).__name__}: {e}); will retry")
                    break
            log(f"{n:,} samples from {len(results)} games with network {current}, "
                f"{evals / max(sp_time, 1e-9):,.0f} evals/s; uploaded {uploaded:,}"
                + (f", {len(pending)} files waiting" if pending else "")
                + f" | total {totals['samples']:,} samples, {totals['games']:,} games")
            if not time_left():
                break
    except KeyboardInterrupt:
        pass
    if pending:
        log(f"{len(pending)} files could not be uploaded; they are in {work}")
    log(f"Worker {name} stopped: {totals['samples']:,} samples from {totals['games']:,} games")


if __name__ == "__main__":
    sys.exit(main())
