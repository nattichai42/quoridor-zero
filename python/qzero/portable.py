"""A training run that lives on the hub, so it can continue on any machine.

With ``qzero-train --hub <repo> --sync`` the run directory is mirrored to
``runs/<run name>/`` on the hub after every iteration (in the background):
the checkpoint with optimizer state, settings, training log, the self-play
data in the replay window, recent snapshots, and the publishing state. A
trainer starting anywhere (Kaggle, Colab, a computer) first downloads that
copy if it is newer than its local one, then carries on.

Only one trainer may run a given run at a time: ``state.json`` names the
current owner and is refreshed every iteration. A trainer refuses to start
while another one is active; an owner that stopped updating (its machine
vanished, e.g. Kaggle ran out of quota) is taken over after a while, or at
once with ``--take-over``.
"""

from __future__ import annotations

import json
import secrets
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

# Files rewritten during a run (uploaded whenever they change) ...
MUTABLE = ("config.json", "latest.pt", "log.jsonl", "publish/best.pt", "publish/best.json")
# ... and files written once (uploaded once, deleted on the hub when deleted locally).
KEEP_SNAPSHOT_ITERATIONS = 30  # only recent iter_XXXX.pt snapshots are mirrored
STATE = "state.json"
MIN_STALE_SECONDS = 1800


class RunBusy(RuntimeError):
    """Another trainer is running this run right now."""


def local_iteration(run: Path) -> int:
    """Iteration of the local run; -1 if there is none."""
    if not (run / "latest.pt").exists():
        return -1
    try:
        lines = [l for l in (run / "log.jsonl").read_text().splitlines() if l.strip()]
        return int(json.loads(lines[-1])["iteration"]) if lines else 0
    except (OSError, ValueError, KeyError):
        return 0


class RunSync:
    def __init__(self, hub, run: Path, owner: Optional[str] = None, log=print):
        self.hub = hub
        self.run = Path(run)
        self.prefix = f"runs/{self.run.name}/"
        self.owner = owner or f"{socket.gethostname().split('.')[0]}-{secrets.token_hex(3)}"
        self.log = log
        self.remote: set[str] = set()  # write-once files known to be on the hub (relative paths)
        self.pushed: dict[str, tuple[int, int]] = {}  # mutable file -> (size, mtime_ns) last uploaded
        self._thread: Optional[threading.Thread] = None
        self.stale_after = MIN_STALE_SECONDS
        self.failures = 0

    # -- remote state ----------------------------------------------------------
    def remote_state(self) -> Optional[dict]:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / STATE
            if not self.hub.get(self.prefix + STATE, p):
                return None
            return json.loads(p.read_text())

    def _state_file(self, iteration: int, released: bool, d: Path) -> Path:
        p = d / STATE
        p.write_text(json.dumps({"iteration": iteration, "owner": self.owner, "heartbeat": time.time(),
                                 "stale_after": self.stale_after, "released": released}))
        return p

    def claim(self, take_over: bool = False) -> Optional[dict]:
        """Become the run's trainer. Raises RunBusy if another trainer is active."""
        st = self.remote_state()
        if st and st.get("owner") != self.owner and not st.get("released"):
            age = time.time() - float(st.get("heartbeat", 0))
            limit = float(st.get("stale_after", MIN_STALE_SECONDS))
            if age < limit and not take_over:
                raise RunBusy(
                    f"run '{self.run.name}' is being trained by {st.get('owner')} (last update {age / 60:.0f} min ago, "
                    f"iteration {st.get('iteration')}). Stop that one first. If it is no longer running (e.g. Colab "
                    f"disconnected), start with --take-over (TAKE_OVER = True in the notebooks), or wait: it is "
                    f"taken over automatically in {(limit - age) / 60:.0f} min."
                )
        with tempfile.TemporaryDirectory() as d:
            it = max(local_iteration(self.run), int(st.get("iteration", 0)) if st else 0)
            self.hub.commit({self.prefix + STATE: self._state_file(it, False, Path(d))}, [],
                            f"{self.owner} trains run {self.run.name}")
        return st

    # -- restore ---------------------------------------------------------------
    def restore_if_newer(self) -> Optional[int]:
        """Replace the local run with the hub's copy if that one is further along.
        Returns the restored iteration, or None."""
        files = [f[len(self.prefix):] for f in self.hub.files(self.prefix)]
        self.remote = {f for f in files if f not in MUTABLE and f != STATE}
        st = self.remote_state()
        remote_it = int(st.get("iteration", -1)) if st else -1
        if "latest.pt" not in files or remote_it <= local_iteration(self.run):
            return None
        t0 = time.time()
        # Start from a clean copy: drop local files the hub's run does not have.
        for rel in self._local_files():
            if rel not in files:
                (self.run / rel).unlink()
        for rel in files:
            if rel == STATE:
                continue
            dest = self.run / rel
            if rel in self.remote and dest.exists():
                continue  # write-once file already here
            self.hub.get(self.prefix + rel, dest)
        for rel in MUTABLE:
            p = self.run / rel
            if p.exists():
                s = p.stat()
                self.pushed[rel] = (s.st_size, s.st_mtime_ns)
        self.log(f"Restored run '{self.run.name}' at iteration {remote_it} from {self.hub!r} "
                 f"({len(files) - 1} files, {time.time() - t0:.0f}s)")
        return remote_it

    # -- push ------------------------------------------------------------------
    def _local_files(self) -> list[str]:
        out = [m for m in MUTABLE if (self.run / m).exists()]
        out += [f"data/{p.name}" for p in sorted((self.run / "data").glob("*.npz"))]
        out += [p.name for p in sorted(self.run.glob("iter_*.pt"))]
        if (self.run / "bootstrap.pt").exists():
            out.append("bootstrap.pt")
        return out

    def _wanted(self, iteration: int) -> set[str]:
        """Write-once files the hub should hold: all data files, recent snapshots."""
        want = set()
        for rel in self._local_files():
            if rel in MUTABLE:
                continue
            if rel.startswith("iter_") and rel.endswith(".pt"):
                try:
                    if int(rel[5:9]) < iteration - KEEP_SNAPSHOT_ITERATIONS:
                        continue
                except ValueError:
                    pass
            want.add(rel)
        return want

    def push(self, iteration: int, seconds_per_iteration: float = 0.0, wait: bool = False,
             released: bool = False) -> None:
        """Upload what changed since the last push (in the background unless `wait`).
        Skipped while the previous upload is still running; the next one catches up."""
        if self._thread is not None and self._thread.is_alive():
            if not wait:
                return
            self._thread.join()
        self.stale_after = max(MIN_STALE_SECONDS, 3 * seconds_per_iteration + 600)
        stage = Path(tempfile.mkdtemp(prefix="qzero-sync-"))
        add: dict[str, Path] = {}
        mutable_now: dict[str, tuple[int, int]] = {}
        for rel in MUTABLE:
            p = self.run / rel
            if p.exists():
                s = p.stat()
                key = (s.st_size, s.st_mtime_ns)
                if self.pushed.get(rel) != key:
                    # Copy first: the trainer may rewrite the file while we upload.
                    dst = stage / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(p, dst)
                    add[self.prefix + rel] = dst
                    mutable_now[rel] = key
        want = self._wanted(iteration)
        for rel in sorted(want - self.remote):
            add[self.prefix + rel] = self.run / rel  # write-once: safe to read while uploading
        delete = sorted(self.remote - want)
        add[self.prefix + STATE] = self._state_file(iteration, released, stage)

        def work():
            try:
                self.hub.commit(add, [self.prefix + r for r in delete],
                                f"Run {self.run.name} iteration {iteration}")
                self.remote = (self.remote | want) - set(delete)
                self.pushed.update(mutable_now)
                self.failures = 0
            except Exception as e:  # training continues; the next push retries everything missing
                self.failures += 1
                self.log(f"Run sync: upload failed ({type(e).__name__}: {e}); will retry")
            finally:
                shutil.rmtree(stage, ignore_errors=True)

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        if wait:
            self._thread.join()

    def release(self, iteration: int) -> None:
        """Final upload; marks the run free for the next trainer."""
        self.push(iteration, wait=True, released=True)


def main(argv=None) -> None:
    """qzero-sync: move a run between this machine and the hub.

        qzero-sync status --hub <repo> [--run runs/main]
        qzero-sync push --run runs/main --hub <repo>   # upload a local run (e.g. a Kaggle output)
        qzero-sync pull --run runs/main --hub <repo>   # download the hub's copy
    """
    import argparse

    from .hub import open_hub

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "push", "pull"])
    ap.add_argument("--hub", required=True)
    ap.add_argument("--run", default="runs/main", help="local run directory; its folder name names the run")
    ap.add_argument("--take-over", action="store_true", help="push even if another trainer looks active")
    ap.add_argument("--force", action="store_true", help="push even if the hub's copy is further along")
    args = ap.parse_args(argv)
    run = Path(args.run)
    sync = RunSync(open_hub(args.hub), run)
    st = sync.remote_state()
    here = local_iteration(run)
    print(f"hub {sync.hub!r}, run '{run.name}': "
          + (f"iteration {st.get('iteration')}, " + ("free" if st.get("released") else
             f"trained by {st.get('owner')} (updated {(time.time() - st.get('heartbeat', 0)) / 60:.0f} min ago)")
             if st else "not on the hub")
          + (f"; local copy at iteration {here}" if here >= 0 else "; no local copy"))
    if args.action == "push":
        if here < 0:
            raise SystemExit(f"No run at {run}")
        if st and int(st.get("iteration", -1)) > here and not args.force:
            raise SystemExit("The hub's copy is further along; not overwriting it (use --force to do so anyway)")
        try:
            sync.claim(take_over=args.take_over)
        except RunBusy as e:
            raise SystemExit(str(e))
        sync.remote = {f[len(sync.prefix):] for f in sync.hub.files(sync.prefix)} - set(MUTABLE) - {STATE}
        t0 = time.time()
        sync.release(here)
        if sync.failures:
            raise SystemExit("Upload failed; see the message above")
        print(f"Uploaded run '{run.name}' at iteration {here} ({time.time() - t0:.0f}s). "
              "Any trainer started with --hub ... --sync can now continue it.")
    elif args.action == "pull":
        got = sync.restore_if_newer()
        print(f"Downloaded iteration {got} to {run}" if got is not None else "The local copy is already the newest")


if __name__ == "__main__":
    main()
