"""Shared storage for distributed self-play: the trainer's current network and
the workers' games.

Layout (in a Hugging Face dataset repository, or a local folder for testing):

    nets/latest.pt                  the trainer's current network (weights only)
    nets/latest.json                {"iteration", "run", "selfplay": {...}, "time"}
    games/<worker>/nNNNN-<utc>-<samples>.npz
                                    self-play samples from a worker; NNNN is the
                                    network iteration that played them

Workers (``qzero-worker``) read the network and add game files; the trainer
(``qzero-train --hub``) adds the network every iteration, and reads and then
deletes game files. Use ``open_hub("user/name")`` for Hugging Face (token in
HF_TOKEN) or ``open_hub("dir:/some/folder")`` for a folder.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

NET_PT = "nets/latest.pt"
NET_INFO = "nets/latest.json"
GAMES = "games/"
_SHARD = re.compile(r"^games/([^/]+)/n(\d+)-(\d{8}T\d{6})-(\d+)\.npz$")


@dataclass(frozen=True)
class Shard:
    path: str  # path inside the hub
    worker: str
    net_iteration: int
    samples: int


def parse_shard(path: str) -> Optional[Shard]:
    m = _SHARD.match(path)
    if not m:
        return None
    return Shard(path, m.group(1), int(m.group(2)), int(m.group(4)))


def shard_name(worker: str, net_iteration: int, samples: int) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    safe = re.sub(r"[^A-Za-z0-9_.-]", "-", worker)[:40] or "worker"
    return f"{GAMES}{safe}/n{net_iteration:04d}-{stamp}-{samples}.npz"


class Hub:
    """Common operations; backends implement _files, _get, _put and _delete."""

    def _files(self) -> list[str]:
        raise NotImplementedError

    def _get(self, path: str, dest: Path) -> bool:
        """Copy `path` to `dest`. False if it does not exist."""
        raise NotImplementedError

    def commit(self, add: dict[str, Path], delete: list[str], message: str) -> None:
        """Add or replace files ({path in hub: local file}) and delete others, as one change."""
        raise NotImplementedError

    def _put(self, files: dict[str, Path], message: str) -> None:
        self.commit(files, [], message)

    def _delete(self, paths: list[str], message: str) -> None:
        self.commit({}, paths, message)

    def files(self, prefix: str = "") -> list[str]:
        return [f for f in self._files() if f.startswith(prefix)]

    def get(self, path: str, dest: Path) -> bool:
        return self._get(path, Path(dest))

    # -- network -------------------------------------------------------------
    def net_info(self) -> Optional[dict]:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "latest.json"
            if not self._get(NET_INFO, p):
                return None
            return json.loads(p.read_text())

    def download_net(self, dest: Path) -> bool:
        return self._get(NET_PT, Path(dest))

    def publish_net(self, pt: Path, info: dict) -> None:
        with tempfile.TemporaryDirectory() as d:
            j = Path(d) / "latest.json"
            j.write_text(json.dumps({**info, "time": time.time()}))
            self._put({NET_PT: Path(pt), NET_INFO: j}, f"Network iteration {info.get('iteration')}")

    # -- games ---------------------------------------------------------------
    def shards(self) -> list[Shard]:
        out = [parse_shard(f) for f in self._files() if f.startswith(GAMES)]
        return sorted((s for s in out if s is not None), key=lambda s: s.path)

    def upload_shard(self, local: Path, worker: str, net_iteration: int, samples: int) -> str:
        name = shard_name(worker, net_iteration, samples)
        self._put({name: Path(local)}, f"{samples} samples from {worker}")
        return name

    def download_shard(self, shard: Shard, dest: Path) -> bool:
        return self._get(shard.path, Path(dest))

    def delete_shards(self, shards: list[Shard]) -> None:
        if shards:
            self._delete([s.path for s in shards], f"Remove {len(shards)} game files used by the trainer")

    def compact(self) -> None:
        """Drop old file versions to free storage (Hugging Face keeps history)."""


class DirHub(Hub):
    """A folder (local disk, or a mounted drive) shared by trainer and workers."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def __repr__(self) -> str:
        return f"dir:{self.root}"

    def _files(self) -> list[str]:
        return [p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                if p.is_file() and not p.name.endswith(".part")]

    def _get(self, path: str, dest: Path) -> bool:
        src = self.root / path
        if not src.exists():
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest)
        return True

    def commit(self, add: dict[str, Path], delete: list[str], message: str) -> None:
        # Copy everything first, then rename, so readers never see half a file.
        staged = []
        for path, local in add.items():
            dst = self.root / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            shutil.copy(local, tmp)
            staged.append((tmp, dst))
        for tmp, dst in staged:
            os.replace(tmp, dst)
        for p in delete:
            try:
                (self.root / p).unlink()
            except FileNotFoundError:
                pass


class HfHub(Hub):
    """A Hugging Face dataset repository (private by default). Token: HF_TOKEN."""

    def __init__(self, repo: str, token: Optional[str] = None, create: bool = True):
        from huggingface_hub import HfApi
        from huggingface_hub.utils import disable_progress_bars

        # Uploads happen every iteration; per-file progress bars would bury the training log.
        disable_progress_bars()
        self.repo = repo
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.api = HfApi(token=self.token)
        if create:
            self.api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)

    def __repr__(self) -> str:
        return f"huggingface.co/datasets/{self.repo}"

    def _files(self) -> list[str]:
        return self.api.list_repo_files(self.repo, repo_type="dataset")

    def _get(self, path: str, dest: Path) -> bool:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError

        try:
            with tempfile.TemporaryDirectory() as d:
                got = hf_hub_download(self.repo, path, repo_type="dataset", token=self.token, local_dir=d)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(got, dest)
            return True
        except EntryNotFoundError:
            return False

    def commit(self, add: dict[str, Path], delete: list[str], message: str) -> None:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(local)) for p, local in add.items()]
        ops += [CommitOperationDelete(path_in_repo=p) for p in delete]
        if ops:
            self.api.create_commit(self.repo, ops, commit_message=message, repo_type="dataset")

    def compact(self) -> None:
        self.api.super_squash_history(self.repo, repo_type="dataset")


def open_hub(spec: str) -> Hub:
    """``dir:<folder>`` for a folder, otherwise a Hugging Face dataset ``user/name``."""
    if spec.startswith("dir:"):
        return DirHub(spec[4:])
    return HfHub(spec)
