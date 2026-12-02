"""Publish better networks to GitHub Releases while training runs.

With ``qzero-train --publish-repo owner/repo`` and a GitHub token in the
environment (GITHUB_TOKEN or QZ_GITHUB_TOKEN), every ``--publish-every``
iterations the training network plays a short match against the last published
network. If it scores at least ``--publish-threshold`` it is published as a new
release ``net-<run>-iterNNNN`` with two files:

    model.onnx   the network for the website (and onnxruntime)
    qzero.pt     the network for qzero-engine / qzero-eval

The website rebuilds itself from the newest such release, and the newest
network can always be downloaded from

    https://github.com/<owner>/<repo>/releases/latest/download/qzero.pt

Only the newest ``--publish-keep`` network releases are kept. A failed upload
never stops training: it is logged and tried again at the next check.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

API = "https://api.github.com"
TAG_PREFIX = "net-"


def github_token() -> str:
    return os.environ.get("QZ_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""


class GitHub:
    """The few GitHub REST calls needed for releases (standard library only)."""

    def __init__(self, repo: str, token: str = "", timeout: float = 300.0):
        self.repo = repo
        self.token = token
        self.timeout = timeout

    def _request(self, method: str, url: str, data=None, content_type: str | None = None,
                 accept: str = "application/vnd.github+json") -> bytes:
        body = json.dumps(data).encode() if isinstance(data, (dict, list)) else data
        req = urllib.request.Request(url, data=body, method=method)
        req.add_header("Accept", accept)
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        req.add_header("User-Agent", "qzero-publisher")
        if content_type or isinstance(data, (dict, list)):
            req.add_header("Content-Type", content_type or "application/json")
        if self.token:
            # Not forwarded on redirects (asset downloads redirect to storage that
            # rejects a second credential).
            req.add_unredirected_header("Authorization", f"Bearer {self.token}")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return r.read()

    def _json(self, method: str, path: str, data=None):
        raw = self._request(method, f"{API}/repos/{self.repo}{path}", data)
        return json.loads(raw) if raw else None

    def net_releases(self) -> list[dict]:
        """Network releases, newest first."""
        rels = self._json("GET", "/releases?per_page=100") or []
        rels = [r for r in rels if r.get("tag_name", "").startswith(TAG_PREFIX) and not r.get("draft")]
        # Publication time: `created_at` is the tagged commit's date, shared by
        # every release made from the same commit.
        return sorted(rels, key=lambda r: r.get("published_at") or r.get("created_at", ""), reverse=True)

    def create_release(self, tag: str, name: str, body: str) -> dict:
        return self._json("POST", "/releases", {"tag_name": tag, "name": name, "body": body, "make_latest": "true"})

    def upload_asset(self, release: dict, path: Path, name: str) -> dict:
        url = release["upload_url"].split("{")[0] + f"?name={name}"
        raw = self._request("POST", url, path.read_bytes(), content_type="application/octet-stream")
        return json.loads(raw)

    def delete_release(self, release: dict) -> None:
        self._json("DELETE", f"/releases/{release['id']}")
        try:
            self._json("DELETE", f"/git/refs/tags/{release['tag_name']}")
        except urllib.error.HTTPError:
            pass  # tag already gone

    def download_asset(self, release: dict, name: str, dest: Path) -> bool:
        for a in release.get("assets", []):
            if a.get("name") == name:
                data = self._request("GET", a["url"], accept="application/octet-stream")
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
                return True
        return False


class Publisher:
    """Decides when a training network is better and publishes it."""

    def __init__(self, repo: str, run: Path, token: str | None = None, games: int = 40, visits: int = 200,
                 threshold: float = 0.55, keep: int = 10, log: Callable[[str], None] = print,
                 github: Optional[GitHub] = None):
        self.gh = github or GitHub(repo, github_token() if token is None else token)
        self.run = Path(run)
        self.games = games
        self.visits = visits
        self.threshold = threshold
        self.keep = keep
        self.log = log
        self.dir = self.run / "publish"
        self.best = self.dir / "best.pt"  # the last published network (the one to beat)
        self.best_info = self.dir / "best.json"

    def _baseline(self) -> Optional[str]:
        """Path to the network to beat, fetching the newest release if needed. None: nothing published yet."""
        if self.best.exists():
            return str(self.best)
        self.dir.mkdir(parents=True, exist_ok=True)
        for rel in self.gh.net_releases():
            if self.gh.download_asset(rel, "qzero.pt", self.best):
                self.best_info.write_text(json.dumps({"tag": rel["tag_name"]}))
                self.log(f"Publishing: the network to beat is {rel['tag_name']} (newest release)")
                return str(self.best)
        return None

    def best_tag(self) -> str:
        try:
            return json.loads(self.best_info.read_text()).get("tag", "?")
        except (OSError, ValueError):
            return "?"

    def gate(self, model, device, seed: int) -> dict:
        """Match of the training network against the last published one (A = training network)."""
        from .evaluate import match
        from .net import Evaluator, load_model
        from .player import MctsPlayer

        base, _ = load_model(self.best, device)
        players = [MctsPlayer(Evaluator(m, device), visits=self.visits, batch=16, seed=seed + i)
                   for i, m in enumerate((model, base))]

        def policy(p):
            return lambda state, ply, rng: p.choose(state, temperature=1.0 if ply < 2 else 0.0, rng=rng)

        return match(policy(players[0]), policy(players[1]), self.games, seed=seed)

    def maybe_publish(self, model, device, iteration: int, config: dict, stats: dict | None = None) -> dict:
        """Gate and, if better, publish. Returns a record for the training log."""
        from .export import export
        from .net import save_checkpoint

        t0 = time.time()
        baseline = self._baseline()
        record: dict = {"published": None}
        if baseline is not None:
            r = self.gate(model, device, seed=iteration)
            record.update(vs=self.best_tag(), wins=r["wins"], losses=r["losses"], draws=r["draws"],
                          score=r["score"], elo=r["elo"])
            if r["score"] < self.threshold:
                record["seconds"] = time.time() - t0
                return record
        tag = f"{TAG_PREFIX}{self.run.name}-iter{iteration:04d}"
        stage = self.dir / "stage"
        stage.mkdir(parents=True, exist_ok=True)
        pt = stage / "qzero.pt"
        save_checkpoint(pt, model, iteration=iteration, config=config)
        onnx_path = export(str(pt), str(stage / "model.onnx"))

        lines = [f"Network from run `{self.run.name}`, training iteration {iteration}."]
        if baseline is not None:
            lines.append(f"Beat {record['vs']}: {record['wins']} wins, {record['losses']} losses, {record['draws']} draws "
                         f"({record['score']:.0%}, Elo {record['elo']:+.0f}) over {self.games} games at {self.visits} visits.")
        else:
            lines.append("First published network (nothing to compare against).")
        if stats:
            lines.append("")
            lines += [f"- {k}: {v}" for k, v in stats.items()]
        lines += ["", "Files: `model.onnx` (website, onnxruntime) and `qzero.pt` (qzero-engine, qzero-eval)."]
        title = f"Network {self.run.name} iteration {iteration}"
        try:
            rel = self.gh.create_release(tag, title, "\n".join(lines))
        except urllib.error.HTTPError as e:
            if e.code != 422:  # 422: the tag exists (e.g. a run restarted from an older checkpoint)
                raise
            tag = f"{tag}-{time.strftime('%Y%m%d%H%M%S', time.gmtime())}"
            rel = self.gh.create_release(tag, title, "\n".join(lines))
        self.gh.upload_asset(rel, onnx_path, "model.onnx")
        self.gh.upload_asset(rel, pt, "qzero.pt")
        # This is now the network to beat.
        shutil.copy(pt, self.best.with_suffix(".tmp"))
        os.replace(self.best.with_suffix(".tmp"), self.best)
        self.best_info.write_text(json.dumps({"tag": tag, "iteration": iteration}))
        record["published"] = tag
        record["url"] = rel.get("html_url")
        self._prune(keep_tag=tag)
        record["seconds"] = time.time() - t0
        return record

    def _prune(self, keep_tag: str) -> None:
        try:
            for rel in self.gh.net_releases()[self.keep:]:
                if rel["tag_name"] != keep_tag:
                    self.gh.delete_release(rel)
        except Exception as e:  # pruning is housekeeping only
            self.log(f"Publishing: could not remove old releases ({e})")
