"""Graceful stop requests for long training runs.

A stop request makes the trainer finish the iteration in progress early: it
keeps the self-play games played so far, trains on them, saves a checkpoint and
exits normally. Nothing is lost, and rerunning the same command resumes.

Ways to ask for a stop:

* Ctrl+C / SIGTERM (a second Ctrl+C aborts immediately);
* creating the file `<run>/STOP` (deleted again once honoured);
* changing the text of a file at `--stop-url`, e.g. `control/STOP` in the GitHub
  repository. The text seen at start-up is the baseline; any later change, or
  the file appearing, is a stop request. This is the way to stop a Kaggle
  "Save & Run All" session without losing its output.
"""

from __future__ import annotations

import signal
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional


MISSING = object()  # the URL answered "not found"


def fetch_text(url: str, timeout: float = 10.0):
    """Text at `url`; MISSING if the server says it does not exist; None if unreachable."""
    import urllib.error

    try:
        sep = "&" if "?" in url else "?"
        req = urllib.request.Request(f"{url}{sep}t={int(time.time())}", headers={"Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(4096).decode("utf-8", "replace").strip()
    except urllib.error.HTTPError as e:
        return MISSING if e.code == 404 else None
    except Exception:
        return None


class StopControl:
    def __init__(self, stop_file: Optional[Path] = None, stop_url: Optional[str] = None,
                 poll_seconds: Optional[float] = None, handle_signals: bool = True):
        import os

        if poll_seconds is None:
            poll_seconds = float(os.environ.get("QZ_STOP_POLL_SECONDS", "120"))
        self.stop_file = Path(stop_file) if stop_file else None
        self.stop_url = stop_url
        self.poll_seconds = poll_seconds
        self.reason: Optional[str] = None
        self._last_poll = time.monotonic()
        # None = not known yet (unreachable at start); set by the first answer.
        self._baseline = fetch_text(stop_url) if stop_url else None
        if self.stop_file is not None and self.stop_file.exists():
            # A leftover request from a previous run should not stop this one.
            self.stop_file.unlink()
        self._signals = 0
        if handle_signals and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, self._on_signal)
            try:
                signal.signal(signal.SIGTERM, self._on_signal)
            except (ValueError, OSError):
                pass

    def _on_signal(self, signum, frame) -> None:
        self._signals += 1
        if self._signals > 1:
            raise KeyboardInterrupt
        self.request(f"signal {signal.Signals(signum).name} (press Ctrl+C again to abort immediately)")

    def request(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason
            print(f"\nStop requested: {reason}. Finishing the current iteration early and saving...", flush=True)

    def check(self) -> bool:
        """True once a stop was requested. Cheap: the URL is polled at most every `poll_seconds`."""
        if self.reason is not None:
            return True
        if self.stop_file is not None and self.stop_file.exists():
            try:
                self.stop_file.unlink()
            except OSError:
                pass
            self.request(f"file {self.stop_file}")
        elif self.stop_url and time.monotonic() - self._last_poll >= self.poll_seconds:
            self._last_poll = time.monotonic()
            text = fetch_text(self.stop_url)
            if text is None:
                pass  # unreachable right now: try again later
            elif self._baseline is None:
                self._baseline = text
            elif text is not MISSING and text != self._baseline:
                self.request(f"{self.stop_url} changed")
        return self.reason is not None
