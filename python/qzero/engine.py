"""Text protocol compatible with the engines behind quoridor-ai.com.

Commands (one per line / WebSocket message):

    setoption name <name> value <value>   visits, parallelism, multipv, notation,
                                          ponderlimit (visits for "go ponder"), reuse (true/false)
    setposition <h walls> / <v walls> / <p1> <p2> / <w1> <w2> / <1|2>
    makemove <move> [<move> ...]          play moves on the current position
    go                                    search until the tree has `visits` playouts, then "bestmove"
                                          (visits already in the tree from earlier searches count)
    go ponder                             search until "stop", streaming info lines
    go visits <n>                         one-off visit budget
    stop                                  stop the current search
    d                                     print the board (as log lines)
    legalmoves                            -> "legalmoves <moves...>" (used by the local board)
    isready                               -> readyok

Output:

    info playertomove <1|2> score <0..1> visits <n> depth <d> time <ms> nps <visits/s, last ~2 s>
    info multipv <k> score <0..1> visits <n> visitspct <0..1> pv <moves...>
    bestmove <move>
    log <Level>: <message>

`score` is the win probability for the side to move (the eval bar on the
site renders it from player 1's view using `playertomove`).
A JSON handshake such as {"token": "...", "version": "..."} is accepted and ignored.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Callable, Optional

from ._core import State
from .player import MctsPlayer, win_probability


MAX_PONDER_LIMIT = 5_000_000


class EngineSession:
    def __init__(
        self,
        evaluator,
        send: Callable[[str], None],
        visits: int = 800,
        batch: Optional[int] = None,
        multipv: int = 5,
        glendenning: bool = False,
        ponder_visit_limit: int = 1_000_000,
        info_interval: float = 0.3,
        memory_limit_mb: int = 4096,
    ):
        self.player = MctsPlayer(evaluator, visits=visits, batch=batch)
        # Safety net: stop growing the search tree beyond this much memory.
        self.player.searcher.set_memory_limit(memory_limit_mb * 1024 * 1024)
        self.send = send
        self.state = State()
        self.visits = visits
        self.multipv = multipv
        self.glendenning = glendenning
        self.ponder_visit_limit = ponder_visit_limit
        self.info_interval = info_interval
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def handle(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        if line.startswith("{"):
            try:
                json.loads(line)
            except ValueError:
                self.log("Warning", f"ignoring malformed handshake {line!r}")
            return
        cmd, _, rest = line.partition(" ")
        rest = rest.strip()
        try:
            if cmd == "setoption":
                self.setoption(rest)
            elif cmd == "setposition":
                self.stop()
                self.state = State.from_position(rest, glendenning=self.glendenning)
            elif cmd in ("makemove", "makemoves"):
                self.stop()
                for mv in rest.split():
                    self.state.play(mv, glendenning=self.glendenning)
            elif cmd == "newgame":
                self.stop()
                self.state = State()
            elif cmd == "go":
                self.go(rest)
            elif cmd == "stop":
                self.stop()
            elif cmd == "legalmoves":
                self.send("legalmoves " + " ".join(self.state.legal_moves(self.glendenning)))
            elif cmd == "isready":
                self.send("readyok")
            elif cmd in ("d", "print"):
                for row in self.state.pretty().rstrip().split("\n"):
                    self.log("Info", row)
                self.log("Info", "position " + self.state.to_position(self.glendenning))
            elif cmd == "quit":
                self.stop()
            else:
                self.log("Warning", f"unknown command {cmd!r}")
        except ValueError as e:
            # Deliberately not "Error": the site treats "log Error" as a dead engine.
            self.log("Warning", str(e))

    def setoption(self, rest: str) -> None:
        words = rest.split()
        try:
            name = words[words.index("name") + 1].lower()
            value = " ".join(words[words.index("value") + 1 :])
        except (ValueError, IndexError):
            self.log("Warning", f"bad setoption {rest!r}")
            return
        if name == "visits":
            self.visits = max(1, int(float(value)))
        elif name in ("parallelism", "batch"):
            self.player.batch = max(1, min(1024, int(float(value))))
        elif name == "multipv":
            self.multipv = max(1, int(value))
        elif name == "notation":
            self.glendenning = value.lower().startswith("glend")
        elif name in ("ponderlimit", "analysislimit"):
            # Visits at which "go ponder" stops (about 1.4 KB of memory per visit).
            self.ponder_visit_limit = max(1000, min(MAX_PONDER_LIMIT, int(float(value))))
        elif name == "reuse":
            self.player.reuse = value.lower() not in ("false", "0", "off", "no")
        # Other options sent by the site (display, alternative_action_threshold) are ignored.

    # ------------------------------------------------------------------
    def go(self, rest: str) -> None:
        self.stop()
        args = rest.split()
        ponder = "ponder" in args or "infinite" in args
        visits = self.visits
        if "visits" in args:
            visits = int(args[args.index("visits") + 1])
        if ponder:
            visits = self.ponder_visit_limit
        state = self.state.copy()
        if state.winner is not None or not state.legal_actions():
            self.log("Info", "game is over")
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._search, args=(state, visits, not ponder), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        t = self._thread
        if t is not None:
            self._stop.set()
            t.join()
            self._thread = None
        self._stop.clear()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def _search(self, state: State, visits: int, report_best: bool) -> None:
        start = time.monotonic()
        self._speed = None  # recent (time, visits) samples; set at the first report

        def progress(searcher):
            self._report(searcher, state, start)

        searcher = self.player.search(
            state, visits=visits, should_stop=self._stop.is_set, on_progress=progress, progress_interval=self.info_interval
        )
        if searcher.full:
            self.log("Info", f"search stopped at {searcher.visits} visits: memory limit reached")
        if report_best:
            best = searcher.best_action()
            if best is None:
                best = state.legal_actions()[0]
            from ._core import action_name

            self.send(f"bestmove {action_name(best, self.glendenning)}")

    def _current_speed(self, visits: int, start: float, window: float = 2.0) -> int:
        """Visits per second over the last ~2 s of this search (from its start until then)."""
        now = time.monotonic()
        if getattr(self, "_speed", None) is None:
            self._speed = deque([(start, self.player.start_visits)])
        samples = self._speed
        samples.append((now, visits))
        while len(samples) > 2 and samples[1][0] <= now - window:
            samples.popleft()
        t, v = samples[0]
        if now - t >= 0.5:
            return round((visits - v) / (now - t))
        return round((visits - self.player.start_visits) / (now - start)) if now > start else 0

    def _report(self, searcher, state: State, start: float) -> None:
        total = max(searcher.visits, 1)
        ms = int((time.monotonic() - start) * 1000)
        top = searcher.top_moves(k=self.multipv, glendenning=self.glendenning)
        # Headline score = value of the most visited move (like other engines report).
        q = top[0]["q"] if top and top[0]["visits"] > 0 else searcher.value
        self.send(
            f"info playertomove {state.to_move + 1} score {win_probability(q):.4f} "
            f"visits {searcher.visits} depth {searcher.depth} time {ms} "
            f"nps {self._current_speed(searcher.visits, start)}"
        )
        for k, m in enumerate(top, start=1):
            if m["visits"] == 0:
                break
            self.send(
                f"info multipv {k} score {win_probability(m['q']):.4f} visits {m['visits']} "
                f"visitspct {m['visits'] / total:.4f} pv {' '.join(m['pv'])}"
            )

    def log(self, level: str, msg: str) -> None:
        self.send(f"log {level}: {msg}")
