"""Running a single search with a network: used by the engine server and arena."""

from __future__ import annotations

import math
import time
from typing import Callable, Optional

import numpy as np

from ._core import Searcher, State


class MctsPlayer:
    def __init__(
        self,
        evaluator,
        visits: int = 400,
        batch: int = 32,
        cpuct: float = 1.8,
        fpu_reduction: float = 0.25,
        policy_temp: float = 1.0,
        seed: int = 0,
        reuse: bool = True,
    ):
        self.evaluator = evaluator
        self.visits = visits
        self.batch = batch
        # Keep the part of the previous search tree that leads to the new position.
        self.reuse = reuse
        self.start_visits = 0
        self.searcher = Searcher(cpuct=cpuct, fpu_reduction=fpu_reduction, policy_temp=policy_temp, seed=seed)

    def effective_batch(self, visits: int) -> int:
        # Large batches with few visits make virtual loss distort the search.
        return max(1, min(self.batch, int(math.sqrt(max(visits, 1)) * 2)))

    def search(
        self,
        state: State,
        visits: Optional[int] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        on_progress: Optional[Callable[[Searcher], None]] = None,
        progress_interval: float = 0.25,
        max_seconds: Optional[float] = None,
    ) -> Searcher:
        """Search `state` until the tree holds `visits` playouts or `should_stop()` is true.

        With tree reuse, playouts carried over from earlier searches count, so a
        position that was already explored returns sooner.
        """
        s = self.searcher
        # Visits carried over from earlier searches (tree reuse); speed counts only new ones.
        self.start_visits = s.set_position(state, reuse=self.reuse)
        if state.winner is not None:
            return s
        target = self.visits if visits is None else visits
        start = last = time.monotonic()
        stalls = 0
        while target <= 0 or s.visits < target:
            if should_stop is not None and should_stop():
                break
            if max_seconds is not None and time.monotonic() - start > max_seconds:
                break
            if s.full:
                break  # memory limit reached
            before = s.visits
            remaining = (target - s.visits) if target > 0 else self.batch
            planes = s.prepare(min(self.effective_batch(target if target > 0 else 10**9), max(1, remaining)))
            if len(planes):
                logits, values = self.evaluator(planes)
                s.apply(logits, values)
            elif s.visits == before:
                stalls += 1
                if stalls > 3:
                    break  # nothing left to search (e.g. every line is decided)
            now = time.monotonic()
            if on_progress is not None and now - last >= progress_interval:
                on_progress(s)
                last = now
        if on_progress is not None:
            on_progress(s)
        return s

    def choose(self, state: State, visits: Optional[int] = None, temperature: float = 0.0, rng=None) -> int:
        s = self.search(state, visits)
        moves = s.top_moves(k=300)
        if not moves:
            legal = state.legal_actions()
            return legal[0]
        if temperature > 0 and len(moves) > 1:
            rng = rng or np.random.default_rng()
            w = np.array([m["visits"] for m in moves], dtype=np.float64) ** (1.0 / temperature)
            if w.sum() > 0:
                return int(moves[rng.choice(len(moves), p=w / w.sum())]["action"])
        return int(moves[0]["action"])


def win_probability(q: float) -> float:
    """Map a value in [-1, 1] to a win probability in [0, 1]."""
    return float(min(1.0, max(0.0, (q + 1.0) / 2.0)))
