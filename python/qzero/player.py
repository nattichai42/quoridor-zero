"""Running a single search with a network: used by the engine server and arena."""

from __future__ import annotations

import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

import numpy as np

from ._core import Searcher, State


def _is_gpu(evaluator) -> bool:
    dev = getattr(evaluator, "device", None)
    return getattr(dev, "type", None) in ("cuda", "mps")


class MctsPlayer:
    def __init__(
        self,
        evaluator,
        visits: int = 400,
        batch: Optional[int] = None,
        cpuct: float = 1.8,
        fpu_reduction: float = 0.25,
        policy_temp: float = 1.0,
        seed: int = 0,
        reuse: bool = True,
        pipeline: Optional[bool] = None,
    ):
        """`batch`: largest number of positions per network call (default 512 on a
        GPU, 32 otherwise); the batch grows with the search tree up to this size.
        `pipeline`: prepare the next batch while the network evaluates the
        current one (default: on for GPU evaluators)."""
        self.evaluator = evaluator
        self.visits = visits
        gpu = _is_gpu(evaluator)
        self.batch = batch if batch is not None else (512 if gpu else 32)
        self.pipeline = gpu if pipeline is None else pipeline
        # Keep the part of the previous search tree that leads to the new position.
        self.reuse = reuse
        self.start_visits = 0
        self.searcher = Searcher(cpuct=cpuct, fpu_reduction=fpu_reduction, policy_temp=policy_temp, seed=seed)
        self._pool = None

    def effective_batch(self, target: int, tree_visits: int = 0) -> int:
        """Leaves per network call.

        Big batches use the GPU well, but each leaf in a batch is chosen without
        knowing the others' results (virtual loss), so a batch should stay small
        relative to the tree: about 2*sqrt(visits). Long searches start bigger,
        like Ishtar's Medium/Long settings: the smallest batch is about 1 per 400
        visits of the budget (8 for quick moves, 256 for 100k+ visits), since the
        first few thousand visits matter little in a search that long. Capped by
        `batch` and by 2*sqrt(budget)."""
        by_target = int(math.sqrt(max(target, 1)) * 2)
        floor = min(256, max(8, target // 400))
        by_tree = max(floor, int(math.sqrt(max(tree_visits, 1)) * 2))
        return max(1, min(self.batch, by_target, by_tree))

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
        position that was already explored returns sooner. With pipelining, two
        batches are in flight: the next one is prepared (Rust, on this thread)
        while the network evaluates the previous one (helper thread).
        """
        s = self.searcher
        # Visits carried over from earlier searches (tree reuse); speed counts only new ones.
        self.start_visits = s.set_position(state, reuse=self.reuse)
        if state.winner is not None:
            return s
        target = self.visits if visits is None else visits
        unlimited = target <= 0
        start = last = time.monotonic()
        stalls = 0
        inflight: deque = deque()  # futures (pipelined) or ready results, oldest first
        if self.pipeline and self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qzero-eval")

        def apply_oldest() -> None:
            item = inflight.popleft()
            logits, values = item.result() if hasattr(item, "result") else item
            s.apply(logits, values)

        while unlimited or s.visits < target:
            if should_stop is not None and should_stop():
                break
            if max_seconds is not None and time.monotonic() - start > max_seconds:
                break
            if s.full:
                break  # memory limit reached
            before = s.visits
            outstanding = s.pending  # leaves already in flight count towards the budget
            remaining = 10**9 if unlimited else target - s.visits - outstanding
            planes = (
                s.prepare(min(self.effective_batch(10_000_000 if unlimited else target, s.visits), remaining))
                if remaining > 0
                else np.zeros((0,))
            )
            if len(planes):
                if self.pipeline:
                    inflight.append(self._pool.submit(self.evaluator, planes))
                    if len(inflight) >= 2:
                        apply_oldest()
                else:
                    s.apply(*self.evaluator(planes))
            elif inflight:
                apply_oldest()
            elif s.visits == before:
                stalls += 1
                if stalls > 3:
                    break  # nothing left to search (e.g. every line is decided)
            now = time.monotonic()
            if on_progress is not None and now - last >= progress_interval:
                on_progress(s)
                last = now
        while inflight:  # keep the tree consistent: apply everything handed out
            apply_oldest()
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
