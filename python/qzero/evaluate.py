"""Play matches between checkpoints and/or the classic alpha-beta baseline.

Examples:
    qzero-eval --a runs/main/latest.pt --b heuristic:2 --games 40 --visits 200
    qzero-eval --a runs/main/iter_0050.pt --b runs/main/iter_0020.pt --games 100
"""

from __future__ import annotations

import argparse
import math
from typing import Callable

import numpy as np

from ._core import State
from .net import Evaluator, UniformEvaluator
from .player import MctsPlayer

Policy = Callable[[State, int, np.random.Generator], int]


def make_policy(spec: str, visits: int, device: str = "auto", batch: int = 16, random_plies: int = 2) -> Policy:
    """Build a move-picking function from a spec.

    * ``heuristic:<depth>`` - alpha-beta on shortest-path difference;
    * ``uniform`` - MCTS with a uniform policy and zero value;
    * anything else - path to a checkpoint.
    """
    if spec.startswith("heuristic"):
        depth = int(spec.split(":")[1]) if ":" in spec else 1

        def heuristic(state: State, ply: int, rng: np.random.Generator) -> int:
            noise = 0.6 if ply < random_plies else 0.01
            return state.heuristic_move(depth=depth, noise=noise, seed=int(rng.integers(1 << 62)))

        return heuristic

    evaluator = UniformEvaluator() if spec == "uniform" else Evaluator.from_checkpoint(spec, device)
    player = MctsPlayer(evaluator, visits=visits, batch=batch)

    def mcts(state: State, ply: int, rng: np.random.Generator) -> int:
        return player.choose(state, temperature=1.0 if ply < random_plies else 0.0, rng=rng)

    return mcts


def play_game(p0: Policy, p1: Policy, rng: np.random.Generator, max_plies: int = 250) -> tuple[int | None, int]:
    st = State()
    players = (p0, p1)
    while st.winner is None and st.ply < max_plies:
        if not st.legal_actions():
            return 1 - st.to_move, st.ply
        st.play(players[st.to_move](st, st.ply, rng))
    return st.winner, st.ply


def match(a: Policy, b: Policy, games: int, seed: int = 0, verbose: bool = False) -> dict:
    """Play `games` games, alternating who moves first. Returns A's score."""
    rng = np.random.default_rng(seed)
    wins = losses = draws = 0
    plies = []
    for g in range(games):
        a_first = g % 2 == 0
        winner, n = play_game(a, b, rng) if a_first else play_game(b, a, rng)
        plies.append(n)
        if winner is None:
            draws += 1
        elif (winner == 0) == a_first:
            wins += 1
        else:
            losses += 1
        if verbose:
            print(f"game {g + 1}/{games}: A {'first' if a_first else 'second'}, winner P{'-' if winner is None else winner + 1}, {n} plies  [A {wins}-{losses}-{draws}]", flush=True)
    score = (wins + 0.5 * draws) / max(games, 1)
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score": score,
        "elo": elo_diff(score),
        "avg_plies": float(np.mean(plies)) if plies else 0.0,
    }


def elo_diff(score: float) -> float:
    s = min(max(score, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / s - 1.0)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="checkpoint path, 'uniform' or 'heuristic:<depth>'")
    ap.add_argument("--b", default="heuristic:2")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--visits", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    a = make_policy(args.a, args.visits, args.device, args.batch)
    b = make_policy(args.b, args.visits, args.device, args.batch)
    r = match(a, b, args.games, args.seed, verbose=True)
    print(f"A score {r['score']:.3f} ({r['wins']}W {r['losses']}L {r['draws']}D), Elo diff {r['elo']:+.0f}, avg {r['avg_plies']:.0f} plies")


if __name__ == "__main__":
    main()
