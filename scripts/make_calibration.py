"""Build web/calibration.npz: realistic positions used to calibrate the 8-bit
website network and to check the website networks' accuracy.

    python scripts/make_calibration.py --model models/kaggle-main-iter26.pt
"""

import argparse

import numpy as np

import qzero
from qzero.net import Evaluator
from qzero.player import MctsPlayer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--visits", type=int, default=48)
    ap.add_argument("--random", type=int, default=200)
    ap.add_argument("--out", default="web/calibration.npz")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    planes = []
    player = MctsPlayer(Evaluator.from_checkpoint(args.model, "cpu"), visits=args.visits, batch=16)
    for g in range(args.games):
        st = qzero.State()
        while st.winner is None and st.ply < 160 and st.legal_actions():
            planes.append(st.encode())
            st.play(player.choose(st, temperature=1.0 if st.ply < 10 else 0.0, rng=rng))
        print(f"game {g + 1}/{args.games}: {st.ply} plies, {len(planes)} positions", flush=True)
    for _ in range(args.random):  # odd positions too: random play with many walls
        st = qzero.State()
        for _ in range(int(rng.integers(5, 60))):
            legal = st.legal_actions()
            if not legal or st.winner is not None:
                break
            st.play(int(legal[rng.integers(len(legal))]))
        if st.winner is None and st.legal_actions():
            planes.append(st.encode())
    x = np.stack(planes).astype(np.float16)
    np.savez_compressed(args.out, planes=x)
    print(f"wrote {args.out}: {len(x)} positions")


if __name__ == "__main__":
    main()
