# QZero — an AlphaZero-style Quoridor engine

A from-scratch Quoridor engine built the same way as the strong engines on
[quoridor-ai.com](https://quoridor-ai.netlify.app/): a neural network that
learns only by playing against itself, guided by Monte Carlo tree search.

* **Rust core** (`src/`): rules, move generation, PUCT tree search with
  virtual loss, and a batched self-play driver that runs hundreds of games in
  parallel across CPU cores.
* **Python / PyTorch** (`python/qzero/`): the residual network, the training
  loop, evaluation matches, and an engine server.
* **Engine server**: speaks the same text protocol as the quoridor-ai.com
  engines (`setposition`, `go`, `go ponder`, `info … pv …`, `bestmove`) over
  WebSocket or stdin, and serves a local analysis board.

```
            ┌──────────── Rust (qzero._core) ────────────┐
self-play:  │ N games × search tree ── leaves ──┐        │
            │        ▲                          ▼        │
            │   priors + value            input planes   │
            └────────┼──────────────────────────┼────────┘
                     │      Python / PyTorch    │
                     └──── network (GPU) ◄──────┘
   finished games ─► replay buffer ─► SGD ─► new network ─► self-play …
```

## Quick start

Needs Python ≥ 3.9 and a Rust toolchain (`scripts/setup.sh` installs Rust if missing).

```bash
bash scripts/setup.sh
```

```bash
source .venv/bin/activate
```

Run the tests:

```bash
cargo test --release --no-default-features
```

```bash
python -m pytest -q tests
```

## Training

Training is one command. It runs in a directory that holds the config,
checkpoints, self-play data and a metrics log; rerunning the same command
resumes where it stopped.

```bash
qzero-train --run runs/main --preset gpu
```

Presets (override any value with a flag, e.g. `--games 2048 --full-visits 600`):

| Preset | Network | Parallel games | Visits (full / fast) | Samples per iteration | Meant for |
|---|---|---|---|---|---|
| `cpu` | 4 blocks × 48 | 128 | 96 / 24 | 3,000 | sanity checks, laptops |
| `gpu` | 10 × 128 | 1,024 | 400 / 80 | 40,000 | one GPU (RTX 3090/4090, L4, A10…) |
| `large` | 15 × 192 | 2,048 | 600 / 100 | 100,000 | long runs on A100/H100 |

Each iteration prints a line like:

```
iter 12: 96 games (avg 71 plies, capped 0%), policy 1.912 (target entropy 1.401), value 0.402, 7,100 evals/s, 52s | vs heuristic:2: 15W 5L 0D (Elo +191)
```

* **evals/s** — network evaluations per second during self-play; the main
  throughput number. On a GPU, raise `--games` until it stops increasing.
* **vs heuristic:2** — every `--eval-every` iterations the current network
  plays a fixed alpha-beta opponent; a rising Elo means it is learning. Once
  that opponent is beaten consistently, compare checkpoints against each other
  instead (see below).
* Everything is also appended to `runs/<name>/log.jsonl`.

Run directory layout:

```
runs/main/config.json        settings (architecture fixed per run)
runs/main/latest.pt          newest network + optimizer state
runs/main/iter_0010.pt       snapshots every --snapshot-every iterations
runs/main/bootstrap.pt       network after the warm start
runs/main/data/iter_*.npz    self-play samples (reloaded on resume)
runs/main/log.jsonl          per-iteration metrics
```

### How strong will it get, and how long does it take?

Nobody can promise "as strong as Ishtar": that depends on compute, network
size and tuning, and Ishtar's own training budget is not public. What this
code gives you is the full recipe. Strength grows with the total number of
self-play games, roughly logarithmically, so:

* hours on one GPU — clearly stronger than casual players;
* days on one GPU — strong; this is where you compare against other engines;
* beyond that — scale up (`--preset large`, more games and visits).

Measure progress instead of guessing: run `qzero-eval` between snapshots
(e.g. `iter_0100.pt` vs `iter_0050.pt`). When newer snapshots stop winning,
increase network size or visits.

### Training tricks used (and how to turn them off)

* **Warm start** (`--bootstrap-games 1000`): before self-play, the network
  briefly imitates games of a simple shortest-path player. A random network
  otherwise wanders for a long time before games end decisively. Use
  `--bootstrap-games 0` for a strictly tabula-rasa run.
* **Ply cap adjudication**: games longer than `--max-plies` (200) are given to
  the player ahead in the pawn race (counting walls in hand) instead of being
  drawn. Disable with `--no-adjudicate`.
* **Playout cap randomisation** (KataGo): 25% of moves get a full search with
  Dirichlet noise and become training samples; the rest get a cheap search and
  only advance the game. More games for the same compute.
* **Value target blending**: the value target is `0.75 × game result + 0.25 ×
  root search value` (`--q-weight`), which reduces noise early on.
* **Mirror augmentation**: half of each batch is mirrored left-right.
* **Helpful input features**: besides pawns, walls and wall counts, the network
  sees each player's shortest-path distance map and the masks of legal pawn
  moves and wall placements (12 planes of 9×9).

## Evaluating

```bash
qzero-eval --a runs/main/latest.pt --b heuristic:2 --games 40 --visits 200
```

```bash
qzero-eval --a runs/main/iter_0100.pt --b runs/main/iter_0050.pt --games 100
```

`--a/--b` accept a checkpoint, `heuristic:<depth>` (alpha-beta) or `uniform`
(search with no network). Games alternate colours; the first two plies are
sampled for variety. The result includes an Elo difference estimate.

## Analysis board and engine server

```bash
qzero-engine --model runs/main/latest.pt
```

Then open <http://127.0.0.1:8765/>:

* click a green square to move; hover between squares to place a wall (Shift
  switches horizontal/vertical);
* **Analyze** searches continuously and shows the win probability, visits,
  depth and the top lines (click a line to play its first move);
* **Engine plays** lets the engine take a side; **Visits/move** sets its strength;
* the position box takes and shows the quoridor-ai.com position format.

The same server is a drop-in engine endpoint: connect any client to
`ws://127.0.0.1:8765/` and send the protocol below. Use `--stdio` to speak it
on stdin/stdout instead, and `--notation glendenning` if your client sends
Glendenning wall coordinates (as quoridor-ai.com does for Ishtar).

quoridor-ai.com itself has its engine addresses built into the page, so it
cannot be pointed at this server; use the local board instead.

### Protocol

| Command | Meaning |
|---|---|
| `setoption name visits value 3200` | visits for the next `go` |
| `setoption name parallelism value 32` | leaves per network batch |
| `setoption name multipv value 5` | number of lines reported |
| `setoption name notation value glendenning` | wall notation (`official` default) |
| `setposition e3d5 / f6 / e2 e8 / 8 9 / 1` | h walls / v walls / pawns / walls left / player to move |
| `makemove e2 e3h` | play moves on the current position |
| `go` · `go visits 500` | search, then `bestmove <move>` |
| `go ponder` … `stop` | search until stopped, streaming `info` |
| `legalmoves` | `legalmoves <moves…>` |
| `d` | board as `log Info:` lines |

Output: `info playertomove 1 score 0.6120 visits 4096 depth 14 time 850`,
`info multipv 1 score 0.6120 visits 2100 visitspct 0.5127 pv e2 e8 e3 …`,
`bestmove e2`. `score` is the win probability of the side to move.

### Notation

Squares are `a1`–`i9`; player 1 starts on e1 and races to rank 9. A wall is
named after the square at its lower-left plus `h`/`v`: `e3h` blocks e3↔e4 and
f3↔f4; `e3v` blocks e3↔f3 and e4↔f4. Glendenning notation is the same with
the rank one higher (`e4h`).

## Python API

```python
import qzero
from qzero.net import Evaluator
from qzero.player import MctsPlayer

st = qzero.State()
st.play("e2"); st.play("e8"); st.play("e3h")
print(st)                       # ASCII board
print(st.legal_moves()[:5])

player = MctsPlayer(Evaluator.from_checkpoint("runs/main/latest.pt"), visits=800)
search = player.search(st)
for m in search.top_moves(3):
    print(m["move"], m["visits"], round((m["q"] + 1) / 2, 3), " ".join(m["pv"]))
```

## Code map

| File | What it does |
|---|---|
| `src/game.rs` | rules, fast wall legality, distance maps, network input encoding, notation |
| `src/mcts.rs` | PUCT tree with virtual loss, FPU, Dirichlet noise, 8-byte edges |
| `src/selfplay.rs` | batched self-play (rayon), playout cap randomisation, single-position `Searcher` |
| `src/baseline.rs` | alpha-beta baseline opponent |
| `src/py.rs` | Python bindings |
| `python/qzero/net.py` | residual network with global-pooling bias, mirror augmentation, checkpoints |
| `python/qzero/train.py` | training loop, replay buffer, warm start |
| `python/qzero/evaluate.py` | matches and Elo estimates |
| `python/qzero/engine.py`, `server.py` | protocol and WebSocket/stdio server |
| `python/qzero/web/index.html` | local analysis board |
