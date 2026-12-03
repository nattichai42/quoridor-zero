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

### Updating

The Rust core is compiled, so after pulling new code rebuild it before running anything:

```bash
git pull && maturin develop --release
```

If you forget, `import qzero` stops with a message saying exactly this.

## Try it right away

Two networks are included, so the analysis board works before you train anything:

* `models/kaggle-main-iter26.pt`: 10×128, 26 iterations (~62k self-play games) on Kaggle's free T4;
  this is the one on the website;
* `models/qzero-cpu-iter30.pt`: the tiny 4×48 network from the CPU reference run.

```bash
qzero-engine --model models/kaggle-main-iter26.pt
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
iter 27: 178 games (avg 69 plies, capped 0%), policy 1.846 (target entropy 1.357), value 0.335, 7,010 evals/s, 92s | vs heuristic:2: 15W 4L 1D (Elo +215)
```

* **evals/s** — network evaluations per second during self-play; the main
  throughput number. On a GPU, raise `--games` until it stops increasing.
* **time: net X% / search Y%** — where self-play time goes. Mostly *net* means the GPU is the
  bottleneck (more or faster GPUs help); mostly *search* means the CPU is (more CPU cores help).
  `GPU busy` is shown when NVML is available (`pip install nvidia-ml-py`).
* **Inference mode** — at startup on CUDA the trainer times mixed precision (`autocast`) against
  `fp16` (batch norm folded into the convolutions, 16-bit weights, channels-last layout), checks
  both against fp32 and keeps the faster (`Choosing inference mode:` in the log). Force one with
  `--infer-mode autocast|fp16|fp32`.
* **Multiple GPUs** — self-play uses every visible GPU (`--gpus N` to limit), with `--games` parallel
  games per GPU; training itself runs on the first GPU.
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

### Stopping and resuming

Training can stop at any moment without losing work. It ends the current iteration early, keeps
the self-play games finished so far, trains on them, saves and exits. Rerunning the same command
resumes. To ask for a stop:

* press **Ctrl+C** once (twice aborts immediately), or create the file `runs/<name>/STOP`;
* for remote sessions (Kaggle): start with `--stop-url <url of a text file>` and change that file's
  text. The Kaggle notebook watches [`control/STOP`](control/STOP) in this repository.

With `--max-hours H` the last iteration is shortened to fit in H hours instead of being skipped.

### Free training on Kaggle

[`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) trains on Kaggle's free GPU
(about 30 GPU hours per week) and continues the same run across sessions:

1. On Kaggle: **Create → New Notebook → File → Import Notebook**, and import the notebook's GitHub URL
   or upload the file.
2. Session options: **Accelerator** `GPU T4 x2` or `GPU P100`; **Internet** on (needs a phone-verified account).
3. **Save Version → Save & Run All (Commit)**. It trains for `MAX_HOURS` (8.5 by default) in the
   background, then saves the run and `models/<run>-latest.pt` as the version's output.
4. Next session: **Add Input → Your Work → Notebooks →** this notebook, then commit again; it resumes.
5. To end a session early **without losing its progress**, don't press Kaggle's Stop button (a cancelled
   version keeps no output): edit [`control/STOP`](control/STOP) on GitHub instead (see above).

The trainer flags that make this work are usable anywhere: `--max-hours H` stops after the last iteration
that fits in H hours, and `--prune-data` deletes self-play files that have left the replay window.

### Publishing better networks while training

With a GitHub token, a run publishes each network that beats the previous one as a
[GitHub release](https://github.com/nattichai42/quoridor-zero/releases), during the session:

```bash
QZ_GITHUB_TOKEN=... qzero-train --run runs/main --publish-repo nattichai42/quoridor-zero
```

* every `--publish-every` iterations (5) the training network plays `--publish-games` games (40) against
  the last published network and is published if it scores `--publish-threshold` (55%) or more;
* a release `net-<run>-iterNNNN` holds `model.onnx` (website) and `qzero.pt` (engine, evaluation); only
  the newest `--publish-keep` (10) are kept;
* each release rebuilds the website with that network (its name shows in the status line);
* a failed upload is logged and retried at the next check; it never stops training.

The Kaggle notebook does this when it has a `GITHUB_TOKEN` secret (setup steps are at the top of
the notebook), and checks the session's final network once more before it ends. Use a fine-grained
token limited to this repository with **Contents: Read and write** only.

The newest network is always at the same address:

```bash
curl -L -o qzero.pt https://github.com/nattichai42/quoridor-zero/releases/latest/download/qzero.pt
```

```bash
qzero-engine --model qzero.pt
```

### Distributed self-play (Colab, your Mac, friends)

Self-play is the slow part, and games from any machine can feed one trainer. Workers play with the
trainer's current network and upload their games to a shared, private Hugging Face dataset; the
trainer adds them to its own every iteration (and plays correspondingly fewer itself), and shares
each new network with the workers.

1. Create a free Hugging Face account and a **Write** access token (Settings → Access Tokens).
2. Trainer: `HF_TOKEN=... qzero-train --run runs/main --hub <hf-user>/qzero-selfplay`. In the Kaggle
   notebook: add the `HF_TOKEN` secret and set `HUB_REPO`.
3. Workers, with the same name:
   * **Colab**: open [`notebooks/colab_worker.ipynb`](notebooks/colab_worker.ipynb) (GitHub →
     *Open in Colab*, or File → Upload notebook), choose a T4 GPU, add the `HF_TOKEN` secret, set
     `HUB_REPO`, Run all;
   * **any computer** (Mac, Linux, Windows; uses the GPU if there is one):

     ```bash
     pip install huggingface_hub
     ```

     ```bash
     HF_TOKEN=... qzero-worker --hub <hf-user>/qzero-selfplay
     ```

Workers upload every 10 minutes (`--upload-minutes`) and then switch to the newest network. The
trainer ignores games from networks more than 10 iterations old (`--hub-max-stale`) and deletes
the game files it has used. Each side keeps working if the other is not running: a worker waits for
a first network (or shares one with `--init-model`), and a trainer without workers trains alone.
For testing, `--hub dir:<folder>` uses a folder instead of Hugging Face.

### A portable run: continue on Kaggle, Colab or any computer

With `--hub <repo> --sync` the whole run (checkpoint with optimizer state, settings, log, the
self-play data in the replay window, recent snapshots) is also kept on the hub, updated in the
background after every iteration. A trainer started anywhere with the same run name first downloads
that copy if it is newer than its own, then continues:

```bash
HF_TOKEN=... qzero-train --run runs/main --hub <hf-user>/qzero-selfplay --sync
```

* only one trainer may run a run at a time: another one refuses to start while the first is active
  (`--take-over` overrides; a trainer that vanished is taken over automatically after about 30 minutes,
  longer when its iterations are slow);
* with `--sync`, a hub that cannot be reached stops the trainer instead of starting a fresh run that
  would overwrite the shared one;
* `qzero-sync status|push|pull --run runs/main --hub <repo>` shows the run on the hub, uploads a local
  run (e.g. one downloaded from Kaggle), or downloads the hub's copy.

Notebooks: the Kaggle notebook syncs when `HUB_REPO` and `HF_TOKEN` are set (`SYNC_RUN`), and can copy
an attached run to the hub on CPU only (`UPLOAD_ONLY = True`, no GPU quota needed);
[`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) continues the run on Colab's free GPU.

#### On a Modal GPU

[`scripts/modal_train.py`](scripts/modal_train.py) continues the run on [Modal](https://modal.com),
whose free plan includes $30 of compute a month: about 30 hours on an L4 (the default) or 37 on a
T4, at Modal's standard prices including CPU and memory.

1. `pip install modal`, then `modal setup` to log in.
2. Modal dashboard → Secrets → new **Custom** secret named `qzero` with `HF_TOKEN` (and optionally
   `QZ_GITHUB_TOKEN` to publish better networks).
3. Train, detached so it keeps going after you close the terminal:

   ```bash
   modal run --detach scripts/modal_train.py --hours 8
   ```

`--gpu T4` picks the cheaper GPU, `--take-over` starts even if the hub still lists a trainer that
vanished. Stop early with `control/STOP` as usual; `modal app stop qzero-train` stops at once and
loses the iteration in progress. If Modal moves the job to another machine, it resumes the run
from the hub by itself.

### How strong will it get, and how long does it take?

Nobody can promise "as strong as Ishtar": that depends on compute, network
size and tuning, and Ishtar's own training budget is not public. This code
gives you the full recipe; strength grows with the number of self-play games
and network size, with diminishing returns.

Measure instead of guessing:

* watch the `vs heuristic:2` line until the network wins nearly every game;
* then run `qzero-eval` between snapshots (e.g. `iter_0100.pt` vs
  `iter_0050.pt`). While newer snapshots keep winning, keep training. When
  they stop, increase network size (start a new run with `--preset large`) or
  visits.

The `evals/s` figure tells you the cost: one full-search sample costs about
`full_visits / full_prob` network evaluations (≈1,600 with the `gpu` preset).

### Reference: a 45-minute CPU run

To check the pipeline end to end, the `cpu` preset was run for 30 iterations
on a 4-core machine with no GPU (0.19M-parameter network, ~6,500 evals/s,
~80 s per iteration, about 5,300 self-play games in total):

| Match (64 visits per move, 80 games) | Result |
|---|---|
| iteration 30 vs warm-start network | 80 W – 0 L |
| iteration 30 vs iteration 10 | 68 W – 12 L (≈ +300 Elo) |

Against the fixed `heuristic:2` opponent the same run hovered around even
(20-game matches between −190 and +215 Elo; 91 W – 102 L pooled). Short
matches are noisy, and a tiny network learns to beat its own earlier versions
faster than it learns to beat one particular outside style. This is why
snapshot-vs-snapshot matches are the better progress measure. The GPU presets
use a ~16× larger network (3.1M parameters; `large` is 10.4M) and ~4× more visits.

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
* **Forced playouts and policy target pruning** (KataGo; `--forced-playouts-k 2`,
  `--no-prune-policy`): in full self-play searches, every root move the search has tried gets
  at least √(2 × prior × visits) visits, so moves the network underrates (often walls) are
  checked properly. Before the visit counts become the policy target, those extra visits are
  removed again wherever the search would not have spent them by itself, and moves left with
  a single visit are dropped. The network keeps learning its real preferences, while the
  exploration finds the moves it is missing. The "target entropy" in the training log drops
  when this is switched on: the targets are sharper, not the play.
* **Game length and margin predictions** (KataGo-style auxiliary targets, `--aux-weight 0.15`):
  the network also learns how many plies the game lasts from each position and the final margin
  (how far the loser still was from its goal; positive when the side to move goes on to win).
  The search doesn't use these outputs; learning them teaches the shared layers about the race
  and wall timing. The training log shows their errors, e.g. `length ±9.0 plies, margin ±3.78`.
  Runs and networks from before this change resume as they are (the new layers start untrained,
  and older data simply has no such targets). Use `--aux-weight 0` to turn it off.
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
| `setoption name ponderlimit value 500000` | visits at which `go ponder` stops (default 1M on the server, 100k in the browser; max 5M / 500k) |
| `setoption name reuse value false` | turn off tree reuse (on by default) |
| `setposition e3d5 / f6 / e2 e8 / 8 9 / 1` | h walls / v walls / pawns / walls left / player to move |
| `makemove e2 e3h` | play moves on the current position |
| `go` · `go visits 500` | search, then `bestmove <move>` |
| `go ponder` … `stop` | search until stopped, streaming `info` |
| `legalmoves` | `legalmoves <moves…>` |
| `d` | board as `log Info:` lines |

Output: `info playertomove 1 score 0.6120 visits 4096 depth 14 time 850`,
`info multipv 1 score 0.6120 visits 2100 visitspct 0.5127 pv e2 e8 e3 …`,
`bestmove e2`. `score` is the win probability of the side to move.

**Tree reuse.** When the new position is the previous root, or one or two moves below it, the engine
keeps that part of its search tree, so analysis continues where it was and an engine move in an
already-analysed line can be instant. Visit counts (for `go` and the analysis limit) include the
carried-over visits.

**Memory.** The tree needs about 1.4 KB per visit. Besides the visit limits, the search stops cleanly
at a memory budget (4 GB on the server, 1.5 GB in the browser) or if the system refuses more memory,
and reports `log Info: search stopped at N visits: memory limit`.

### Notation

Squares are `a1`–`i9`; player 1 starts on e1 and races to rank 9. A wall is
named after the square at its lower-left plus `h`/`v`: `e3h` blocks e3↔e4 and
f3↔f4; `e3v` blocks e3↔f3 and e4↔f4. Glendenning notation is the same with
the rank one higher (`e4h`).

### Deep analysis on your own GPU

`qzero-engine` uses the GPU when there is one (NVIDIA CUDA or Apple Silicon's MPS):

* it times the available precisions at start-up (`Choosing inference mode on mps:`) and keeps
  the fastest that matches full precision (`--infer-mode` to force one);
* the number of positions per network call grows with the search tree, up to 512
  (`--batch` to change): small batches keep short searches accurate, large ones keep the GPU busy
  in long analysis. Measured: no loss of strength at equal visits (16–14 vs. batches of 8);
* the next batch is prepared while the GPU evaluates the current one.

The website can use it: choose **Engine: qzero-engine on this computer**. Allowed by default for
pages on this computer and `https://nattichai42.github.io` (`--allow-origin` adds others). Some
browsers ask before a website may talk to a program on your computer (Chrome: "access other apps and
services on this device"), and Safari may refuse; the board served by the engine itself,
http://127.0.0.1:8765, always works.

## Website: the engine in your browser

The same board runs as a static website with the whole engine inside the browser tab: tree search
compiled from Rust to WebAssembly (`wasm/`), the network run by
[onnxruntime-web](https://onnxruntime.ai/) on the GPU via WebGPU, or on the CPU otherwise. No server,
free hosting.

**Publish on GitHub Pages (automatic):** in the repository, *Settings → Pages → Source:
GitHub Actions*. Every push to `main` that touches the site rebuilds and publishes it
(`.github/workflows/pages.yml`) at `https://<user>.github.io/quoridor-zero/`.

**Update the network on the site:** each Kaggle session saves `models/<run>-latest.onnx`; upload it
to the repository as `web/model.onnx` (on GitHub: open `web/`, *Add file → Upload files*). Or export
any checkpoint yourself:

```bash
qzero-export --model runs/main/latest.pt --out web/model.onnx --verify
```

**Speed.** The site picks the fastest network version that works in the visitor's browser and checks
it on load against reference outputs (`model-check.json`), falling back to the next one if it differs:

| Order | Backend | Network file | Used when |
|---|---|---|---|
| 1 | WebGPU | `model-fp16.onnx` (6 MB) | the GPU supports `shader-f16` |
| 2 | WebGPU | `model.onnx` (12 MB) | a real (not software) GPU, faster than the CPU path |
| 3 | CPU | `model-int8.onnx` (3 MB) | otherwise |
| 4 | CPU | `model.onnx` | if the 8-bit file is missing or fails its check |

The fp16 and int8 files are generated from `web/model.onnx` by `scripts/web_models.py` during the
build; the 8-bit network is calibrated on `web/calibration.npz` and only published if it agrees
closely with the full network (`model-report.json`). With the 10×128 network, 8-bit agreed on the
best move in 98% of positions and played 34–26 against the full network at equal visits.

On the CPU path the network runs on several threads: GitHub Pages cannot send the cross-origin
isolation headers that allow this, so the page loads
[coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker), which adds them (the page reloads
once on the first visit). Measured in headless Chrome on 4 cores: 45 visits/s before, 79 with threads,
144 with threads and the 8-bit network. Append `?backend=wasm` or `?model=fp32|int8|fp16` to the URL
to force a choice.

**Build locally:**

```bash
rustup target add wasm32-unknown-unknown
```

```bash
cargo install wasm-bindgen-cli --version 0.2.100 --locked
```

```bash
pip install onnx onnxruntime onnxconverter-common
```

```bash
bash scripts/build_web.sh && python3 -m http.server -d dist 8000
```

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

## Performance notes

Per position, the search core does PUCT selection, expansion and network-input encoding, which
includes finding every legal wall. Measured on one CPU core with `cargo run --release
--no-default-features --example bench`:

| | before optimisation | now |
|---|---|---|
| legal walls | 19.5 µs | 0.45 µs |
| encode (input planes + legal moves) | 19.9 µs | 0.96 µs |
| whole self-play step | 50.3 µs | 3.4 µs |

How: bitboard flood fills (the board as a 128-bit mask, one shift per direction) instead of
square-by-square searches; exact path checks only for walls that cross a shortest path *and*
touch existing walls or the edge in two or more points (only those can close a loop); distance
maps shared between encoding and wall legality; move selection that looks up only searched children.
Tests compare the optimised code with the original implementations on more than 20,000 random
positions (identical legal moves, distances and selections), and self-play games are unchanged.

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
| `python/qzero/web/index.html` | analysis board (talks to the Python server or the in-browser engine) |
| `wasm/` | WebAssembly bindings of the Rust core for the website |
| `web/engine-worker.js` | in-browser engine: WebAssembly search + onnxruntime-web network |
| `python/qzero/export.py` | checkpoint → ONNX export for the website |
| `python/qzero/publish.py` | publishing better networks to GitHub releases during training |
| `python/qzero/hub.py`, `worker.py` | distributed self-play: shared storage and the worker |
| `python/qzero/portable.py` | keeping a run on the hub so it can continue on any machine (`qzero-sync`) |
