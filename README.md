# Project FORGE

> AlphaZero-style Connect Four agent — built to understand what's under the hood of self-play reinforcement learning.

![Project FORGE — ANALYZE tab](docs/screenshots/01_analyze_full.png)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?style=flat&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Ubuntu](https://img.shields.io/badge/Ubuntu-24.04-E95420?style=flat&logo=ubuntu&logoColor=white)](https://ubuntu.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat)](LICENSE)

## What it does

Project FORGE is an educational reimplementation of DeepMind's AlphaZero
algorithm applied to Connect Four. The agent learns from zero: no opening
book, no hand-written heuristics, no human games. It plays itself, guided
at every move by a Monte Carlo Tree Search rooted in a small residual
neural network, and improves by training that network on its own search
results — the same loop that produced the AlphaZero papers, scaled down
to something one person can train, inspect, and reason about end-to-end.

Around the core training loop I built a custom-themed GUI with four
tabs: configure and launch training, play against any saved checkpoint,
analyze how the network's policy and value head evolved over the run,
and read the project's "about" panel. The GUI is intentionally a lab
instrument, not a game UI — the goal is to watch the network learn, not
just play against the final result.

I trained from scratch in roughly seven hours on a single RTX 5090
Mobile, producing 22 checkpoints across 100 self-play iterations.
Everything below — the curves, the play sessions, the screenshots — comes
from that one training run.

## Results

| Metric                              | Value                           |
| ----------------------------------- | ------------------------------- |
| Win rate vs random opponent         | **100%** (≥ iter 20)            |
| Win rate vs one-step heuristic      | **89%** at iter 100 (peaked 96% mid-run) |
| Win rate vs the *previous* version  | ~0.5 — (expected - each version is incrementally stronger)|
| Policy loss                         | 1.64 → **0.87**                 |
| Value loss                          | 0.43 → **0.32**                 |
| Policy entropy                      | 1.20 → **0.64** nats            |
| Mean game length (plies)            | 24.3 → **34.2**                 |
| Total self-play games               | 7,500                           |
| Total training wall time            | ~7.9 hours                      |
| Iterations / saved checkpoints      | 100 / 22                        |

[See ANALYSIS.md for detailed statistical commentary →](ANALYSIS.md)

![Final-state scrubber — iter 100](docs/screenshots/04b_iter100.png)

## Watch the AI learn

The ANALYZE tab has a checkpoint scrubber: pick any saved iteration and
the network's full state — policy distribution on a fixed test position,
loss curves up to that point, win-rate evolution — refreshes in place.
The same position is interesting at iter 10 (the network has noticed
that the center column matters, but is still spreading mass) and at
iter 100 (it commits decisively):

| Iteration 10 (early) | Iteration 100 (final) |
| -------------------- | --------------------- |
| ![iter 10](docs/screenshots/04a_iter010.png) | ![iter 100](docs/screenshots/04b_iter100.png) |

Watching this scrub from iter 1 → 100 is the project's payoff for me.
The network isn't given the rule "center is strong"; it discovers it.

## Play against the AI

The PLAY tab loads any saved checkpoint and runs a full game against it.
While you think about your move, the panel on the right shows the
network's policy distribution over the seven columns and its value
estimate for the current position — so you can see what the AI is
"thinking" before you commit your move.

![PLAY tab — midgame](docs/screenshots/02_play_midgame.png)

## Architecture summary

The game state is encoded as a (3, 6, 7) tensor — three planes for the
6×7 board: current player's pieces, opponent's pieces, and a constant
plane indicating whose turn it is. The network is small: **4 residual
blocks of 64 filters each**, roughly **301,000 parameters total**. Two
heads sit on top of the shared trunk — a 7-logit policy head and a
tanh-bounded scalar value head. MCTS uses **PUCT selection** with
**300 simulations per move** during self-play, **50** during evaluation.
**Dirichlet noise** (α=0.3) is added at the root only during self-play
to keep the agent exploring rather than collapsing into deterministic
lines too early. The learning rate follows a cosine decay from 1e-3 to
0 across all 100 iterations.

This is a faithful but deliberately minimal version of the AlphaZero
algorithm (Silver et al., 2017). Everything that's not strictly required
to make the loop work has been left out.

## Installation

```bash
git clone git@github.com:danny9417-jpg/ProjectFORGE.git
cd ProjectFORGE
chmod +x install.sh && ./install.sh
```

`install.sh` installs the Python dependencies (`torch`, `torchvision`,
`numpy`, `matplotlib`, `customtkinter`, `pandas`, `scipy`, `Pillow`),
the desktop launcher, and the application icon. For the PyTorch
install it uses the **CUDA 12.8** wheel index
(`https://download.pytorch.org/whl/cu128`) so Blackwell-generation
GPUs (RTX 50-series) are supported out of the box. If the cu128 wheel
fails it falls back to the default PyPI wheel; CPU-only installs are
still usable for inspection and play, just not for training.

## Usage

### Training (CLI — recommended)

```bash
python3 scripts/train.py \
    --iterations 100 \
    --games-per-iter 75 \
    --simulations 300 \
    --batch-size 256 \
    --buffer-size 100000
```

Run `python3 scripts/train.py --help` for the full hyperparameter list,
including network width/depth, c\_PUCT, Dirichlet α, eval game counts,
seed, and checkpoint frequency. On an RTX 5090 Mobile a full 100-iter
run with these defaults takes roughly seven hours.

### Inspection and play (GUI)

```bash
python3 scripts/launch_gui.py
```

The GUI has four tabs:

- **TRAIN** — Configure and launch a self-play run with live progress.
  Suitable for short experimental runs; the banner at the top of the
  tab explains why overnight runs should go through the CLI instead.
- **PLAY** — Pick any checkpoint, play against it, and watch the
  policy distribution and value estimate live.
- **ANALYZE** — Scrub through checkpoints; loss curves, win-rate
  curves, and a fixed-position policy view update in place.
- **ABOUT** — Project metadata and attribution.

## Project structure

```
ProjectFORGE/
├── core/                     # Pure-algorithm code (no GUI deps)
│   ├── game.py               # Connect Four rules, board encoding
│   ├── network.py            # Residual policy-value network
│   ├── mcts.py               # PUCT-based MCTS
│   └── trainer.py            # Self-play + training loop
├── gui/                      # customtkinter UI
│   ├── main_window.py        # Tab layout and controls
│   ├── theme.py              # Dark amber/phosphor palette
│   └── visualizer.py         # Matplotlib widgets, board renderer
├── scripts/
│   ├── train.py              # CLI training entry point
│   └── launch_gui.py         # GUI entry point
├── analysis_plots/           # Plots referenced by ANALYSIS.md
├── docs/screenshots/         # README / ANALYSIS screenshots
├── assets/                   # Icon, fonts, art
├── checkpoints/              # (Generated) saved network states
├── logs/                     # (Generated) training.jsonl
├── install.sh                # Ubuntu installer
├── ProjectFORGE.desktop      # Desktop launcher template
├── README.md
├── ANALYSIS.md
└── LICENSE
```

## Known limitations

These are the honest caveats. None of them invalidate the project; all
of them would matter if it were a production system.

- **GUI-launched training can lose CUDA on some systems.** The training
  subprocess started by the TRAIN tab doesn't always inherit CUDA
  initialization cleanly — on a fraction of runs it falls back to CPU.
  The CLI training path is unaffected; the in-GUI banner directs users
  to the CLI for serious runs.
- **Single-process self-play.** DeepMind's AlphaZero ran self-play on
  5,000 TPUs in parallel. Project FORGE generates 75 self-play games
  serially per iteration on a single consumer GPU. Strength ceiling is
  bounded by the training budget rather than the algorithm.
- **No comparison against a perfect-play oracle.** Connect Four is
  solved (John Tromp's solver gives optimal play from any legal
  position), but I haven't wired up a benchmark against it. The agent
  is strong against random and against a one-step heuristic, but I
  cannot claim it is near-optimal.
- **Reproducibility is best-effort.** The same seed produces similar but
  not bit-identical results between runs because some CUDA kernels are
  non-deterministic. The qualitative shape of the curves is stable; the
  exact numerical values drift slightly.

## Attribution

This project is an educational reimplementation of the AlphaZero
algorithm (Silver et al., *Mastering Chess and Shogi by Self-Play with
a General Reinforcement Learning Algorithm*, DeepMind, 2017) applied to
Connect Four. It is not affiliated with or endorsed by DeepMind; it is
a personal portfolio project built to understand and demonstrate the
underlying techniques.

## License

MIT. © 2026 Daniel Cruz Romero. See [LICENSE](LICENSE) for the full text.

## Author

Built by **Daniel Cruz Romero**.

- LinkedIn: [linkedin.com/in/danielcruzromero](https://www.linkedin.com/in/danielcruzromero/)
- GitHub: [github.com/danny9417-jpg](https://github.com/danny9417-jpg)
