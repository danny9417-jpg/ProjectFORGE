"""Headless training entry point for Project FORGE.

Run from the project root::

    python scripts/train.py
    python scripts/train.py --iterations 1 --games-per-iter 2 --simulations 20  # smoke test

What the loop does each iteration:

    1. Self-play N games using the *current* network (with MCTS + Dirichlet
       noise at the root, T=1 for the first 8 moves, then greedy). Each
       generated (state, mcts_policy, outcome) triple goes into the replay
       buffer.

    2. Train for ~10 epochs over a slice of the recent buffer. We use Adam
       with a cosine-decayed LR across iterations (Adam because it
       converges fast on a small problem like this; cosine because it lets
       early iterations move quickly and later iterations refine).

    3. Every `--checkpoint-every` iterations:
        - Save the model + optimizer state.
        - Evaluate vs. random and vs. the one-step heuristic.
        - Evaluate vs. the previous saved checkpoint (if there is one).
        - Append a JSONL log record.

JSONL was chosen so the analysis script can stream the file later without
having to load all of it into memory, and so the log can be tailed live
(``tail -f logs/training.jsonl``).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

# Make ``core`` importable when running as ``python scripts/train.py``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch import optim

from core.network import ConnectFourNet
from core.trainer import (
    ReplayBuffer,
    evaluate_vs_one_step_heuristic,
    evaluate_vs_previous,
    evaluate_vs_random,
    play_self_play_game,
    save_checkpoint,
    training_step,
)


# --------------------------------------------------------------------------- arg parsing


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a Connect Four AlphaZero-style agent via self-play."
    )
    p.add_argument("--iterations", type=int, default=100,
                   help="Number of self-play/training iterations.")
    p.add_argument("--games-per-iter", type=int, default=50,
                   help="Self-play games to run per iteration.")
    p.add_argument("--simulations", type=int, default=200,
                   help="MCTS simulations per move during self-play.")
    p.add_argument("--batch-size", type=int, default=256,
                   help="Minibatch size for training.")
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Initial Adam learning rate. Cosine-decayed across iterations.")
    p.add_argument("--buffer-size", type=int, default=50_000,
                   help="Maximum number of training examples retained in the replay buffer.")
    p.add_argument("--checkpoint-every", type=int, default=5,
                   help="Save + evaluate every K iterations.")
    p.add_argument("--checkpoint-dir", type=str, default="./checkpoints",
                   help="Directory to write checkpoint files into.")
    p.add_argument("--log-file", type=str, default="./logs/training.jsonl",
                   help="JSONL log file path. Appended to.")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducibility.")
    p.add_argument("--device", type=str, default="cuda",
                   help="Torch device. 'cuda' or 'cpu'.")
    p.add_argument("--training-epochs", type=int, default=10,
                   help="Approximate number of passes over the recent buffer per iteration.")
    p.add_argument("--c-puct", type=float, default=1.5,
                   help="MCTS exploration constant.")
    p.add_argument("--num-blocks", type=int, default=4,
                   help="Number of residual blocks in the network.")
    p.add_argument("--num-filters", type=int, default=64,
                   help="Number of filters per residual block.")
    p.add_argument("--eval-vs-random-games", type=int, default=100,
                   help="Number of evaluation games vs. random per checkpoint.")
    p.add_argument("--eval-vs-heuristic-games", type=int, default=50,
                   help="Number of evaluation games vs. the one-step heuristic per checkpoint.")
    p.add_argument("--eval-vs-previous-games", type=int, default=50,
                   help="Number of evaluation games vs. previous checkpoint per checkpoint.")
    p.add_argument("--eval-simulations", type=int, default=50,
                   help="MCTS simulations per move during evaluation games.")
    return p.parse_args()


# --------------------------------------------------------------------------- helpers


def seed_everything(seed: int) -> None:
    """Seed all the RNGs we touch.

    Note that perfect determinism on GPU is not achievable without
    additional flags (and a perf hit). This is "best effort": runs from the
    same seed on the same hardware should be very close.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_lr(initial_lr: float, iteration: int, total_iterations: int) -> float:
    """Cosine decay from `initial_lr` to ~0 across `total_iterations`.

    Iterations are 1-indexed in our loop, but it's fine if the first call
    receives 1: at iteration=1, cos(pi/T * 0) = 1, full LR.
    """
    if total_iterations <= 1:
        return initial_lr
    progress = (iteration - 1) / (total_iterations - 1)
    progress = max(0.0, min(1.0, progress))
    return 0.5 * initial_lr * (1.0 + math.cos(math.pi * progress))


def policy_entropy(policy: np.ndarray) -> float:
    """Shannon entropy of a 1D probability vector. Returns 0 for one-hots."""
    p = policy[policy > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


# --------------------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but not available; falling back to CPU.")
        device = "cpu"

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_file = Path(args.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # ---- Banner ----------------------------------------------------------
    network = ConnectFourNet(num_blocks=args.num_blocks, num_filters=args.num_filters).to(device)
    optimizer = optim.Adam(network.parameters(), lr=args.lr)

    print("=" * 70)
    print("Project FORGE — Connect Four self-play training")
    print("=" * 70)
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU             : {torch.cuda.get_device_name(0)}")
    print(f"Device          : {device}")
    print(f"Parameters      : {network.count_parameters():,}")
    print(f"Hyperparameters :")
    for k, v in vars(args).items():
        print(f"  {k:<28} = {v}")
    print("=" * 70, flush=True)

    buffer = ReplayBuffer(max_size=args.buffer_size)
    # Path of the previous checkpoint for "vs. previous" evaluation.
    previous_checkpoint_path: Path | None = None

    for iteration in range(1, args.iterations + 1):
        # Update LR for this iteration (cosine decay).
        lr_now = cosine_lr(args.lr, iteration, args.iterations)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # ---- 1. Self-play -----------------------------------------------
        sp_start = time.time()
        game_lengths: list[int] = []
        # We collect entropies across all generated examples; lower
        # entropy → more decisive policy from MCTS.
        entropies: list[float] = []
        new_examples_count = 0

        for _ in range(args.games_per_iter):
            examples = play_self_play_game(
                network=network,
                mcts_simulations=args.simulations,
                device=device,
                c_puct=args.c_puct,
            )
            buffer.add(examples)
            game_lengths.append(len(examples))
            for ex in examples:
                entropies.append(policy_entropy(ex.policy))
            new_examples_count += len(examples)

        sp_elapsed = time.time() - sp_start
        mean_game_length = float(np.mean(game_lengths)) if game_lengths else 0.0
        mean_entropy = float(np.mean(entropies)) if entropies else 0.0

        # ---- 2. Training -------------------------------------------------
        # Roughly `training_epochs` passes over the *new* examples we just
        # added, mixed with the rest of the buffer. We compute step count
        # from the new-examples count so iterations early in training
        # (when the buffer is small) don't overfit to repeated samples.
        steps_per_iter = max(1, (new_examples_count * args.training_epochs) // args.batch_size)

        train_start = time.time()
        policy_losses: list[float] = []
        value_losses: list[float] = []
        for _ in range(steps_per_iter):
            batch = buffer.sample(args.batch_size)
            stats = training_step(network, optimizer, batch, device=device)
            policy_losses.append(stats["policy_loss"])
            value_losses.append(stats["value_loss"])
        train_elapsed = time.time() - train_start

        mean_policy_loss = float(np.mean(policy_losses)) if policy_losses else 0.0
        mean_value_loss = float(np.mean(value_losses)) if value_losses else 0.0

        # ---- 3. Checkpoint + eval ---------------------------------------
        win_rate_vs_random: float | None = None
        win_rate_vs_heuristic: float | None = None
        win_rate_vs_previous: float | None = None
        checkpoint_path: Path | None = None

        if iteration % args.checkpoint_every == 0 or iteration == args.iterations:
            checkpoint_path = checkpoint_dir / f"iter_{iteration:03d}.pt"
            save_checkpoint(network, optimizer, iteration, checkpoint_path)

            win_rate_vs_random = evaluate_vs_random(
                network=network,
                num_games=args.eval_vs_random_games,
                mcts_simulations=args.eval_simulations,
                device=device,
            )
            win_rate_vs_heuristic = evaluate_vs_one_step_heuristic(
                network=network,
                num_games=args.eval_vs_heuristic_games,
                mcts_simulations=args.eval_simulations,
                device=device,
            )

            if previous_checkpoint_path is not None and previous_checkpoint_path.exists():
                # Load the previous checkpoint into a fresh network for
                # head-to-head play.
                from core.trainer import load_checkpoint  # local to keep top imports tidy
                prev_net, _, _ = load_checkpoint(previous_checkpoint_path, device=device)
                prev_net.eval()
                win_rate_vs_previous = evaluate_vs_previous(
                    current=network,
                    previous=prev_net,
                    num_games=args.eval_vs_previous_games,
                    mcts_simulations=args.eval_simulations,
                    device=device,
                )
                # Free GPU memory; we don't need the prev network after this.
                del prev_net
                if device == "cuda":
                    torch.cuda.empty_cache()

            previous_checkpoint_path = checkpoint_path

        # ---- Logging -----------------------------------------------------
        record = {
            "iteration": iteration,
            "timestamp": time.time(),
            "lr": lr_now,
            "selfplay_seconds": sp_elapsed,
            "train_seconds": train_elapsed,
            "mean_policy_loss": mean_policy_loss,
            "mean_value_loss": mean_value_loss,
            "mean_game_length": mean_game_length,
            "policy_entropy": mean_entropy,
            "buffer_size": len(buffer),
            "training_steps": steps_per_iter,
            "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        }
        if win_rate_vs_random is not None:
            record["win_rate_vs_random"] = win_rate_vs_random
        if win_rate_vs_heuristic is not None:
            record["win_rate_vs_heuristic"] = win_rate_vs_heuristic
        if win_rate_vs_previous is not None:
            record["win_rate_vs_previous"] = win_rate_vs_previous

        with log_file.open("a") as f:
            f.write(json.dumps(record) + "\n")

        # Console summary.
        line = (
            f"[iter {iteration:>3d}/{args.iterations}] "
            f"sp={sp_elapsed:6.1f}s "
            f"tr={train_elapsed:6.1f}s "
            f"len={mean_game_length:5.1f} "
            f"pL={mean_policy_loss:.4f} "
            f"vL={mean_value_loss:.4f} "
            f"H={mean_entropy:.3f} "
            f"lr={lr_now:.2e}"
        )
        if win_rate_vs_random is not None:
            line += f" vsRand={win_rate_vs_random:.2f}"
        if win_rate_vs_heuristic is not None:
            line += f" vsHeur={win_rate_vs_heuristic:.2f}"
        if win_rate_vs_previous is not None:
            line += f" vsPrev={win_rate_vs_previous:.2f}"
        print(line, flush=True)

    print("=" * 70)
    print("Training complete.")
    print(f"Checkpoints in: {checkpoint_dir.resolve()}")
    print(f"Log file      : {log_file.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
