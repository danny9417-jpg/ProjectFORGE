"""Project FORGE — algorithmic core.

This package contains the game environment, neural network, MCTS, and trainer.
It has zero GUI dependencies. Anything that imports from `core` should be
runnable in a headless / scripted context (training, evaluation, tests).
"""

from core.game import ConnectFourBoard
from core.network import ConnectFourNet
from core.mcts import MCTS, MCTSNode, select_move_from_visits
from core.trainer import (
    TrainingExample,
    ReplayBuffer,
    play_self_play_game,
    training_step,
    evaluate_vs_random,
    evaluate_vs_one_step_heuristic,
    save_checkpoint,
    load_checkpoint,
)

__all__ = [
    "ConnectFourBoard",
    "ConnectFourNet",
    "MCTS",
    "MCTSNode",
    "select_move_from_visits",
    "TrainingExample",
    "ReplayBuffer",
    "play_self_play_game",
    "training_step",
    "evaluate_vs_random",
    "evaluate_vs_one_step_heuristic",
    "save_checkpoint",
    "load_checkpoint",
]
