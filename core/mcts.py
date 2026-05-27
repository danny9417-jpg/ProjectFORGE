"""PUCT-based Monte Carlo Tree Search guided by a neural network.

This is the heart of AlphaZero. The basic idea:

1. Build a search tree rooted at the current position.
2. At each internal node, pick the child that maximizes the PUCT score:

       PUCT(s, a) = Q(s, a) + c_puct * P(s, a) * sqrt(sum_b N(s, b)) / (1 + N(s, a))

   - Q(s, a) is the average value (from the *current player's* perspective)
     of the subtree rooted at the child reached via action `a`.
   - P(s, a) is the network's prior probability for action `a`.
   - N(s, a) is the visit count for that child.
   - c_puct is an exploration constant; AlphaZero used 1.0–2.5 depending on
     domain. 1.5 is a reasonable middle for Connect Four.

3. When you reach an unexpanded leaf, ask the network for (policy, value).
   Expand the leaf with the policy as priors over legal moves. Use the
   value as the leaf evaluation.

4. Back up the value through the path you came down. **Critically, the sign
   flips at every step of the backup**, because Connect Four is alternating-
   turn: a value of +0.7 from the perspective of the leaf's player means
   -0.7 from the parent's player's perspective.

5. Repeat for ``num_simulations`` simulations. The final action is chosen
   according to the visit-count distribution at the root (in self-play, with
   some temperature; at evaluation time, greedily).

Why visit counts and not Q-values? In low-visit regimes a Q-value can be
noisy (one bad rollout can swing it), but visit counts are monotonic in
"how confident the search was about this move". This is also what we use
as the *training target* for the policy head — we teach the network to
predict its own future MCTS output.

A note on perspective: every node stores values from the perspective of the
player whose turn it is at *that* node. The board state at a node implies
whose turn it is, so we don't need a separate field. Q values inherited
from children must be negated, because what's good for the child's player
is bad for the parent's.
"""

from __future__ import annotations

import math
import random
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from core.game import ConnectFourBoard, COLS


# Hyperparameters. Surfacing them as module-level defaults makes them easy
# to find and tune; the MCTS class lets you override per-instance.
DEFAULT_C_PUCT = 1.5
DEFAULT_NUM_SIMULATIONS = 200
DIRICHLET_ALPHA = 1.0       # Higher → more uniform noise. AlphaZero used 0.03 for Go,
                             # 0.3 for chess, 1.0 for shogi-ish small action spaces.
                             # Connect Four has just 7 actions, so a value near 1.0
                             # spreads the noise reasonably across them.
DIRICHLET_EPSILON = 0.25     # Mixing weight: P' = (1 - eps) * P + eps * Dirichlet.


class MCTSNode:
    """One node in the MCTS tree.

    Slots are mostly an optimization (we'll have lots of these) and a way
    to make typos in attribute names fail loudly.
    """

    __slots__ = ("prior", "visit_count", "value_sum", "children", "is_expanded")

    def __init__(self, prior: float = 0.0) -> None:
        self.prior: float = prior
        self.visit_count: int = 0
        # value_sum is "sum of values from the perspective of the player to
        # move at this node". Backups add to this and increment visit_count.
        self.value_sum: float = 0.0
        # children maps column index → MCTSNode. Only legal-move keys appear.
        self.children: dict[int, MCTSNode] = {}
        self.is_expanded: bool = False

    @property
    def mean_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class MCTS:
    """PUCT-based MCTS driven by a policy/value network."""

    def __init__(
        self,
        network: "torch.nn.Module",
        c_puct: float = DEFAULT_C_PUCT,
        num_simulations: int = DEFAULT_NUM_SIMULATIONS,
        device: str = "cuda",
    ) -> None:
        self.network = network
        self.c_puct = c_puct
        self.num_simulations = num_simulations
        self.device = device

    # ------------------------------------------------------------------ public API

    def run(
        self,
        root_board: ConnectFourBoard,
        add_dirichlet_noise: bool = False,
    ) -> dict[int, int]:
        """Run ``num_simulations`` simulations from the given root.

        Args:
            root_board: position to search from. We never mutate the caller's
                board; we always work on copies.
            add_dirichlet_noise: if True, mix Dirichlet(alpha) noise into the
                root's priors after the root is expanded. This is what makes
                self-play exploratory.

        Returns:
            Dict mapping column index → visit count for the root's children.
            (Columns that aren't legal at the root won't appear.)
        """
        if root_board.is_terminal():
            # Nothing to search. Return an empty dict so the caller can
            # detect this case explicitly rather than silently getting a
            # zero-sum visit distribution.
            return {}

        root = MCTSNode(prior=0.0)
        # Expand the root: query the network and seed children with priors.
        # We compute the value here too but ignore it — the root's "value"
        # isn't backed up anywhere because there's no parent above it.
        self._expand(root, root_board)

        if add_dirichlet_noise:
            self._add_dirichlet_noise_to_root(root)

        # Each simulation: descend from root, expand the first leaf,
        # back up the value.
        for _ in range(self.num_simulations):
            self._simulate(root, root_board)

        return {col: child.visit_count for col, child in root.children.items()}

    # ------------------------------------------------------------------ internals

    def _simulate(self, root: MCTSNode, root_board: ConnectFourBoard) -> None:
        """One simulation: traverse → expand/evaluate → backup."""
        # We work on a working copy of the board so the caller's board is
        # untouched. ``ConnectFourBoard.copy()`` is cheap (one ndarray copy).
        board = root_board.copy()
        node = root
        # Path of (parent_node, action_taken_to_reach_child) so we can back
        # up. The root has no parent, so we don't include it.
        path: list[tuple[MCTSNode, int]] = []

        # 1. Selection: walk down using PUCT until we hit an unexpanded
        # node or a terminal state.
        while node.is_expanded and not board.is_terminal():
            action, child = self._select_child(node)
            board.play(action)
            path.append((node, action))
            node = child

        # 2. Evaluation:
        #    - Terminal: use the actual game outcome from the perspective
        #      of the player to move at this node. Note that after the
        #      ``play(action)`` call above, the side-to-move has already
        #      flipped; the player who *just* moved is the one who could
        #      have just won.
        #    - Non-terminal: ask the network and expand.
        if board.is_terminal():
            value_for_node = self._terminal_value(board)
        else:
            value_for_node = self._expand(node, board)

        # 3. Backup. value_for_node is from the perspective of `node`'s
        # player to move. Walking up the path, the perspective flips at
        # every step (alternating turns).
        # First, credit the leaf node itself with the evaluation.
        node.visit_count += 1
        node.value_sum += value_for_node

        # Then walk back up. At each step, flip the sign because the parent's
        # side-to-move is the *opposite* player.
        v = value_for_node
        for parent, _action in reversed(path):
            v = -v
            parent.visit_count += 1
            parent.value_sum += v

    # --- selection ---------------------------------------------------------

    def _select_child(self, node: MCTSNode) -> tuple[int, MCTSNode]:
        """Pick the child action with the best PUCT score.

        Ties are broken by the implicit ordering of `node.children.items()`.
        For Python ≥3.7 dict ordering is insertion order, which matches the
        order legal moves were enumerated when the node was expanded.
        """
        # Total visits across siblings (the sqrt term in the PUCT formula).
        total_visits = sum(c.visit_count for c in node.children.values())
        # ``sqrt(total_visits)`` shows up in every score, so factor it once.
        sqrt_total = math.sqrt(total_visits) if total_visits > 0 else 1.0

        best_score = -float("inf")
        best_action = -1
        best_child: MCTSNode | None = None

        for action, child in node.children.items():
            # Q is from the *child's* perspective. From the parent's POV,
            # the value of taking that action is `-child.mean_value`.
            q = -child.mean_value if child.visit_count > 0 else 0.0
            u = self.c_puct * child.prior * sqrt_total / (1 + child.visit_count)
            score = q + u
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        # By construction `node.children` is non-empty if we got here
        # (we only descend into expanded, non-terminal nodes), so best_child
        # is always set.
        assert best_child is not None, "No children to select from."
        return best_action, best_child

    # --- expansion ---------------------------------------------------------

    def _expand(self, node: MCTSNode, board: ConnectFourBoard) -> float:
        """Expand `node` using the network's policy/value evaluation.

        Returns the leaf value (from the perspective of the player to move
        at this node), so the caller can back it up.

        Invariant: this is only called on non-terminal positions.
        """
        assert not board.is_terminal(), "Tried to expand a terminal node."

        legal_moves = board.legal_moves()
        # Ask the network. We use no_grad because we are doing inference,
        # not training. eval() puts BatchNorm in running-stats mode.
        self.network.eval()
        with torch.no_grad():
            x = torch.from_numpy(board.to_tensor()).unsqueeze(0).to(self.device)
            policy_logits, value = self.network(x)
            # softmax over all 7 actions, then mask illegal ones to 0 and
            # renormalize. Doing softmax-then-mask (rather than mask-the-
            # logits-with -inf) is fine here because we still renormalize.
            policy = F.softmax(policy_logits[0], dim=0).cpu().numpy()
            leaf_value = float(value[0, 0].item())

        # Mask illegal moves to zero, renormalize. If for some pathological
        # reason all priors land on illegal moves (numerical edge case),
        # fall back to a uniform distribution over legal moves so MCTS
        # still has something to do.
        legal_mask = np.zeros(COLS, dtype=np.float32)
        legal_mask[legal_moves] = 1.0
        masked = policy * legal_mask
        s = masked.sum()
        if s > 0:
            masked /= s
        else:
            for col in legal_moves:
                masked[col] = 1.0 / len(legal_moves)

        for col in legal_moves:
            node.children[col] = MCTSNode(prior=float(masked[col]))
        node.is_expanded = True

        return leaf_value

    # --- noise -------------------------------------------------------------

    def _add_dirichlet_noise_to_root(self, root: MCTSNode) -> None:
        """Mix Dirichlet noise into the root priors (self-play only).

        The point of this noise is exploration: without it, the network would
        always play its current favorite move at the root, and self-play
        games would all look the same and the network couldn't *discover*
        new strategies. Dirichlet noise gives a chance to explore moves the
        network currently dislikes.

        Note that this operates on the priors stored in the root's children,
        which means it affects PUCT's U term (the "exploration bonus"), not
        the Q term. By mid-search the visit counts dominate, so noise mostly
        matters for the very first few simulations.
        """
        if not root.children:
            return
        actions = list(root.children.keys())
        noise = np.random.dirichlet([DIRICHLET_ALPHA] * len(actions))
        for action, n in zip(actions, noise):
            root.children[action].prior = (
                (1 - DIRICHLET_EPSILON) * root.children[action].prior
                + DIRICHLET_EPSILON * float(n)
            )

    # --- terminal evaluation -----------------------------------------------

    def _terminal_value(self, board: ConnectFourBoard) -> float:
        """Value of a terminal position from the perspective of the player
        whose turn it would be next.

        Connect Four ends when someone connects 4. The player who *just*
        moved is the winner. The player to move (``board.current_player()``)
        is therefore the loser if there's a winner, or it's a draw.
        """
        winner = board.winner()
        if winner is None:
            raise RuntimeError("_terminal_value called on a non-terminal board.")
        if winner == 0:
            return 0.0
        # If `winner == current_player()`, that's impossible: winner is the
        # player who just moved, and that's the *other* side now. So the
        # player to move has lost.
        return -1.0 if winner == -board.current_player() else 1.0


# --------------------------------------------------------------------------- helpers


def select_move_from_visits(
    visit_counts: dict[int, int],
    temperature: float,
) -> int:
    """Pick a move from a visit-count distribution.

    - ``temperature == 0``: argmax with random tie-breaking. This is what
      we want at evaluation time and after the opening of a self-play game,
      when we want the agent to actually try to win.
    - ``temperature > 0``: sample from ``visits ** (1/temperature)``.
      Temperature 1 samples roughly proportional to visits, which yields
      some exploration in the *opening* of self-play games (otherwise every
      training game starts in column 3 and we never learn anything else).
    """
    if not visit_counts:
        raise ValueError("Cannot select a move from an empty visit_counts dict.")

    actions = list(visit_counts.keys())
    visits = np.array([visit_counts[a] for a in actions], dtype=np.float64)

    if temperature == 0.0:
        max_v = visits.max()
        # Random tie-break among all actions tied for the max visit count.
        candidates = [a for a, v in zip(actions, visits) if v == max_v]
        return random.choice(candidates)

    # Numerically tame: take logs, scale, exponentiate, normalize.
    # visits ** (1/T) == exp((1/T) * log visits). Adding a tiny floor avoids
    # log(0) when some action got zero visits (which can happen if the
    # search hadn't visited every legal move yet).
    safe_visits = np.maximum(visits, 1e-8)
    scaled = (1.0 / temperature) * np.log(safe_visits)
    scaled -= scaled.max()  # for numerical stability before exp
    probs = np.exp(scaled)
    probs /= probs.sum()
    idx = int(np.random.choice(len(actions), p=probs))
    return actions[idx]


__all__ = [
    "MCTSNode",
    "MCTS",
    "select_move_from_visits",
    "DIRICHLET_ALPHA",
    "DIRICHLET_EPSILON",
]
