"""Connect Four game environment.

This module is intentionally pure: no torch, no GUI, no I/O. It exists so we
can reason about — and unit-test — the game rules independently of the rest
of the system. MCTS will create *many* boards (one per simulation per move),
so `copy()` and `play()` need to be cheap.

Board convention
----------------
- Shape: 6 rows × 7 columns.
- Row 0 is the **top** of the board. Gravity pulls pieces toward higher row
  indices, so when you drop into a column the piece lands in the lowest row
  index that still has room (i.e. the largest empty row index from the top).
  This matches how a 2D array is naturally laid out on screen.
- Cell values: 0 = empty, +1 = Player 1, -1 = Player 2.
- Player 1 always moves first.

The "current player" is computed from the parity of moves played. We store
it explicitly anyway so we can sanity-check our state. Keeping it derivable
from `move_count` means `__hash__`/equality don't have to track it separately.
"""

from __future__ import annotations

import numpy as np


# Board geometry. Connect Four is "always" 6×7, but we centralize the
# constants here in case anyone ever wants to experiment with a different
# size (note: the network's policy head is hardcoded to 7 columns, so don't
# change ROWS/COLS without updating network.py too).
ROWS = 6
COLS = 7
WIN_LENGTH = 4

# Pre-computed direction vectors for the 4-in-a-row check. We only need to
# scan four directions because a line of 4 will be detected from either end.
# (dr, dc) deltas: horizontal, vertical, diagonal-down-right, diagonal-down-left.
_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),   # horizontal, scanning right
    (1, 0),   # vertical, scanning down
    (1, 1),   # diagonal, going down-right
    (1, -1),  # diagonal, going down-left
)


class ConnectFourBoard:
    """A mutable Connect Four board with copy semantics for tree search."""

    __slots__ = ("_grid", "_move_count", "_last_move", "_winner_cache", "_winner_cached")

    def __init__(self) -> None:
        # int8 is plenty for {-1, 0, 1}; using a bigger dtype just wastes
        # memory in the millions of board copies MCTS will create.
        self._grid: np.ndarray = np.zeros((ROWS, COLS), dtype=np.int8)
        self._move_count: int = 0
        # Track the most recent move so `winner()` can do an O(1) check
        # around the dropped piece instead of scanning the whole board.
        self._last_move: tuple[int, int] | None = None
        self._winner_cache: int | None = None
        self._winner_cached: bool = False

    # ------------------------------------------------------------------ accessors

    @property
    def grid(self) -> np.ndarray:
        """Read-only view of the underlying grid. Don't mutate this."""
        return self._grid

    @property
    def move_count(self) -> int:
        return self._move_count

    @property
    def last_move(self) -> tuple[int, int] | None:
        return self._last_move

    def current_player(self) -> int:
        """+1 if it's Player 1's turn, -1 if Player 2's turn.

        Derived from move count: Player 1 moves on even-numbered plies
        (0, 2, 4, ...).
        """
        return 1 if (self._move_count % 2 == 0) else -1

    # ------------------------------------------------------------------ legality

    def legal_moves(self) -> list[int]:
        """Columns where a piece can still be dropped (i.e. row 0 is empty).

        Row 0 is the top of the board, so a column is full iff its top cell
        is non-zero.
        """
        if self.is_terminal():
            # Once the game is over there are no legal moves, even if some
            # columns still have space. This avoids MCTS expanding past the
            # game's end.
            return []
        return [c for c in range(COLS) if self._grid[0, c] == 0]

    # ------------------------------------------------------------------ mutation

    def play(self, column: int) -> None:
        """Drop a piece for the current player into ``column``.

        Raises ``ValueError`` if the column is out of range, the column is
        full, or the game is already over.
        """
        if not (0 <= column < COLS):
            raise ValueError(f"Column {column} out of range [0, {COLS}).")
        if self.is_terminal():
            raise ValueError("Cannot play: game is already over.")

        # Find the lowest empty row in this column. We scan from the bottom
        # (largest row index) upward so the first empty cell we hit is where
        # gravity drops the piece.
        target_row: int | None = None
        for r in range(ROWS - 1, -1, -1):
            if self._grid[r, column] == 0:
                target_row = r
                break
        if target_row is None:
            raise ValueError(f"Column {column} is full.")

        self._grid[target_row, column] = self.current_player()
        self._move_count += 1
        self._last_move = (target_row, column)
        # Any cached winner verdict is stale now (well, only stale if the
        # previous state was non-terminal, but resetting the cache is cheap).
        self._winner_cached = False
        self._winner_cache = None

    # ------------------------------------------------------------------ termination

    def winner(self) -> int | None:
        """Return ``+1`` / ``-1`` if a player has won, ``0`` if drawn,
        ``None`` if the game is still ongoing.

        We use a localized check around ``self._last_move`` because only the
        last piece played can have created a new line of 4 — earlier pieces
        were already on the board and didn't win then.
        """
        if self._winner_cached:
            return self._winner_cache

        if self._last_move is None:
            # No moves yet → game is ongoing.
            self._winner_cached = True
            self._winner_cache = None
            return None

        last_r, last_c = self._last_move
        piece = int(self._grid[last_r, last_c])
        # piece is the player who *just* moved. A win belongs to them.

        for dr, dc in _DIRECTIONS:
            count = 1  # the piece just played
            # Walk forward along (dr, dc).
            r, c = last_r + dr, last_c + dc
            while 0 <= r < ROWS and 0 <= c < COLS and self._grid[r, c] == piece:
                count += 1
                r += dr
                c += dc
            # Walk backward along (-dr, -dc).
            r, c = last_r - dr, last_c - dc
            while 0 <= r < ROWS and 0 <= c < COLS and self._grid[r, c] == piece:
                count += 1
                r -= dr
                c -= dc
            if count >= WIN_LENGTH:
                self._winner_cached = True
                self._winner_cache = piece
                return piece

        # No winner. Is the board full? (move_count == ROWS * COLS → draw.)
        if self._move_count >= ROWS * COLS:
            self._winner_cached = True
            self._winner_cache = 0
            return 0

        self._winner_cached = True
        self._winner_cache = None
        return None

    def is_terminal(self) -> bool:
        return self.winner() is not None

    # ------------------------------------------------------------------ tensor view

    def to_tensor(self) -> np.ndarray:
        """Return a ``(3, 6, 7)`` float32 tensor in current-player perspective.

        Channel 0: 1.0 where the current player has pieces.
        Channel 1: 1.0 where the opponent has pieces.
        Channel 2: uniform fill (1.0 if Player 1 to move, else 0.0).

        Why current-player perspective? AlphaZero-style networks are typically
        trained as if "the side to move" is always the same color. This means
        we don't have to learn separate features for Player 1 vs Player 2 —
        the network sees a symmetric problem. Channel 2 still tells the
        network *which* absolute player is on the move, which can matter if
        first-move advantage matters (and in Connect Four it definitely does
        — Player 1 with perfect play wins).
        """
        me = self.current_player()
        opp = -me
        tensor = np.zeros((3, ROWS, COLS), dtype=np.float32)
        tensor[0] = (self._grid == me).astype(np.float32)
        tensor[1] = (self._grid == opp).astype(np.float32)
        tensor[2] = 1.0 if me == 1 else 0.0
        return tensor

    # ------------------------------------------------------------------ copy / hash

    def copy(self) -> "ConnectFourBoard":
        """Cheap copy for MCTS branching.

        We bypass ``__init__`` and copy the small fixed-size pieces of state
        directly. ``np.ndarray.copy()`` is the dominant cost; everything
        else is constant-time.
        """
        new = ConnectFourBoard.__new__(ConnectFourBoard)
        new._grid = self._grid.copy()
        new._move_count = self._move_count
        new._last_move = self._last_move
        new._winner_cache = self._winner_cache
        new._winner_cached = self._winner_cached
        return new

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConnectFourBoard):
            return NotImplemented
        # Two positions are equal if their grids are equal. Move count is
        # implicit in the grid (number of non-zero cells), so we don't need
        # to compare it separately.
        return np.array_equal(self._grid, other._grid)

    def __hash__(self) -> int:
        # Canonical bytes representation. Useful if we ever add a
        # transposition table to MCTS.
        return hash(self._grid.tobytes())

    # ------------------------------------------------------------------ debugging

    def __repr__(self) -> str:
        symbols = {0: ".", 1: "X", -1: "O"}
        rows = ["|" + "|".join(symbols[int(v)] for v in row) + "|" for row in self._grid]
        footer = " " + " ".join(str(c) for c in range(COLS))
        return "\n".join(rows + [footer])
