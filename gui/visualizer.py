"""
gui/visualizer.py — Board rendering, play panel, and analysis panel.

Three public classes:
  BoardWidget   — tkinter.Canvas-based Connect Four renderer with policy overlay.
  PlayPanel     — Full "play vs checkpoint" experience with embedded matplotlib chart.
  AnalyzePanel  — Training metrics dashboard and checkpoint scrubber.

Threading model
---------------
All CustomTkinter / tkinter calls must happen on the main thread.  Slow work
(MCTS search, checkpoint loading) is dispatched to daemon threads.  Results
are surfaced back via root.after() calls which are thread-safe.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
from pathlib import Path
from typing import Callable

import numpy as np
import tkinter as tk
import customtkinter as ctk

# Matplotlib embedded in Tk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Project root on path (launch_gui.py adds it; this covers direct imports)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from gui import theme

# ---------------------------------------------------------------------------
# Board geometry
# ---------------------------------------------------------------------------
ROWS, COLS = 6, 7
CELL_PX    = 62          # pixel width/height of each board cell
PAD        = 8           # margin around the grid
RADIUS     = 24          # piece circle radius
# Animation timing: ANIM_STEPS * ANIM_MS ≈ total drop duration in ms.
# Spec asks for ~200–300 ms so the drop is clearly perceptible.
ANIM_STEPS = 12          # animation frames for piece drop
ANIM_MS    = 22          # ms between animation frames  (12 * 22 ≈ 264 ms)
# Pause between consecutive moves so each one reads as a distinct event.
INTER_MOVE_PAUSE_MS = 120

# ---------------------------------------------------------------------------
# Test positions for AnalyzePanel checkpoint scrubber
# ---------------------------------------------------------------------------
TEST_POSITIONS: list[dict] = [
    {"label": "Empty board",                          "moves": []},
    {"label": "Standard opening — center",            "moves": [3]},
    {"label": "Edge opening — column 0",              "moves": [0]},
    {"label": "Both centered",                        "moves": [3, 3]},
    {"label": "Double-centre fork setup",             "moves": [3, 3, 2, 4]},
    {"label": "Horizontal threat P1 — columns 0-2",  "moves": [0, 6, 1, 6, 2]},
    {"label": "Forced win P1 — col 3 wins",          "moves": [0, 6, 1, 6, 2, 6, 3]},
    {"label": "Vertical threat P1 — col 4",          "moves": [4, 3, 4, 3, 4]},
    {"label": "Forced win P1 vertical",              "moves": [4, 3, 4, 3, 4, 3, 4]},
    {"label": "Mid-game balanced",                   "moves": [3, 3, 2, 4, 2, 4, 1, 5]},
    {"label": "Diagonal threat — /",                 "moves": [0, 1, 1, 2, 2, 3, 2, 3, 3]},
    {"label": "Forced diagonal win P1",              "moves": [0, 1, 1, 2, 2, 3, 2, 3, 3, 0, 3]},
    {"label": "Diagonal threat — \\",               "moves": [6, 5, 5, 4, 4, 3, 4, 3, 3]},
    {"label": "Near-full board — P2 to move",        "moves": [0,1,0,1,0,1,2,3,2,3,2,3,4,5,4,5,4,5,6,0,6,1,6,2]},
    {"label": "Two open threats for P1",             "moves": [1, 6, 2, 6, 3, 5]},
    {"label": "Blocked center — symmetrical",        "moves": [3, 3, 3, 3, 2, 4, 2, 4]},
    {"label": "Late game — P1 winning imminently",   "moves": [3, 2, 3, 2, 3, 2]},
    {"label": "P2 builds vertical col 5",            "moves": [0, 5, 1, 5, 2, 5]},
    {"label": "P1 three-in-a-row horizontal open",   "moves": [1, 0, 2, 0, 3]},
    {"label": "Crowded centre — 12 pieces",          "moves": [3,3,3,3,2,4,2,4,2,4,1,5]},
]


def _build_board_from_moves(moves: list[int]) -> "ConnectFourBoard":  # type: ignore[name-defined]
    """Replay a move sequence to produce a board state.  Skips illegal moves."""
    from core.game import ConnectFourBoard
    board = ConnectFourBoard()
    for col in moves:
        if board.is_terminal():
            break
        if col in board.legal_moves():
            board.play(col)
    return board


# ===========================================================================
# BoardWidget
# ===========================================================================

class BoardWidget(ctk.CTkFrame):
    """
    Renders a 6×7 Connect Four board using tkinter.Canvas.

    Public API
    ----------
    set_board(board)           — full redraw from a ConnectFourBoard instance.
    set_policy_overlay(probs)  — list/array of 7 floats, one per column.
    set_value_estimate(value)  — float in [-1, +1] for the value gauge.
    bind_column_click(cb)      — cb(col: int) called when user clicks a column.
    enable_clicks(flag)        — enable or disable click handling.
    clear()                    — reset to empty board state.
    """

    def __init__(self, master: tk.Misc, **kw):
        super().__init__(master, **{**theme.STYLES["panel"], **kw})
        self._callback: Callable[[int], None] | None = None
        self._clicks_enabled: bool = False
        self._policy: list[float] = [0.0] * COLS
        self._show_policy: bool = True
        self._value: float = 0.0
        self._grid_state: np.ndarray = np.zeros((ROWS, COLS), dtype=int)
        self._anim_queue: list[tuple[int, int, int, int]] = []  # (piece, start_row, end_row, col)
        self._anim_active: bool = False

        # Canvas size
        canvas_w = COLS * CELL_PX + 2 * PAD
        canvas_h = ROWS * CELL_PX + 2 * PAD + 32  # +32 for value gauge

        self._canvas = tk.Canvas(
            self,
            width=canvas_w,
            height=canvas_h,
            bg=theme.BG_DEEP,
            highlightthickness=0,
        )
        self._canvas.pack(padx=4, pady=4)
        self._canvas.bind("<Button-1>", self._on_click)
        self._draw_empty_board()
        self._draw_value_gauge()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_board(self, board: "ConnectFourBoard") -> None:  # type: ignore[name-defined]
        self._grid_state = board.grid.copy()
        self._redraw_pieces()

    def set_policy_overlay(self, probabilities: list[float] | np.ndarray) -> None:
        self._policy = list(probabilities)
        self._redraw_policy_bars()

    def set_value_estimate(self, value: float) -> None:
        self._value = float(value)
        self._draw_value_gauge()

    def bind_column_click(self, callback: Callable[[int], None]) -> None:
        self._callback = callback

    def enable_clicks(self, flag: bool) -> None:
        self._clicks_enabled = flag

    def clear(self) -> None:
        self._grid_state = np.zeros((ROWS, COLS), dtype=int)
        self._policy = [0.0] * COLS
        self._value = 0.0
        self._draw_empty_board()
        self._draw_value_gauge()

    def toggle_policy(self, flag: bool) -> None:
        self._show_policy = flag
        self._redraw_policy_bars()

    def animate_drop(self, player: int, col: int, end_row: int) -> None:
        """Animate a piece dropping from row 0 to end_row in the given column."""
        self._anim_queue.append((player, 0, end_row, col))
        if not self._anim_active:
            self._step_animation()

    # ------------------------------------------------------------------
    # Internal drawing
    # ------------------------------------------------------------------

    def _cell_xy(self, row: int, col: int) -> tuple[float, float, float, float]:
        """Return (x1, y1, x2, y2) for a circle in a cell."""
        cx = PAD + col * CELL_PX + CELL_PX // 2
        cy = PAD + row * CELL_PX + CELL_PX // 2
        return cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS

    def _piece_color(self, player: int) -> str:
        # core.game uses signed values in the grid: +1 for Player 1, -1 for
        # Player 2, 0 for empty.  Earlier passes only matched against 1/2,
        # which silently fell through to the empty-cell color and made P2
        # pieces invisible — the actual root cause of the visibility bug,
        # NOT the constants themselves.  We accept both encodings (1/-1 and
        # 1/2) so this function is robust to either representation.
        if player == 1:
            return theme.PIECE_P1
        if player == -1 or player == 2:
            return theme.PIECE_P2
        return theme.BG_ELEVATED   # empty

    def _draw_empty_board(self) -> None:
        self._canvas.delete("all")
        for r in range(ROWS):
            for c in range(COLS):
                x1, y1, x2, y2 = self._cell_xy(r, c)
                # Cell border
                self._canvas.create_rectangle(
                    PAD + c * CELL_PX, PAD + r * CELL_PX,
                    PAD + (c + 1) * CELL_PX, PAD + (r + 1) * CELL_PX,
                    outline=theme.GRID_LINE, fill=theme.BG_PANEL, width=1,
                )
                # Empty circle
                self._canvas.create_oval(
                    x1, y1, x2, y2,
                    fill=theme.BG_ELEVATED, outline=theme.GRID_LINE, width=1,
                    tags=f"cell_{r}_{c}",
                )

    def _redraw_pieces(self) -> None:
        for r in range(ROWS):
            for c in range(COLS):
                player = self._grid_state[r, c]
                x1, y1, x2, y2 = self._cell_xy(r, c)
                self._canvas.delete(f"cell_{r}_{c}")
                # Empty cells get the subtle GRID_LINE hairline; P1/P2
                # pieces get a thicker PIECE_OUTLINE so they read clearly
                # regardless of theme.
                # Empty cells (player==0) get the subtle hairline; any
                # non-zero player value (1, -1, or 2) is a real piece and
                # gets the thicker amber outline.
                if player == 0:
                    outline_color = theme.GRID_LINE
                    outline_width = 1
                else:
                    outline_color = theme.PIECE_OUTLINE
                    outline_width = 2
                self._canvas.create_oval(
                    x1, y1, x2, y2,
                    fill=self._piece_color(player),
                    outline=outline_color, width=outline_width,
                    tags=f"cell_{r}_{c}",
                )
        self._redraw_policy_bars()

    def _redraw_policy_bars(self) -> None:
        self._canvas.delete("policy")
        if not self._show_policy:
            return
        max_bar_h = CELL_PX - 6
        bar_top   = PAD - 20  # sits just above the board rows
        for c in range(COLS):
            if c >= len(self._policy):
                break
            prob = max(0.0, min(1.0, self._policy[c]))
            if prob < 0.01:
                continue
            bar_h = max(2, int(prob * max_bar_h))
            cx = PAD + c * CELL_PX + CELL_PX // 2
            bw = CELL_PX // 3
            self._canvas.create_rectangle(
                cx - bw // 2, bar_top,
                cx + bw // 2, bar_top + bar_h,
                fill=theme.ACCENT_ACTIVE, outline="", stipple="gray50",
                tags="policy",
            )

    def _draw_value_gauge(self) -> None:
        self._canvas.delete("gauge")
        board_bottom = PAD + ROWS * CELL_PX + 4
        gauge_h = 10
        total_w = COLS * CELL_PX
        cx = PAD + total_w // 2
        # Background track
        self._canvas.create_rectangle(
            PAD, board_bottom, PAD + total_w, board_bottom + gauge_h,
            fill=theme.BG_ELEVATED, outline=theme.GRID_LINE, width=1, tags="gauge",
        )
        # Filled portion based on value in [-1, +1]
        norm = (self._value + 1.0) / 2.0  # 0..1
        if norm > 0.5:
            fill_color = theme.ACCENT_ACTIVE
            self._canvas.create_rectangle(
                cx, board_bottom, PAD + int(norm * total_w), board_bottom + gauge_h,
                fill=fill_color, outline="", tags="gauge",
            )
        elif norm < 0.5:
            fill_color = theme.ACCENT_WARN
            self._canvas.create_rectangle(
                PAD + int(norm * total_w), board_bottom, cx, board_bottom + gauge_h,
                fill=fill_color, outline="", tags="gauge",
            )
        # Center line
        self._canvas.create_line(cx, board_bottom, cx, board_bottom + gauge_h,
                                 fill=theme.TEXT_MUTED, width=1, tags="gauge")
        # Value label
        self._canvas.create_text(
            PAD + total_w + 36, board_bottom + gauge_h // 2,
            text=f"{self._value:+.2f}", fill=theme.TEXT_SECONDARY,
            font=(theme._jetbrains_resolved, 9), anchor="e", tags="gauge",
        )

    # ------------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------------

    def _step_animation(self) -> None:
        if not self._anim_queue:
            self._anim_active = False
            return
        self._anim_active = True
        player, cur_row, end_row, col = self._anim_queue[0]

        # Erase previous animation piece
        self._canvas.delete("anim_piece")

        # Draw current frame
        x1, y1, x2, y2 = self._cell_xy(cur_row, col)
        self._canvas.create_oval(
            x1, y1, x2, y2,
            fill=self._piece_color(player),
            outline=theme.PIECE_OUTLINE, width=2,
            tags="anim_piece",
        )

        if cur_row < end_row:
            self._anim_queue[0] = (player, cur_row + 1, end_row, col)
            self._canvas.after(ANIM_MS, self._step_animation)
        else:
            # Animation complete: commit to grid state, redraw
            self._canvas.delete("anim_piece")
            self._anim_queue.pop(0)
            self._redraw_pieces()
            self._canvas.after(10, self._step_animation)

    # ------------------------------------------------------------------
    # Click handling
    # ------------------------------------------------------------------

    def _on_click(self, event: tk.Event) -> None:
        if not self._clicks_enabled or self._callback is None:
            return
        col = (event.x - PAD) // CELL_PX
        if 0 <= col < COLS:
            self._callback(col)


# ===========================================================================
# PlayPanel
# ===========================================================================

class PlayPanel(ctk.CTkFrame):
    """
    Full play-against-checkpoint experience.

    Layout (left: board + controls, right: AI insights sidebar).
    """

    def __init__(self, master: tk.Misc, **kw):
        super().__init__(master, fg_color=theme.BG_DEEP, **kw)
        self._board_state: "ConnectFourBoard | None" = None  # type: ignore[name-defined]
        self._network = None
        self._mcts = None
        self._ai_thinking: bool = False
        self._human_player: int = 1
        self._result_text: str = ""
        self._ai_thread: threading.Thread | None = None
        self._check_q: queue.Queue = queue.Queue()

        self._build_ui()
        self._refresh_checkpoints()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---- Left column: board area ------------------------------------
        left = ctk.CTkFrame(self, **theme.STYLES["panel"])
        left.grid(row=0, column=0, padx=(8, 4), pady=8, sticky="nsew")

        # Help text — short description for viewers who didn't build this.
        help_text = (
            "Play Connect Four against any saved checkpoint. The right panel\n"
            "shows which columns the AI considers best (POLICY) and how\n"
            "confident it is in the current position (VALUE, -1 = losing,\n"
            "+1 = winning)."
        )
        ctk.CTkLabel(left, text=help_text, **theme.STYLES["label_secondary"],
                     font=(theme._jetbrains_resolved, 9, "normal"),
                     justify="left").pack(anchor="w", padx=10, pady=(8, 0))

        # Checkpoint selector row
        ckpt_row = ctk.CTkFrame(left, fg_color="transparent")
        ckpt_row.pack(fill="x", padx=8, pady=(8, 4))
        ctk.CTkLabel(ckpt_row, text="CHECKPOINT:", **theme.STYLES["label"],
                     font=theme.FONT_BODY()).pack(side="left")
        self._ckpt_var = ctk.StringVar(value="-- none --")
        self._ckpt_menu = ctk.CTkOptionMenu(
            ckpt_row, variable=self._ckpt_var,
            command=self._on_ckpt_selected, **theme.STYLES["dropdown"],
        )
        self._ckpt_menu.pack(side="left", padx=(4, 0))

        # AI checkpoint detail label — shows which checkpoint is loaded.
        self._ckpt_detail_label = ctk.CTkLabel(
            left, text="Playing against: (no checkpoint loaded)",
            **theme.STYLES["label_muted"], font=theme.FONT_BODY(9),
        )
        self._ckpt_detail_label.pack(anchor="w", padx=10, pady=(0, 4))

        # Current-player turn indicator — always tells the viewer whose turn it is.
        self._turn_label = ctk.CTkLabel(
            left, text="", **theme.STYLES["label"],
            font=theme.FONT_HEADER(12),
        )
        self._turn_label.pack(pady=(2, 2))

        # Board
        self._board_widget = BoardWidget(left)
        self._board_widget.pack(padx=8, pady=4)
        self._board_widget.bind_column_click(self._human_move)

        # Result label
        self._result_label = ctk.CTkLabel(left, text="", **theme.STYLES["label"],
                                          font=theme.FONT_HEADER(14))
        self._result_label.pack(pady=(0, 4))

        # Controls row
        ctrl = ctk.CTkFrame(left, fg_color="transparent")
        ctrl.pack(fill="x", padx=8, pady=(0, 8))
        ctk.CTkButton(ctrl, text="New Game", command=self._new_game,
                      **theme.STYLES["button_active"], font=theme.FONT_BODY()).pack(side="left", padx=2)
        ctk.CTkButton(ctrl, text="Undo", command=self._undo,
                      **theme.STYLES["button"], font=theme.FONT_BODY()).pack(side="left", padx=2)

        # Who goes first
        first_row = ctk.CTkFrame(left, fg_color="transparent")
        first_row.pack(fill="x", padx=8, pady=(0, 4))
        ctk.CTkLabel(first_row, text="HUMAN PLAYS:", **theme.STYLES["label_secondary"],
                     font=theme.FONT_BODY()).pack(side="left")
        self._human_var = ctk.StringVar(value="Player 1")
        ctk.CTkOptionMenu(first_row, variable=self._human_var,
                          values=["Player 1", "Player 2"],
                          command=self._on_human_choice,
                          **theme.STYLES["dropdown"],
                          font=theme.FONT_BODY()).pack(side="left", padx=4)

        # Sims slider
        sim_row = ctk.CTkFrame(left, fg_color="transparent")
        sim_row.pack(fill="x", padx=8, pady=(0, 8))
        self._sims_label = ctk.CTkLabel(sim_row, text="SIMS: 200",
                                        **theme.STYLES["label_secondary"],
                                        font=theme.FONT_BODY())
        self._sims_label.pack(side="left")
        self._sims_slider = ctk.CTkSlider(
            sim_row, from_=50, to=800, number_of_steps=30,
            command=self._on_sims_change, **theme.STYLES["slider"],
        )
        self._sims_slider.set(200)
        self._sims_slider.pack(side="left", fill="x", expand=True, padx=(8, 0))

        # Thinking bar
        self._think_bar = ctk.CTkProgressBar(left, mode="indeterminate",
                                              **theme.STYLES["progressbar"])
        self._think_bar.pack(fill="x", padx=8, pady=(0, 4))
        self._think_bar.set(0)

        # ---- Right column: AI insights ----------------------------------
        right = ctk.CTkFrame(self, **theme.STYLES["panel"])
        right.grid(row=0, column=1, padx=(4, 8), pady=8, sticky="nsew")
        right.grid_rowconfigure(2, weight=1)
        right.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(right, text="> POLICY DISTRIBUTION // LIVE",
                     **theme.STYLES["label"], font=theme.FONT_HEADER()).grid(
            row=0, column=0, padx=8, pady=(8, 0), sticky="w")

        # Plain-language caption explaining what the bars mean.  Without
        # this, a viewer could mistake them for loss values or some other
        # metric.
        ctk.CTkLabel(
            right,
            text=("After each AI move, these bars show how strongly the AI\n"
                  "considered each column. Tall bar = strongly preferred.\n"
                  "Mostly equal bars = no strong opinion. As training\n"
                  "progresses, these bars get more peaked."),
            **theme.STYLES["label_secondary"],
            font=(theme._jetbrains_resolved, 9, "normal"),
            justify="left",
        ).grid(row=1, column=0, padx=8, pady=(0, 4), sticky="w")

        # Matplotlib bar chart
        self._fig_play = Figure(figsize=(3.2, 2.2), dpi=90)
        self._ax_play  = self._fig_play.add_subplot(111)
        theme.apply_mpl_style(self._fig_play)
        self._ax_play.set_title("> POLICY", color=theme.TEXT_SECONDARY, fontsize=9)
        self._canvas_play = FigureCanvasTkAgg(self._fig_play, master=right)
        self._canvas_play.get_tk_widget().grid(row=2, column=0, padx=8, pady=4, sticky="nsew")

        # Value readout
        self._value_label = ctk.CTkLabel(right, text="VALUE: ---",
                                         **theme.STYLES["label"], font=theme.FONT_DISPLAY(18))
        self._value_label.grid(row=3, column=0, padx=8, pady=(0, 0))

        # Caption for the value scalar.
        ctk.CTkLabel(
            right,
            text=("VALUE shows the AI's gut feeling about who's winning.\n"
                  "Positive = AI thinks current player is winning;\n"
                  "negative = losing; near zero = tossup."),
            **theme.STYLES["label_muted"],
            font=(theme._jetbrains_resolved, 9, "normal"),
            justify="center",
        ).grid(row=4, column=0, padx=8, pady=(0, 6), sticky="ew")

        # Policy overlay checkbox
        self._overlay_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(right, text="Show policy overlay", variable=self._overlay_var,
                        command=self._on_overlay_toggle,
                        **theme.STYLES["checkbox"], font=theme.FONT_BODY()).grid(
            row=5, column=0, padx=8, pady=(0, 8), sticky="w")

    # ------------------------------------------------------------------
    # Checkpoint management
    # ------------------------------------------------------------------

    def _refresh_checkpoints(self) -> None:
        ckpt_dir = _PROJECT_ROOT / "checkpoints"
        pts = sorted(ckpt_dir.glob("iter_*.pt"), key=lambda p: p.name)
        names = [p.name for p in pts]
        if names:
            self._ckpt_menu.configure(values=names)
            self._ckpt_var.set(names[-1])
            self._load_checkpoint(pts[-1])
        else:
            self._ckpt_menu.configure(values=["-- no checkpoints --"])
            self._ckpt_var.set("-- no checkpoints --")

    def _on_ckpt_selected(self, name: str) -> None:
        path = _PROJECT_ROOT / "checkpoints" / name
        if path.exists():
            self._load_checkpoint(path)

    def _load_checkpoint(self, path: Path) -> None:
        import torch
        from core.trainer import load_checkpoint
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            net, _, iter_num = load_checkpoint(path, device=device)
            net.eval()
            self._network = net
            sims = int(self._sims_slider.get())
            from core.mcts import MCTS
            self._mcts = MCTS(net, num_simulations=sims, device=device)
            # Update the visible "playing against" detail label.
            self._ckpt_detail_label.configure(
                text=f"Playing against: {path.name}  (trained {iter_num} iterations)")
        except Exception as e:
            print(f"[PlayPanel] Failed to load checkpoint {path}: {e}")
            self._ckpt_detail_label.configure(
                text=f"Playing against: (failed to load {path.name})")

    # ------------------------------------------------------------------
    # Game logic
    # ------------------------------------------------------------------

    def _new_game(self) -> None:
        from core.game import ConnectFourBoard
        self._board_state = ConnectFourBoard()
        self._move_history: list["ConnectFourBoard"] = []  # type: ignore[name-defined]
        self._board_widget.clear()
        self._result_label.configure(text="")
        self._result_text = ""
        self._board_widget.enable_clicks(False)
        self._update_turn_label("")

        # Reload MCTS with current sim count in case it changed
        if self._network:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            sims = int(self._sims_slider.get())
            from core.mcts import MCTS
            self._mcts = MCTS(self._network, num_simulations=sims, device=device)

        self._human_player = 1 if self._human_var.get() == "Player 1" else 2
        self._update_display()

        # If AI goes first
        if self._board_state.current_player() != self._human_player:
            self._ai_move()
        else:
            self._board_widget.enable_clicks(True)
            self._update_turn_label("your_turn")

    def _undo(self) -> None:
        if not hasattr(self, "_move_history") or len(self._move_history) < 2:
            return
        # Pop two moves (human + AI)
        self._move_history.pop()
        self._move_history.pop()
        self._board_state = self._move_history[-1].copy() if self._move_history else None
        if self._board_state is None:
            from core.game import ConnectFourBoard
            self._board_state = ConnectFourBoard()
        self._board_widget.set_board(self._board_state)
        self._board_widget.enable_clicks(True)
        self._result_label.configure(text="")

    def _human_move(self, col: int) -> None:
        if self._board_state is None or self._ai_thinking:
            return
        if col not in self._board_state.legal_moves():
            return
        if self._board_state.current_player() != self._human_player:
            return

        # Save history for undo
        if not hasattr(self, "_move_history"):
            self._move_history = []
        self._move_history.append(self._board_state.copy())

        # Find landing row for animation
        for r in range(ROWS - 1, -1, -1):
            if self._board_state.grid[r, col] == 0:
                land_row = r
                break
        else:
            return

        self._board_state.play(col)
        self._board_widget.animate_drop(self._human_player, col, land_row)
        self._board_widget.after(ANIM_STEPS * ANIM_MS + 30, lambda: self._post_move())

    def _post_move(self) -> None:
        if self._board_state is None:
            return
        self._board_widget.set_board(self._board_state)
        if self._board_state.is_terminal():
            self._show_result()
            return
        self._board_widget.enable_clicks(False)
        # Brief pause between consecutive moves so the transition reads cleanly.
        self._board_widget.after(INTER_MOVE_PAUSE_MS, self._ai_move)

    def _ai_move(self) -> None:
        if self._mcts is None or self._board_state is None:
            self._board_widget.enable_clicks(True)
            return
        self._ai_thinking = True
        self._think_bar.start()
        self._update_turn_label("ai_thinking")
        board_copy = self._board_state.copy()

        def run():
            visits = self._mcts.run(board_copy, add_dirichlet_noise=False)
            self._check_q.put(visits)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        self._board_widget.after(100, self._poll_ai_result)

    def _poll_ai_result(self) -> None:
        try:
            visits = self._check_q.get_nowait()
        except queue.Empty:
            self._board_widget.after(100, self._poll_ai_result)
            return

        self._ai_thinking = False
        self._think_bar.stop()
        self._think_bar.set(0)

        if not visits or self._board_state is None:
            self._board_widget.enable_clicks(True)
            return

        # Choose best move
        col = max(visits, key=visits.get)
        total = sum(visits.values()) or 1
        policy = [visits.get(c, 0) / total for c in range(COLS)]

        # Find landing row
        for r in range(ROWS - 1, -1, -1):
            if self._board_state.grid[r, col] == 0:
                land_row = r
                break
        else:
            self._board_widget.enable_clicks(True)
            return

        ai_player = self._board_state.current_player()
        if not hasattr(self, "_move_history"):
            self._move_history = []
        self._move_history.append(self._board_state.copy())
        self._board_state.play(col)

        self._board_widget.animate_drop(ai_player, col, land_row)
        self._board_widget.set_policy_overlay(policy)
        self._update_policy_chart(policy)
        self._update_value_display()

        def after_ai():
            if self._board_state is None:
                return
            self._board_widget.set_board(self._board_state)
            if self._board_state.is_terminal():
                self._show_result()
            else:
                self._board_widget.enable_clicks(True)
                self._update_turn_label("your_turn")

        self._board_widget.after(ANIM_STEPS * ANIM_MS + INTER_MOVE_PAUSE_MS, after_ai)

    def _update_display(self) -> None:
        if self._board_state:
            self._board_widget.set_board(self._board_state)

    def _show_result(self) -> None:
        self._board_widget.enable_clicks(False)
        self._update_turn_label("game_over")
        w = self._board_state.winner() if self._board_state else None
        if w is None:
            text = "DRAW"
        elif w == self._human_player:
            text = "YOU WIN"
        else:
            text = "AI WINS"
        self._result_label.configure(text=f"> {text}", text_color=theme.ACCENT_ACTIVE)

    def _update_turn_label(self, state: str) -> None:
        """Update the current-player turn indicator above the board."""
        if state == "your_turn":
            self._turn_label.configure(text="> YOUR TURN", text_color=theme.ACCENT_ACTIVE)
        elif state == "ai_thinking":
            self._turn_label.configure(text="> AI THINKING...", text_color=theme.TEXT_SECONDARY)
        elif state == "game_over":
            self._turn_label.configure(text="> GAME OVER", text_color=theme.TEXT_MUTED)
        else:
            self._turn_label.configure(text="")

    def _update_policy_chart(self, policy: list[float]) -> None:
        self._ax_play.clear()
        theme.apply_mpl_style(self._fig_play)
        cols_lbl = [str(c) for c in range(COLS)]
        bars = self._ax_play.bar(cols_lbl, policy, color=theme.MPL_POLICY, width=0.6)
        self._ax_play.set_ylim(0, 1)
        self._ax_play.set_title("> POLICY", color=theme.TEXT_SECONDARY, fontsize=9)
        self._ax_play.set_ylabel("prob", color=theme.TEXT_SECONDARY, fontsize=8)
        self._canvas_play.draw_idle()

    def _update_value_display(self) -> None:
        if self._network is None or self._board_state is None:
            return
        import torch
        device = next(self._network.parameters()).device
        arr = self._board_state.to_tensor()
        tensor = torch.from_numpy(arr).float().unsqueeze(0).to(device)
        with torch.no_grad():
            _, val = self._network(tensor)
        v = float(val.item())
        self._board_widget.set_value_estimate(v)
        self._value_label.configure(text=f"VALUE: {v:+.3f}")

    def _on_sims_change(self, val: float) -> None:
        self._sims_label.configure(text=f"SIMS: {int(val)}")

    def _on_human_choice(self, _: str) -> None:
        pass  # takes effect on next New Game

    def _on_overlay_toggle(self) -> None:
        self._board_widget.toggle_policy(self._overlay_var.get())


# ===========================================================================
# AnalyzePanel
# ===========================================================================

class AnalyzePanel(ctk.CTkFrame):
    """
    Training metrics dashboard and interactive checkpoint scrubber.
    """

    def __init__(self, master: tk.Misc, **kw):
        super().__init__(master, fg_color=theme.BG_DEEP, **kw)
        self._test_pos_idx: int = 0
        self._checkpoint_files: list[Path] = []
        self._current_net = None
        self._current_ckpt_iter: int = 0
        self._build_ui()
        self._load_metrics()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.grid_rowconfigure(0, weight=2)
        self.grid_rowconfigure(1, weight=3)
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # ---- Top: metrics charts ----------------------------------------
        top = ctk.CTkFrame(self, **theme.STYLES["panel"])
        top.grid(row=0, column=0, padx=8, pady=(8, 4), sticky="nsew")
        ctk.CTkLabel(top, text="> CONVERGENCE LOG", **theme.STYLES["label"],
                     font=theme.FONT_HEADER()).pack(anchor="w", padx=8, pady=(6, 0))
        # Educational caption block — explains all three charts together so a
        # viewer can read the metrics without external documentation.
        analyze_help = (
            "POLICY LOSS  : how wrong the network's first instinct is vs. deep MCTS thinking. "
            "Lower = better strategy internalized.\n"
            "VALUE LOSS   : how wrong the network's win/loss predictions are. Lower = better "
            "calibrated. May rise temporarily as games get more complex (normal).\n"
            "WIN RATES    : green vs random, blue vs simple heuristic, amber vs prior version. "
            "Climbing blue line = real strategy being learned."
        )
        ctk.CTkLabel(
            top, text=analyze_help,
            **theme.STYLES["label_secondary"],
            font=(theme._jetbrains_resolved, 9, "normal"),
            justify="left",
        ).pack(anchor="w", padx=10, pady=(0, 4))

        self._fig_metrics = Figure(figsize=(10, 2.6), dpi=90)
        self._axes = self._fig_metrics.subplots(1, 3)
        theme.apply_mpl_style(self._fig_metrics)
        for ax, title in zip(self._axes, ["> POLICY LOSS", "> VALUE LOSS", "> WIN RATES"]):
            ax.set_title(title, color=theme.TEXT_SECONDARY, fontsize=8)
        self._canvas_metrics = FigureCanvasTkAgg(self._fig_metrics, master=top)
        self._canvas_metrics.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        # ---- Middle: checkpoint scrubber --------------------------------
        mid = ctk.CTkFrame(self, **theme.STYLES["panel"])
        mid.grid(row=1, column=0, padx=8, pady=4, sticky="nsew")
        mid.grid_columnconfigure(0, weight=1)
        mid.grid_columnconfigure(1, weight=0)
        mid.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(mid, text="> CHECKPOINT SCRUBBER",
                     **theme.STYLES["label"], font=theme.FONT_HEADER()).grid(
            row=0, column=0, columnspan=2, padx=8, pady=(6, 0), sticky="w")

        # Slider
        slider_row = ctk.CTkFrame(mid, fg_color="transparent")
        slider_row.grid(row=1, column=0, columnspan=2, padx=8, pady=4, sticky="ew")
        self._scrub_label = ctk.CTkLabel(slider_row, text="iter: --",
                                         **theme.STYLES["label_secondary"], font=theme.FONT_BODY())
        self._scrub_label.pack(side="left")
        self._scrub_slider = ctk.CTkSlider(
            slider_row, from_=0, to=1, number_of_steps=1,
            command=self._on_scrub, **theme.STYLES["slider"],
        )
        self._scrub_slider.pack(side="left", fill="x", expand=True, padx=(8, 0))

        # Board preview + policy chart
        preview_frame = ctk.CTkFrame(mid, fg_color="transparent")
        preview_frame.grid(row=2, column=0, padx=8, pady=4, sticky="nsew")
        mid.grid_rowconfigure(2, weight=1)

        # Wrap the preview board in a vertical container so we can hang a
        # caption underneath it explaining what the scrubber is showing.
        board_col = ctk.CTkFrame(preview_frame, fg_color="transparent")
        board_col.pack(side="left", padx=(0, 8))
        self._preview_board = BoardWidget(board_col)
        self._preview_board.pack()
        ctk.CTkLabel(
            board_col,
            text=("Same position, different checkpoints. Drag the iteration\n"
                  "slider above to see how the network's evaluation changed\n"
                  "over training."),
            **theme.STYLES["label_muted"],
            font=theme.FONT_BODY(9),
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        # Policy for test position
        right_pv = ctk.CTkFrame(preview_frame, **theme.STYLES["panel"])
        right_pv.pack(side="left", fill="both", expand=True)
        self._pos_label = ctk.CTkLabel(right_pv, text="", **theme.STYLES["label_secondary"],
                                       font=theme.FONT_BODY())
        self._pos_label.pack(anchor="w", padx=8, pady=(6, 0))
        # Educational caption above the bar chart so viewers know the bars
        # represent the AI's column preferences, not loss values.
        ctk.CTkLabel(
            right_pv,
            text="> POLICY  (probability the network assigns to each column)",
            **theme.STYLES["label_secondary"], font=theme.FONT_BODY(9),
            justify="left",
        ).pack(anchor="w", padx=8, pady=(0, 0))
        self._fig_pos = Figure(figsize=(3.0, 2.0), dpi=90)
        self._ax_pos  = self._fig_pos.add_subplot(111)
        theme.apply_mpl_style(self._fig_pos)
        self._canvas_pos = FigureCanvasTkAgg(self._fig_pos, master=right_pv)
        self._canvas_pos.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._val_pos_label = ctk.CTkLabel(right_pv, text="value: ---",
                                           **theme.STYLES["label"], font=theme.FONT_DISPLAY(16))
        self._val_pos_label.pack(pady=(0, 0))
        # Caption explaining what the value scalar means.
        ctk.CTkLabel(
            right_pv,
            text=("Network's evaluation of this position.\n"
                  "-1 = current player loses, +1 = current player wins, 0 = tossup."),
            **theme.STYLES["label_muted"], font=theme.FONT_BODY(9),
            justify="center",
        ).pack(pady=(0, 6))

        # Prev/Next buttons
        nav = ctk.CTkFrame(preview_frame, fg_color="transparent")
        nav.pack(side="left", padx=8)
        ctk.CTkButton(nav, text="< PREV", command=self._prev_pos,
                      **theme.STYLES["button"], font=theme.FONT_BODY(), width=80).pack(pady=4)
        ctk.CTkButton(nav, text="NEXT >", command=self._next_pos,
                      **theme.STYLES["button"], font=theme.FONT_BODY(), width=80).pack(pady=4)

        # ---- Bottom: summary stats ---------------------------------------
        bot = ctk.CTkFrame(self, **theme.STYLES["panel"])
        bot.grid(row=2, column=0, padx=8, pady=(4, 8), sticky="ew")
        self._stats_label = ctk.CTkLabel(bot, text="", **theme.STYLES["label_secondary"],
                                         font=theme.FONT_BODY(), justify="left")
        self._stats_label.pack(anchor="w", padx=12, pady=6)

    # ------------------------------------------------------------------
    # Metrics loading
    # ------------------------------------------------------------------

    def _load_metrics(self) -> None:
        log_path = _PROJECT_ROOT / "logs" / "training.jsonl"
        records: list[dict] = []
        if log_path.exists():
            with open(log_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        self._records = records
        self._plot_metrics(records)
        self._refresh_scrubber()
        self._update_stats(records)

    def _plot_metrics(self, records: list[dict]) -> None:
        ax0, ax1, ax2 = self._axes
        ax0.clear(); ax1.clear(); ax2.clear()
        theme.apply_mpl_style(self._fig_metrics)

        # Empty-state placeholder when no log data exists yet.
        if not records:
            for ax in self._axes:
                ax.set_xticks([]); ax.set_yticks([])
            ax1.text(0.5, 0.5,
                     "NO TRAINING DATA YET\nRUN TRAINING FROM THE TRAIN TAB",
                     ha="center", va="center",
                     color=theme.TEXT_MUTED, fontsize=10,
                     transform=ax1.transAxes)
            self._fig_metrics.tight_layout(pad=1.2)
            self._canvas_metrics.draw_idle()
            return

        # The training log uses field names with the 'mean_' / 'win_rate_'
        # prefix.  Pull them out, dropping rows where the values are missing
        # so sparse win-rate columns (only on checkpoint iterations) plot
        # only at the points that exist.
        iters  = [r.get("iteration", i) for i, r in enumerate(records)]
        p_loss = [r.get("mean_policy_loss", float("nan")) for r in records]
        v_loss = [r.get("mean_value_loss",  float("nan")) for r in records]

        def _filter(field: str) -> tuple[list, list]:
            xs, ys = [], []
            for r in records:
                v = r.get(field)
                if v is not None:
                    xs.append(r.get("iteration"))
                    ys.append(v)
            return xs, ys

        rx, ry = _filter("win_rate_vs_random")
        hx, hy = _filter("win_rate_vs_heuristic")
        px, py = _filter("win_rate_vs_previous")

        ax0.plot(iters, p_loss, color=theme.MPL_LOSS, linewidth=1.5)
        ax0.set_title("> POLICY LOSS", color=theme.TEXT_SECONDARY, fontsize=8)
        ax1.plot(iters, v_loss, color=theme.ACCENT_WARN, linewidth=1.5)
        ax1.set_title("> VALUE LOSS",  color=theme.TEXT_SECONDARY, fontsize=8)
        if rx: ax2.plot(rx, ry, color=theme.ACCENT_ACTIVE, linewidth=1.5,
                        marker="o", markersize=3, label="vs rand")
        if hx: ax2.plot(hx, hy, color=theme.ACCENT_INFO,    linewidth=1.5,
                        marker="o", markersize=3, label="vs heur")
        if px: ax2.plot(px, py, color=theme.TEXT_PRIMARY,   linewidth=1.2,
                        marker="o", markersize=3, linestyle="--", label="vs prev")
        ax2.set_ylim(-0.05, 1.05)
        if rx or hx or px:
            ax2.legend(fontsize=9, framealpha=0.3, labelcolor=theme.TEXT_SECONDARY)
        ax2.set_title("> WIN RATES", color=theme.TEXT_SECONDARY, fontsize=8)

        self._fig_metrics.tight_layout(pad=1.2)
        self._canvas_metrics.draw_idle()

    def _refresh_scrubber(self) -> None:
        ckpt_dir = _PROJECT_ROOT / "checkpoints"
        files = sorted(ckpt_dir.glob("iter_*.pt"), key=lambda p: p.name)
        self._checkpoint_files = files
        n = len(files)
        if n == 0:
            return
        self._scrub_slider.configure(from_=0, to=n - 1, number_of_steps=max(1, n - 1))
        self._scrub_slider.set(n - 1)
        self._load_scrub_checkpoint(n - 1)

    def _on_scrub(self, val: float) -> None:
        idx = int(round(val))
        self._load_scrub_checkpoint(idx)

    def _load_scrub_checkpoint(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._checkpoint_files):
            return
        path = self._checkpoint_files[idx]
        # Extract iteration number from filename
        try:
            self._current_ckpt_iter = int(path.stem.split("_")[1])
        except (IndexError, ValueError):
            self._current_ckpt_iter = idx
        self._scrub_label.configure(text=f"iter: {self._current_ckpt_iter:04d}  ({path.name})")

        def run():
            import torch
            from core.trainer import load_checkpoint
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                net, _, _ = load_checkpoint(path, device=device)
                net.eval()
                self._current_net = net
                self.after(0, self._render_test_position)
            except Exception as e:
                print(f"[AnalyzePanel] Checkpoint load error: {e}")

        threading.Thread(target=run, daemon=True).start()

    def _render_test_position(self) -> None:
        if self._current_net is None:
            return
        pos = TEST_POSITIONS[self._test_pos_idx % len(TEST_POSITIONS)]
        board = _build_board_from_moves(pos["moves"])
        self._preview_board.set_board(board)
        self._pos_label.configure(text=f"> {pos['label']}")

        import torch
        device = next(self._current_net.parameters()).device
        arr = board.to_tensor()
        tensor = torch.from_numpy(arr).float().unsqueeze(0).to(device)
        with torch.no_grad():
            logits, val = self._current_net(tensor)
        import torch.nn.functional as F_
        policy = F_.softmax(logits, dim=-1).squeeze().cpu().numpy().tolist()
        value  = float(val.item())

        # Mask illegal moves
        legal = board.legal_moves()
        masked = [p if c in legal else 0.0 for c, p in enumerate(policy)]
        s = sum(masked) or 1.0
        masked = [v / s for v in masked]

        self._preview_board.set_policy_overlay(masked)
        self._preview_board.set_value_estimate(value)
        self._val_pos_label.configure(text=f"value: {value:+.3f}")

        # Update position policy bar chart
        self._ax_pos.clear()
        theme.apply_mpl_style(self._fig_pos)
        self._ax_pos.bar([str(c) for c in range(COLS)], masked,
                         color=theme.MPL_POLICY, width=0.6)
        self._ax_pos.set_ylim(0, 1)
        self._ax_pos.set_title("> POLICY", color=theme.TEXT_SECONDARY, fontsize=8)
        self._canvas_pos.draw_idle()

    def _prev_pos(self) -> None:
        self._test_pos_idx = (self._test_pos_idx - 1) % len(TEST_POSITIONS)
        self._render_test_position()

    def _next_pos(self) -> None:
        self._test_pos_idx = (self._test_pos_idx + 1) % len(TEST_POSITIONS)
        self._render_test_position()

    def _update_stats(self, records: list[dict]) -> None:
        if not records:
            self._stats_label.configure(text="  No training records found.")
            return
        last = records[-1]
        itr  = last.get("iteration", "?")

        # Win-rate-vs-random only appears on checkpoint iterations — walk
        # backward to the most recent record that has it, instead of
        # blindly reading the tail and rendering NaN.
        vsr_str = "(no eval data)"
        for r in reversed(records):
            v = r.get("win_rate_vs_random")
            if v is not None:
                vsr_str = f"{v:.1%}"
                break

        # The current log schema has no total_games / games_this_iter field;
        # render a graceful placeholder rather than "0".
        total_games_text = "(no log data)"
        if any("games_this_iter" in r or "total_games" in r for r in records):
            tg = records[-1].get("total_games")
            if tg is None:
                tg = sum(r.get("games_this_iter", 0) for r in records)
            total_games_text = str(tg)

        self._stats_label.configure(
            text=(f"  Latest checkpoint: iter {itr}  |  "
                  f"Win vs random: {vsr_str}  |  "
                  f"Total self-play games: {total_games_text}"),
        )

    def refresh(self) -> None:
        """Called by MainWindow when switching to this tab."""
        self._load_metrics()
