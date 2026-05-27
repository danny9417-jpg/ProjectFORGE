"""
gui/main_window.py — Project FORGE main application window.

Layout
------
  [Left sidebar 240px] | [Main content area — tab-driven]

Sidebar tabs: TRAIN | PLAY | ANALYZE | ABOUT
Tab switching is handled by showing/hiding frames rather than a CTkTabview
widget so we can apply custom sidebar-button styling (rectangular, 1px border,
no rounded corners beyond 4px).

Threading rule: all ctk/tk calls on main thread.  The TRAIN tab launches
scripts/train.py as a subprocess; a reader thread pushes stdout lines into a
queue drained by an after() loop.
"""

from __future__ import annotations

import platform
import queue
import subprocess
import sys
import threading
from pathlib import Path

import customtkinter as ctk
import tkinter as tk

from gui import theme
from gui.visualizer import PlayPanel, AnalyzePanel

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_SCRIPT = _PROJECT_ROOT / "scripts" / "train.py"
_CKPT_DIR     = _PROJECT_ROOT / "checkpoints"

# Columns in Connect Four = 7 (used only for wall-clock heuristic display)
# Plain-language descriptions for every hyperparameter.  Rendered inline
# beneath each field so a viewer unfamiliar with AlphaZero can understand
# what they're configuring without leaving the GUI.
_TRAIN_DESCRIPTIONS: dict[str, str] = {
    "iterations":               "One full self-play + training cycle. More iterations = more learning rounds.",
    "games_per_iter":           "Self-play games generated each round. More = more diverse data per cycle.",
    "simulations":              "\"Imagined futures\" the AI explores per move. Higher = stronger but slower.",
    "training_epochs":          "How many times to revisit recent games during training.",
    "batch_size":               "Positions per gradient update. Bigger = more stable learning.",
    "lr":                       "How fast the network updates. Too high destabilizes; too low stalls.",
    "buffer_size":              "Maximum training examples kept in memory. Old games age out.",
    "checkpoint_every":         "How often to save a snapshot of the network.",
    "num_blocks":               "Network depth. More = more capacity but slower training.",
    "num_filters":              "Network width. Same tradeoff as depth.",
    "c_puct":                   "MCTS exploration constant. 1.5 is standard; don't change unless experimenting.",
    "eval_vs_random_games":     "Games per checkpoint to measure win rate vs. random play.",
    "eval_vs_heuristic_games":  "Games per checkpoint to measure win rate vs. a simple opponent.",
    "eval_vs_previous_games":   "Games per checkpoint to compare to the prior network.",
    "eval_simulations":         "MCTS simulations during evaluation games (smaller = faster eval).",
    "seed":                     "Same seed → reproducible training (mostly). Change for different runs.",
    "device":                   "`cuda` for GPU (recommended), `cpu` for CPU-only.",
}

_TRAIN_DEFAULTS: dict[str, object] = {
    "iterations":          20,
    "games_per_iter":      50,
    "simulations":         200,
    "batch_size":          256,
    "lr":                  1e-3,
    "buffer_size":         50_000,
    "checkpoint_every":    5,
    "training_epochs":     10,
    "c_puct":              1.5,
    "num_blocks":          4,
    "num_filters":         64,
    "eval_vs_random_games": 100,
    "eval_vs_heuristic_games": 50,
    "eval_vs_previous_games":  50,
    "eval_simulations":    50,
    "seed":                42,
    "device":              "cuda",
}


class MainWindow(ctk.CTk):
    """Project FORGE main application window — 1280×800."""

    def __init__(self) -> None:
        super().__init__()
        theme.apply_dark_theme(self)

        self.title("> PROJECT FORGE // ALPHAZERO CONNECT FOUR")
        self.geometry("1280x800")
        self.minsize(1024, 680)
        self.configure(fg_color=theme.BG_DEEP)

        self._active_tab: str = ""
        self._train_proc: subprocess.Popen | None = None
        self._stdout_q: queue.Queue[str] = queue.Queue()
        self._train_running: bool = False

        self._train_vars: dict[str, tk.Variable] = {}

        self._build_layout()
        self._switch_tab("TRAIN")

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=240)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._sidebar = self._make_sidebar()
        self._sidebar.grid(row=0, column=0, sticky="nsew")

        self._content = ctk.CTkFrame(self, fg_color=theme.BG_DEEP)
        self._content.grid(row=0, column=1, sticky="nsew")
        self._content.grid_rowconfigure(0, weight=1)
        self._content.grid_columnconfigure(0, weight=1)

        # Pre-build all tab frames; only one is visible at a time
        self._tabs: dict[str, ctk.CTkFrame] = {}
        self._tabs["TRAIN"]   = self._build_train_tab()
        self._tabs["PLAY"]    = PlayPanel(self._content)
        self._tabs["ANALYZE"] = AnalyzePanel(self._content)
        self._tabs["ABOUT"]   = self._build_about_tab()

        for frame in self._tabs.values():
            frame.grid(row=0, column=0, sticky="nsew")

    def _make_sidebar(self) -> ctk.CTkFrame:
        sb = ctk.CTkFrame(self, fg_color=theme.BG_PANEL,
                          border_color=theme.GRID_LINE, border_width=1,
                          corner_radius=0)

        # Header
        hdr = ctk.CTkLabel(sb, text="> PROJECT FORGE",
                           font=theme.FONT_HEADER(13),
                           text_color=theme.TEXT_PRIMARY,
                           fg_color="transparent")
        hdr.pack(pady=(18, 4), padx=12, anchor="w")
        ctk.CTkLabel(sb, text="  AlphaZero // Connect Four",
                     font=theme.FONT_BODY(10),
                     text_color=theme.TEXT_MUTED,
                     fg_color="transparent").pack(padx=12, anchor="w")

        # Separator
        sep = tk.Frame(sb, height=1, bg=theme.GRID_LINE)
        sep.pack(fill="x", padx=0, pady=12)

        # Tab buttons. Sidebar buttons need square corners (corner_radius=0)
        # which overrides the default in STYLES["button"], so we splat with
        # that key removed to avoid a kwarg collision.
        self._tab_buttons: dict[str, ctk.CTkButton] = {}
        sidebar_btn_style = {k: v for k, v in theme.STYLES["button"].items()
                             if k != "corner_radius"}
        for label in ("TRAIN", "PLAY", "ANALYZE", "ABOUT"):
            btn = ctk.CTkButton(
                sb,
                text=f"> {label}",
                font=theme.FONT_BODY(11),
                anchor="w",
                command=lambda t=label: self._switch_tab(t),
                **sidebar_btn_style,
                corner_radius=0,
                width=240,
                height=38,
            )
            btn.pack(fill="x", padx=0, pady=1)
            self._tab_buttons[label] = btn

        # Spacer
        spacer = ctk.CTkFrame(sb, fg_color="transparent")
        spacer.pack(fill="both", expand=True)

        # Status panel
        sep2 = tk.Frame(sb, height=1, bg=theme.GRID_LINE)
        sep2.pack(fill="x", padx=0, pady=(0, 8))
        self._status_panel = ctk.CTkFrame(sb, fg_color="transparent")
        self._status_panel.pack(fill="x", padx=12, pady=(0, 12))
        self._build_status_panel(self._status_panel)

        return sb

    def _build_status_panel(self, parent: ctk.CTkFrame) -> None:
        import torch

        # GPU status. Strip the verbose vendor/family prefix so the
        # interesting part of the model name (e.g. "RTX 5090 Laptop GPU")
        # fits the 240-px sidebar without being clipped mid-character.
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
                if gpu_name.startswith(prefix):
                    gpu_name = gpu_name[len(prefix):]
                    break
            gpu_text = f"GPU: {gpu_name}"
            gpu_color = theme.ACCENT_ACTIVE
        else:
            gpu_text = "GPU: NOT AVAILABLE"
            gpu_color = theme.ACCENT_WARN

        ctk.CTkLabel(parent, text=gpu_text, font=theme.FONT_BODY(9),
                     text_color=gpu_color, fg_color="transparent",
                     wraplength=210, justify="left").pack(anchor="w")

        # Python version
        pv = sys.version.split()[0]
        ctk.CTkLabel(parent, text=f"Python {pv}", font=theme.FONT_BODY(9),
                     text_color=theme.TEXT_MUTED, fg_color="transparent").pack(anchor="w")

        # Checkpoint count
        ckpt_count = len(list(_CKPT_DIR.glob("iter_*.pt"))) if _CKPT_DIR.exists() else 0
        self._ckpt_count_label = ctk.CTkLabel(
            parent, text=f"Checkpoints: {ckpt_count}",
            font=theme.FONT_BODY(9), text_color=theme.TEXT_MUTED, fg_color="transparent")
        self._ckpt_count_label.pack(anchor="w")

    # ------------------------------------------------------------------
    # Tab switching
    # ------------------------------------------------------------------

    def _switch_tab(self, name: str) -> None:
        if name == self._active_tab:
            return
        self._active_tab = name
        for tab_name, frame in self._tabs.items():
            if tab_name == name:
                frame.tkraise()
            # Update button highlight
            btn = self._tab_buttons.get(tab_name)
            if btn:
                if tab_name == name:
                    btn.configure(fg_color=theme.BG_ELEVATED, text_color=theme.TEXT_PRIMARY,
                                  border_color=theme.TEXT_MUTED)
                else:
                    btn.configure(**theme.STYLES["button"])

        # Side-effects
        if name == "ANALYZE":
            self._tabs["ANALYZE"].refresh()
        if name in ("PLAY", "ANALYZE"):
            self._refresh_ckpt_count()

    def _refresh_ckpt_count(self) -> None:
        count = len(list(_CKPT_DIR.glob("iter_*.pt"))) if _CKPT_DIR.exists() else 0
        if hasattr(self, "_ckpt_count_label"):
            self._ckpt_count_label.configure(text=f"Checkpoints: {count}")

    # ------------------------------------------------------------------
    # TRAIN tab
    # ------------------------------------------------------------------

    def _build_train_tab(self) -> ctk.CTkFrame:
        frame = ctk.CTkFrame(self._content, fg_color=theme.BG_DEEP)

        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(1, weight=1)

        # Header
        ctk.CTkLabel(frame, text="> TRAINING CONFIGURATION",
                     font=theme.FONT_HEADER(14),
                     text_color=theme.TEXT_PRIMARY,
                     fg_color="transparent").grid(
            row=0, column=0, padx=12, pady=(12, 0), sticky="w")

        # Help text — short orientation for viewers.
        ctk.CTkLabel(
            frame,
            text=("Configure hyperparameters and launch a self-play training run. The "
                  "agent plays against\nitself, learns from the games, and saves "
                  "checkpoints periodically. Live training output\nappears in the "
                  "panel on the right."),
            font=(theme._jetbrains_resolved, 9, "normal"),
            text_color=theme.TEXT_SECONDARY,
            fg_color="transparent",
            justify="left",
        ).grid(row=0, column=0, padx=12, pady=(40, 4), sticky="w")

        # CUDA-fallback warning banner (Phase B publication prep).
        # Reminds users that the GUI's training subprocess can lose CUDA
        # on some systems and that overnight / production runs should use
        # the CLI path which is unaffected.
        banner = ctk.CTkFrame(
            frame,
            fg_color=theme.BG_ELEVATED,
            border_color=theme.ACCENT_WARN,
            border_width=1,
            corner_radius=4,
        )
        banner.grid(row=0, column=0, padx=12, pady=(96, 4), sticky="ew")
        banner.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            banner,
            text="\u26a0 Quick experimental runs only.",
            font=theme.FONT_BODY(11),
            text_color=theme.TEXT_PRIMARY,
            fg_color="transparent",
            justify="left",
            anchor="w",
        ).grid(row=0, column=0, padx=12, pady=(12, 2), sticky="ew")

        ctk.CTkLabel(
            banner,
            text=("For overnight or production training, use the CLI:\n"
                  "    python3 scripts/train.py --help\n"
                  "The GUI's training subprocess can lose CUDA on some systems \u2014\n"
                  "if training fails, restart the GUI and use the CLI instead."),
            font=theme.FONT_BODY(10),
            text_color=theme.TEXT_SECONDARY,
            fg_color="transparent",
            justify="left",
            anchor="w",
        ).grid(row=1, column=0, padx=12, pady=(0, 12), sticky="ew")

        # Form + log split
        body = ctk.CTkFrame(frame, fg_color=theme.BG_DEEP)
        body.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)
        body.grid_columnconfigure(0, weight=0, minsize=420)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        form_frame = ctk.CTkScrollableFrame(body, **theme.STYLES["panel"])
        form_frame.grid(row=0, column=0, sticky="nsew", padx=(4, 4), pady=4)
        self._build_train_form(form_frame)

        right = ctk.CTkFrame(body, **theme.STYLES["panel"])
        right.grid(row=0, column=1, sticky="nsew", padx=(4, 4), pady=4)
        right.grid_rowconfigure(1, weight=1)
        right.grid_columnconfigure(0, weight=1)

        # ETA label
        self._eta_label = ctk.CTkLabel(right, text="",
                                       font=theme.FONT_BODY(10),
                                       text_color=theme.TEXT_SECONDARY,
                                       fg_color="transparent")
        self._eta_label.grid(row=0, column=0, padx=8, pady=(8, 2), sticky="w")

        # Log output
        self._log_box = ctk.CTkTextbox(right, **theme.STYLES["scrolled_text"],
                                       font=theme.FONT_BODY(10), wrap="word")
        self._log_box.grid(row=1, column=0, padx=8, pady=4, sticky="nsew")

        # Control buttons row
        ctrl = ctk.CTkFrame(right, fg_color="transparent")
        ctrl.grid(row=2, column=0, padx=8, pady=(0, 8), sticky="ew")
        self._start_btn = ctk.CTkButton(ctrl, text="Begin Training",
                                        command=self._start_training,
                                        **theme.STYLES["button_active"],
                                        font=theme.FONT_BODY())
        self._start_btn.pack(side="left", padx=(0, 8))
        self._stop_btn = ctk.CTkButton(ctrl, text="Stop",
                                       command=self._stop_training,
                                       **theme.STYLES["button_warn"],
                                       font=theme.FONT_BODY(), state="disabled")
        self._stop_btn.pack(side="left")
        ctk.CTkButton(ctrl, text="Clear Log",
                      command=lambda: self._log_box.delete("1.0", "end"),
                      **theme.STYLES["button"], font=theme.FONT_BODY()).pack(side="left", padx=8)

        return frame

    def _build_train_form(self, parent: ctk.CTkScrollableFrame) -> None:
        """Render hyperparameter form fields."""
        fields = [
            ("CORE", [
                ("iterations",       "Iterations",           "int"),
                ("games_per_iter",   "Games per iteration",  "int"),
                ("simulations",      "MCTS simulations",     "int"),
                ("training_epochs",  "Training epochs",      "int"),
                ("batch_size",       "Batch size",           "int"),
                ("lr",               "Learning rate",        "float"),
            ]),
            ("REPLAY BUFFER", [
                ("buffer_size",      "Buffer size",          "int"),
            ]),
            ("CHECKPOINTING", [
                ("checkpoint_every", "Checkpoint every N iters", "int"),
            ]),
            ("NETWORK", [
                ("num_blocks",       "Residual blocks",      "int"),
                ("num_filters",      "Filters per block",    "int"),
                ("c_puct",           "c_puct (exploration)", "float"),
            ]),
            ("EVALUATION", [
                ("eval_vs_random_games",    "Eval games vs random",    "int"),
                ("eval_vs_heuristic_games", "Eval games vs heuristic", "int"),
                ("eval_vs_previous_games",  "Eval games vs previous",  "int"),
                ("eval_simulations",        "Eval MCTS simulations",   "int"),
            ]),
            ("MISC", [
                ("seed",   "Random seed", "int"),
                ("device", "Device",      "str"),
            ]),
        ]

        for section, items in fields:
            # Section header
            tk.Frame(parent, height=1, bg=theme.GRID_LINE).pack(fill="x", pady=(10, 4))
            ctk.CTkLabel(parent, text=section, font=theme.FONT_BODY(9),
                         text_color=theme.TEXT_MUTED, fg_color="transparent").pack(
                anchor="w", padx=4)

            for key, label, ftype in items:
                row = ctk.CTkFrame(parent, fg_color="transparent")
                row.pack(fill="x", pady=(4, 0), padx=4)

                ctk.CTkLabel(row, text=label, font=theme.FONT_BODY(10),
                             text_color=theme.TEXT_SECONDARY,
                             fg_color="transparent", width=180, anchor="w").pack(side="left")

                default = _TRAIN_DEFAULTS.get(key, "")
                var = tk.StringVar(value=str(default))
                self._train_vars[key] = var
                entry = ctk.CTkEntry(row, textvariable=var, **theme.STYLES["entry"],
                                     font=theme.FONT_BODY(10), width=120)
                entry.pack(side="left")

                # Inline description below the field. Indented under the
                # label column so it visually associates with the input.
                desc = _TRAIN_DESCRIPTIONS.get(key)
                if desc:
                    ctk.CTkLabel(parent, text=desc,
                                 font=theme.FONT_BODY(9),
                                 text_color=theme.TEXT_MUTED,
                                 fg_color="transparent",
                                 justify="left",
                                 wraplength=380,
                                 anchor="w").pack(
                        anchor="w", padx=(20, 4), pady=(0, 6), fill="x")

        # ETA note (updates dynamically in _update_eta_label)
        tk.Frame(parent, height=1, bg=theme.GRID_LINE).pack(fill="x", pady=(10, 4))
        ctk.CTkLabel(parent,
                     text="Estimated wall-clock time shown above the log.\n"
                          "(heuristic: iters x games x sims / 1000 min — approximate)",
                     font=theme.FONT_BODY(9), text_color=theme.TEXT_MUTED,
                     fg_color="transparent", justify="left", wraplength=360).pack(
            anchor="w", padx=4, pady=(0, 8))

        # Bind changes to ETA updater
        for key in ("iterations", "games_per_iter", "simulations"):
            if key in self._train_vars:
                self._train_vars[key].trace_add("write", lambda *_: self._update_eta_label())
        self._update_eta_label()

    def _update_eta_label(self) -> None:
        try:
            iters = int(self._train_vars["iterations"].get())
            games = int(self._train_vars["games_per_iter"].get())
            sims  = int(self._train_vars["simulations"].get())
            est_min = iters * games * sims / 1000
            if est_min < 60:
                eta_str = f"~{est_min:.0f} min"
            else:
                eta_str = f"~{est_min/60:.1f} h"
            if hasattr(self, "_eta_label"):
                self._eta_label.configure(
                    text=f"Estimated training time: {eta_str}  [approximate]")
        except (ValueError, KeyError):
            pass

    # ------------------------------------------------------------------
    # Training subprocess
    # ------------------------------------------------------------------

    def _collect_train_args(self) -> list[str]:
        args = ["python3", str(_TRAIN_SCRIPT)]
        arg_map = {
            "iterations":               "--iterations",
            "games_per_iter":           "--games-per-iter",
            "simulations":              "--simulations",
            "batch_size":               "--batch-size",
            "lr":                       "--lr",
            "buffer_size":              "--buffer-size",
            "checkpoint_every":         "--checkpoint-every",
            "training_epochs":          "--training-epochs",
            "c_puct":                   "--c-puct",
            "num_blocks":               "--num-blocks",
            "num_filters":              "--num-filters",
            "eval_vs_random_games":     "--eval-vs-random-games",
            "eval_vs_heuristic_games":  "--eval-vs-heuristic-games",
            "eval_vs_previous_games":   "--eval-vs-previous-games",
            "eval_simulations":         "--eval-simulations",
            "seed":                     "--seed",
            "device":                   "--device",
        }
        for key, flag in arg_map.items():
            val = self._train_vars.get(key)
            if val:
                args += [flag, val.get()]
        return args

    def _start_training(self) -> None:
        if self._train_running:
            return
        self._log_box.delete("1.0", "end")
        self._log_append("> Starting training subprocess...\n")
        self._update_eta_label()

        cmd = self._collect_train_args()
        self._log_append(f"> CMD: {' '.join(cmd)}\n\n")

        try:
            self._train_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=str(_PROJECT_ROOT),
            )
        except Exception as e:
            self._log_append(f"[ERROR] Failed to launch: {e}\n")
            return

        self._train_running = True
        self._start_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal")

        # Reader thread
        def reader():
            assert self._train_proc is not None
            for line in self._train_proc.stdout:  # type: ignore[union-attr]
                self._stdout_q.put(line)
            self._stdout_q.put(None)  # sentinel

        threading.Thread(target=reader, daemon=True).start()
        self._drain_stdout()

    def _drain_stdout(self) -> None:
        while True:
            try:
                line = self._stdout_q.get_nowait()
            except queue.Empty:
                break
            if line is None:
                self._train_finished()
                return
            self._log_append(line)

        self.after(100, self._drain_stdout)

    def _train_finished(self) -> None:
        self._train_running = False
        self._train_proc = None
        self._start_btn.configure(state="normal")
        self._stop_btn.configure(state="disabled")
        self._log_append("\n> Training complete.\n")
        self._refresh_ckpt_count()

    def _stop_training(self) -> None:
        if self._train_proc:
            self._train_proc.terminate()
            self._log_append("\n> Training stopped by user.\n")
        self._train_finished()

    def _log_append(self, text: str) -> None:
        self._log_box.insert("end", text)
        self._log_box.see("end")

    # ------------------------------------------------------------------
    # ABOUT tab
    # ------------------------------------------------------------------

    def _build_about_tab(self) -> ctk.CTkFrame:
        frame = ctk.CTkFrame(self._content, fg_color=theme.BG_DEEP)
        # CTkFrame requires width/height to be set on the constructor, not
        # passed to .place(); using place() with width/height is rejected.
        inner = ctk.CTkFrame(frame, width=720, height=520, **theme.STYLES["panel"])
        inner.place(relx=0.5, rely=0.5, anchor="center")

        # Disclaimer paragraph rendered as a single wrapping CTkLabel so the
        # text wraps gracefully and stays readable at any window size.
        disclaimer = (
            "This project is an educational reimplementation of the AlphaZero\n"
            "algorithm (Silver et al., DeepMind, 2017) applied to Connect Four.\n"
            "It is not affiliated with or endorsed by DeepMind; this is a\n"
            "personal portfolio project built to understand and demonstrate\n"
            "the underlying techniques."
        )

        lines = [
            ("> PROJECT FORGE",                       theme.FONT_HEADER(16), theme.TEXT_PRIMARY),
            ("AlphaZero-style Connect Four agent",    theme.FONT_BODY(12),   theme.TEXT_SECONDARY),
            ("",                                      theme.FONT_BODY(10),   theme.TEXT_MUTED),
            ("Trained via self-play with MCTS and",   theme.FONT_BODY(11),   theme.TEXT_SECONDARY),
            ("a residual policy-value network.",      theme.FONT_BODY(11),   theme.TEXT_SECONDARY),
            ("",                                      theme.FONT_BODY(10),   theme.TEXT_MUTED),
            (disclaimer,                              theme.FONT_BODY(10),   theme.TEXT_MUTED),
            ("",                                      theme.FONT_BODY(10),   theme.TEXT_MUTED),
            ("Phase 1: Core (game, network, MCTS, trainer)",
                                                      theme.FONT_BODY(10),   theme.TEXT_MUTED),
            ("Phase 2: Smoke tests + load test",      theme.FONT_BODY(10),   theme.TEXT_MUTED),
            ("Phase 3: GUI (this window)",            theme.FONT_BODY(10),   theme.TEXT_MUTED),
            ("",                                      theme.FONT_BODY(10),   theme.TEXT_MUTED),
            ("Source: https://github.com/danny9417-jpg/ProjectFORGE",
                                                      theme.FONT_BODY(10),   theme.ACCENT_INFO),
            ("",                                      theme.FONT_BODY(10),   theme.TEXT_MUTED),
            ("100 iterations // 7,500 self-play games // 98% vs random",
                                                      theme.FONT_BODY(10),   theme.TEXT_SECONDARY),
            ("v1.0 // Daniel Cruz Romero // 2026",    theme.FONT_BODY(10),   theme.TEXT_MUTED),
        ]

        for text, font, color in lines:
            ctk.CTkLabel(inner, text=text, font=font, text_color=color,
                         fg_color="transparent", justify="center").pack(pady=2)

        return frame
