"""
Score Dialog Module
What the windows that correct a finished score share (tempo_gui.py, drum_gui.py): changes
gather in the window and reach the score only with "악보 다시 만들기", which engraves it again
without transcribing the song (src/retime.py). Slow work runs in a thread: the window stays alive.
"""

import os
import queue
import threading
from tkinter import messagebox

import customtkinter as ctk

from src import retime
from src import ui_theme as theme


class ScoreDialog(ctk.CTkToplevel):
    """Subclasses name what they change in the score's state (KEYS), and fill _build_ui and _loaded."""

    KEYS = ()

    def __init__(self, parent, score_path: str, title: str, size: tuple, done_callback=None, style: str = "tab"):
        super().__init__(parent, fg_color=theme.BG)
        self.score_path = os.path.abspath(score_path)
        self.done_callback = done_callback
        self.style = style
        self.state_data = None
        self.busy = False
        self.controls = []
        self._results = queue.Queue()

        self.title(f"{title} - [{os.path.basename(self.score_path)}]")
        self.geometry(f"{size[0]}x{size[1]}")
        self.minsize(size[0] - 60, size[1] - 40)
        self.attributes("-topmost", True)
        self.after(200, lambda: self.attributes("-topmost", False))

        self._build_ui()
        self._run("곡 정보를 읽는 중...", self._load, self._loaded)

    def _build_ui(self):
        raise NotImplementedError

    def _load(self):
        """Runs in a thread; its result goes to _loaded."""
        return retime.load_state(self.score_path)

    def _loaded(self, result):
        raise NotImplementedError

    # ---------- widgets ----------

    @staticmethod
    def _label(parent, text, size=12, weight="normal", color=theme.MUTED, **kw):
        return ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(size=size, weight=weight), text_color=color, **kw)

    def _button(self, parent, text, command, **kw):
        made = ctk.CTkButton(parent, text=text, height=36, corner_radius=8, fg_color=theme.SECONDARY,
                             hover_color=theme.SECONDARY_HOVER, text_color=theme.TEXT,
                             text_color_disabled=theme.MUTED, command=command, **kw)
        self.controls.append(made)
        return made

    def _segments(self, parent, values, command):
        made = ctk.CTkSegmentedButton(
            parent, values=values, height=36, corner_radius=8, fg_color=theme.SECONDARY,
            unselected_color=theme.SECONDARY, unselected_hover_color=theme.SECONDARY_HOVER,
            selected_color=theme.SELECTED, selected_hover_color=theme.SELECTED_HOVER, text_color=theme.TEXT,
            text_color_disabled=theme.MUTED, command=command)
        self.controls.append(made)
        return made

    def _card(self):
        card = ctk.CTkFrame(self, corner_radius=12, fg_color=theme.CARD, border_width=1, border_color=theme.BORDER)
        card.pack(fill="both", expand=True, padx=16, pady=(16, 8))
        return card

    def _bottom(self):
        """The status line and the button that builds the score again."""
        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.pack(fill="x", padx=16, pady=(0, 14))
        self.lbl_status = self._label(bottom, "", 12, anchor="w", justify="left", wraplength=360)
        self.lbl_status.pack(side="left", fill="x", expand=True, padx=(4, 8))
        self.btn_build = ctk.CTkButton(bottom, text="악보 다시 만들기", width=170, height=42, corner_radius=8,
                                       font=ctk.CTkFont(size=14, weight="bold"), fg_color=theme.ACCENT,
                                       hover_color=theme.ACCENT_HOVER, text_color="white", command=self._rebuild)
        self.btn_build.pack(side="right")
        self.controls.append(self.btn_build)

    def _status(self, text: str, color=theme.MUTED):
        self.lbl_status.configure(text=text, text_color=color)

    def _enable(self):
        for control in self.controls:
            control.configure(state="normal")

    # ---------- slow work ----------

    def _run(self, message: str, work, then):
        """Runs `work` in a thread and hands its result to `then` on the UI thread."""
        if self.busy:
            return
        self.busy = True
        for control in self.controls:
            control.configure(state="disabled")
        self._status(message)

        def target():
            try:
                self._results.put((then, work(), None))
            except Exception as e:
                self._results.put((then, None, e))
        threading.Thread(target=target, daemon=True).start()
        self.after(50, self._poll)

    def _poll(self):
        try:
            then, result, error = self._results.get_nowait()
        except queue.Empty:
            self.after(50, self._poll)
            return
        self.busy = False
        if self.state_data is not None or error is None:
            self._enable()
        if error is not None:
            self._status(str(error) if isinstance(error, retime.RetimeError) else f"문제가 생겼습니다: {error}",
                         theme.DANGER)
            return
        then(result)

    def _play(self, message: str, make_wav, heard: str):
        """Makes a WAV in the thread, opens it in the system's player and says what it holds."""
        def play(path):
            self._status(heard)
            if hasattr(os, "startfile"):
                os.startfile(path)
        self._run(message, make_wav, play)

    # ---------- the score ----------

    def _rebuild(self):
        # Another window may have corrected the same score since this one opened
        self.state_data = retime.with_latest(self.score_path, self.state_data, self.KEYS)
        if retime.was_edited(self.score_path, self.state_data) and not messagebox.askyesno(
                "직접 고친 악보", "이 악보에는 운지나 가사를 직접 고친 내용이 있습니다.\n다시 만들면 새 악보에는 "
                "반영되지 않습니다. 지금 악보는 scores/backup 폴더에 보관됩니다.\n\n계속할까요?", parent=self):
            return
        self._run("악보를 다시 만드는 중...",
                  lambda: retime.rebuild(self.score_path, self.state_data, self.style), self._rebuilt)

    def _rebuilt(self, result: dict):
        if result["pdf_path"]:
            self._status("악보를 다시 만들었습니다.", theme.SUCCESS)
        else:
            self._status("악보는 다시 만들었지만 PDF를 만들지 못했습니다. LilyPond 설치를 확인해 주세요.", theme.WARNING)
        if self.done_callback:
            self.done_callback(result)
