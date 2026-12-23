"""
Tempo Editor Dialog
CustomTkinter window for correcting a finished score's tempo, first beat and meter, then
engraving it again without transcribing the song a second time (src/retime.py).
"""

import customtkinter as ctk

from src import retime
from src import ui_theme as theme
from src.score_dialog import ScoreDialog


class TempoEditorDialog(ScoreDialog):
    """Each button shows its result at once; the score follows with "악보 다시 만들기"."""

    KEYS = ("timing",)

    def __init__(self, parent, score_path: str, done_callback=None, style: str = "tab"):
        super().__init__(parent, score_path, "템포·박자 수정", (620, 560), done_callback, style)

    # ---------- layout ----------

    def _build_ui(self):
        label, button = self._label, self._button
        card = self._card()
        self.lbl_now = label(card, "", 22, "bold", theme.TEXT)
        self.lbl_now.pack(anchor="w", padx=20, pady=(16, 0))
        self.lbl_first = label(card, "", 12)
        self.lbl_first.pack(anchor="w", padx=20, pady=(0, 8))

        grid = ctk.CTkFrame(card, fg_color="transparent")
        grid.pack(fill="x", padx=20)
        grid.grid_columnconfigure((1, 2), weight=1, uniform="pair")

        def row(index, name, hint):
            label(grid, name, 13, "bold", theme.TEXT).grid(row=2 * index, column=0, sticky="w", padx=(0, 16), pady=(10, 0))
            label(grid, hint, 11, justify="left", wraplength=430).grid(row=2 * index + 1, column=1, columnspan=2,
                                                                       sticky="w", pady=(2, 0))

        row(0, "템포", "음표가 너무 촘촘하면 ×2, 너무 느슨하면 ÷2를 누르세요.")
        self.btn_half = button(grid, "÷2  절반 빠르기", lambda: self._change(retime.halve_tempo))
        self.btn_double = button(grid, "×2  두 배 빠르기", lambda: self._change(retime.double_tempo))
        row(1, "마디 시작", "마디선이 한 박씩 어긋나 있으면 맞을 때까지 옮기세요.")
        self.btn_earlier = button(grid, "◀  한 박 앞으로", lambda: self._change(lambda t: retime.shift_downbeat(t, -1)))
        self.btn_later = button(grid, "한 박 뒤로  ▶", lambda: self._change(lambda t: retime.shift_downbeat(t, 1)))
        for index, pair in enumerate(((self.btn_half, self.btn_double), (self.btn_earlier, self.btn_later))):
            for column, made in enumerate(pair, 1):
                made.grid(row=2 * index, column=column, sticky="ew", padx=(0, 6) if column == 1 else 0, pady=(10, 0))

        row(2, "박자", "한 마디에 들어가는 박의 수입니다. 왈츠는 3박입니다.")
        self.seg_meter = self._segments(grid, ["3박", "4박"],
                                        lambda v: self._change(lambda t: retime.set_meter(t, int(v[0]))))
        self.seg_meter.grid(row=4, column=1, columnspan=2, sticky="ew", pady=(10, 0))

        row(3, "BPM 입력", "곡의 템포를 알고 있으면 적어 주세요. 그 빠르기로 박을 다시 찾습니다.")
        self.entry_bpm = ctk.CTkEntry(grid, height=36, corner_radius=8, fg_color=theme.INPUT, text_color=theme.TEXT,
                                      border_color=theme.BORDER, border_width=1, placeholder_text="예: 128")
        self.entry_bpm.grid(row=6, column=1, sticky="ew", padx=(0, 6), pady=(10, 0))
        self.entry_bpm.bind("<Return>", lambda event: self._track())
        self.controls.append(self.entry_bpm)
        button(grid, "이 템포로 다시 찾기", self._track).grid(row=6, column=2, sticky="ew", pady=(10, 0))

        listen = ctk.CTkFrame(card, fg_color="transparent")
        listen.pack(fill="x", padx=20, pady=(18, 14))
        button(listen, "박 들어보기 (25초)", self._preview).pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.btn_reset = button(listen, "처음 분석으로 되돌리기", self._reset)
        self.btn_reset.pack(side="left", fill="x", expand=True)

        self._bottom()

    def _show(self):
        timing, first = self.state_data["timing"], self.state_data["first"]
        self.lbl_now.configure(text=f"{timing['bpm']:.0f} BPM  ·  한 마디 {timing['beats_per_bar']}박")
        self.lbl_first.configure(text=f"처음 분석: {first['bpm']:.0f} BPM, {first['beats_per_bar']}박"
                                      + ("" if timing != first else "  (그대로)"))
        self.seg_meter.set(f"{timing['beats_per_bar']}박")

    # ---------- actions ----------

    def _loaded(self, state: dict):
        self.state_data = state
        self._show()
        self._status("'박 들어보기'로 확인하고, 다르면 고친 뒤 악보를 다시 만드세요.")

    def _change(self, correction):
        try:
            self.state_data["timing"] = correction(self.state_data["timing"])
        except retime.RetimeError as e:
            self._status(str(e), theme.DANGER)
            return
        self._show()
        self._status("바뀐 박으로 악보를 다시 만들 준비가 됐습니다.")

    def _track(self):
        try:
            bpm = float(self.entry_bpm.get().strip().replace(",", "."))
        except ValueError:
            self._status("템포를 숫자로 입력해 주세요. 예: 128", theme.DANGER)
            return
        self._run(f"{bpm:.0f} BPM 근처에서 박을 다시 찾는 중...",
                  lambda: retime.track_at(self.score_path, self.state_data, bpm),
                  lambda timing: self._change(lambda _: timing))

    def _reset(self):
        self._change(lambda _: dict(self.state_data["first"]))

    def _preview(self):
        self._play("박 소리를 넣는 중...", lambda: retime.click_preview(self.score_path, self.state_data),
                   "딸깍 소리가 박입니다. 높은 소리가 마디의 첫 박입니다.")
