"""
Drum Correction Dialog
CustomTkinter window for telling the score what a drum in this song really is ("every crash
is a ride"), then engraving it again without transcribing the song (src/drum_fix.py).
"""

import customtkinter as ctk

from src import drum_fix, retime
from src import ui_theme as theme
from src.score_dialog import ScoreDialog

NAMES = {"crash": "크래시", "ride": "라이드", "hat": "하이햇", "tom": "탐"}
AS_IT_IS = "그대로"
TARGETS = {"crash": "크래시로", "ride": "라이드로", "hat": "하이햇으로", "snare": "스네어로", "kick": "킥으로",
           drum_fix.DROP: "지우기"}


class DrumFixDialog(ScoreDialog):
    """A row for each drum the transcriber mixes up; the choice holds for the whole song."""

    KEYS = ("drum_fixes",)

    def __init__(self, parent, score_path: str, done_callback=None, style: str = "tab"):
        self.counts = {}
        self.choices, self.count_labels, self.listen_buttons = {}, {}, {}
        super().__init__(parent, score_path, "드럼 보정", (700, 480), done_callback, style)

    # ---------- layout ----------

    def _build_ui(self):
        card = self._card()
        self._label(card, "이 곡에서 잘못 적힌 드럼 고치기", 18, "bold", theme.TEXT).pack(anchor="w", padx=20, pady=(16, 0))
        self._label(card, "드럼 세트에 따라 라이드가 크래시로, 스네어가 탐으로 적히기도 합니다. '듣기'로 확인하고 "
                          "무엇으로 바꿀지 고르세요. 고른 대로 곡 전체가 바뀝니다.",
                    12, justify="left", wraplength=620).pack(anchor="w", padx=20, pady=(2, 6))

        grid = ctk.CTkFrame(card, fg_color="transparent")
        grid.pack(fill="x", padx=20)
        grid.grid_columnconfigure(1, weight=1)
        for row, (group, name) in enumerate(NAMES.items()):
            head = ctk.CTkFrame(grid, fg_color="transparent")
            head.grid(row=row, column=0, sticky="w", padx=(0, 14), pady=6)
            self._label(head, name, 13, "bold", theme.TEXT, width=62, anchor="w").pack(side="left")
            self.count_labels[group] = self._label(head, "", 12, width=48, anchor="e")
            self.count_labels[group].pack(side="left")
            self.choices[group] = self._segments(
                grid, [AS_IT_IS] + [TARGETS[t] for t in drum_fix.CHOICES[group]], lambda _: self._chosen())
            self.choices[group].grid(row=row, column=1, sticky="ew", pady=6)
            self.listen_buttons[group] = self._button(grid, "듣기", lambda g=group: self._listen(g), width=64)
            self.listen_buttons[group].grid(row=row, column=2, padx=(10, 0), pady=6)

        self.switch_none = ctk.CTkSwitch(card, text="이 곡에는 드럼이 없음 (악보에서 드럼 파트 빼기)", text_color=theme.TEXT,
                                         font=ctk.CTkFont(size=13), progress_color=theme.ACCENT, command=self._chosen)
        self.switch_none.pack(anchor="w", padx=20, pady=(14, 0))
        self.controls.append(self.switch_none)
        self.btn_reset = self._button(card, "모두 그대로 두기", self._reset)
        self.btn_reset.pack(anchor="w", padx=20, pady=(14, 14))
        self._bottom()

    def _enable(self):
        """Only what applies to this song: no choice for a drum it has none of."""
        super()._enable()
        off = bool(self.switch_none.get())
        for group in NAMES:
            state = "normal" if self.counts.get(group) and not off else "disabled"
            self.choices[group].configure(state=state)
            self.listen_buttons[group].configure(state=state)
        if self.state_data is not None and self.state_data["parts"] == ["drums"]:
            self.switch_none.configure(state="disabled")

    # ---------- actions ----------

    def _load(self):
        state = retime.load_state(self.score_path)
        return state, drum_fix.count_strokes(drum_fix.drum_midi(self.score_path, state))

    def _loaded(self, result: tuple):
        self.state_data, self.counts = result
        self._show(self.state_data.get("drum_fixes") or {})
        self._status("바꿀 것을 고른 뒤 악보를 다시 만드세요. 언제든 되돌릴 수 있습니다.")

    def _show(self, fixes: dict):
        for group in NAMES:
            count = self.counts[group]
            self.count_labels[group].configure(text=f"{count}개" if count else "없음")
            self.choices[group].set(TARGETS[fixes[group]] if group in fixes else AS_IT_IS)
        (self.switch_none.select if fixes.get("all") == drum_fix.DROP else self.switch_none.deselect)()
        self._enable()

    def _fixes(self) -> dict:
        fixes = {group: target for group in NAMES for target in drum_fix.CHOICES[group]
                 if self.choices[group].get() == TARGETS[target]}
        if self.switch_none.get():
            fixes["all"] = drum_fix.DROP
        return fixes

    def _chosen(self):
        self.state_data["drum_fixes"] = self._fixes()
        self._enable()
        self._status("고른 대로 악보를 다시 만들 준비가 됐습니다.")

    def _reset(self):
        self._show({})
        self._chosen()

    def _listen(self, group: str):
        self._play("들어볼 부분을 찾는 중...", lambda: drum_fix.stroke_preview(self.score_path, self.state_data, group),
                   f"'삑' 소리가 나는 곳이 {TARGETS.get(group, '탐으로')} 적힌 소리입니다.")
