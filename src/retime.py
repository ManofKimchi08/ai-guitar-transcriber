"""
Retiming Module
Corrects a finished score's tempo, bar lines or meter (and, with src/drum_fix.py, its drums)
without transcribing the song again.
Whether a song goes at 64 or 128 BPM is often a matter of taste, and where bar 1 starts is
the tracker's least certain guess, so the user has the last word.

Beside every score the pipeline leaves <score>.beats.json with what the score was made from
(beats, parts, MIDI files, lyrics). The functions here change that beat map, and rebuild()
engraves the same notes again on the new one, in seconds.
"""

import copy
import hashlib
import json
import os
import shutil
import time
import xml.etree.ElementTree as ET

import numpy as np

from src.beat_map import SLOWEST_BPM, FASTEST_BPM, beat_map_at

PART_IDS = {"P5": "vocals", "P1": "drums", "P2": "bass", "P3": "rhythm", "P4": "lead"}
MIDI_NAMES = {"drums": "drums.mid", "bass": "bass.mid", "lead": "lead_guitar.mid",
              "rhythm": "rhythm_guitar.mid", "vocals": "vocals.mid"}
STEMS = ("drums", "bass", "guitar", "vocals", "other", "piano")


class RetimeError(Exception):
    """Something the user can act on; the message is shown as it is."""


def state_path(score_xml: str) -> str:
    return os.path.splitext(score_xml)[0] + ".beats.json"


def _digest(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def _timing(beat_map: dict) -> dict:
    return {"bpm": round(float(beat_map["bpm"]), 3), "downbeat": round(float(beat_map["downbeat"]), 4),
            "beats": [round(float(b), 4) for b in beat_map["beats"]], "beats_per_bar": int(beat_map["beats_per_bar"])}


def new_state(score_xml: str, title: str, parts: list, midi_paths: dict, beat_map: dict,
              audio: str = "", lyrics: list = None) -> dict:
    folder = os.path.dirname(os.path.abspath(score_xml))
    timing = _timing(beat_map)
    return {"title": title, "parts": list(parts), "audio": audio, "lyrics": lyrics,
            # relative: the song's folder may be moved
            "midi": {part: os.path.relpath(path, folder).replace(os.sep, "/") for part, path in midi_paths.items()},
            "timing": timing, "first": copy.deepcopy(timing), "score_sha1": _digest(score_xml)}


def save_state(score_xml: str, state: dict) -> None:
    path = state_path(score_xml)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def load_state(score_xml: str) -> dict:
    """The state saved with a score; for a score made before there was one, what its folder tells."""
    try:
        with open(state_path(score_xml), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return _recover_state(score_xml)


def with_latest(score_xml: str, state: dict, keys: tuple) -> dict:
    """The state saved with the score now, with `keys` as they are in `state`."""
    if not os.path.exists(state_path(score_xml)):
        return state
    return {**load_state(score_xml), **{key: state[key] for key in keys if key in state}}


def _recover_state(score_xml: str) -> dict:
    folder = os.path.dirname(os.path.abspath(score_xml))
    song_dir = os.path.dirname(folder)
    again = "이 곡은 템포 정보를 저장하기 전 버전에서 만든 악보입니다."
    parts = [PART_IDS[p.get("id")] for p in ET.parse(score_xml).getroot().findall("part") if p.get("id") in PART_IDS]
    midi = {part: os.path.join(song_dir, "midi", MIDI_NAMES[part]) for part in parts}
    midi = {part: path for part, path in midi.items() if os.path.exists(path)}
    if "vocals" in parts:
        raise RetimeError(f"{again} 가사 위치를 되살릴 수 없어, '악보 만들기'로 한 번 다시 변환해야 합니다.")
    if not midi or not _stems(song_dir):
        raise RetimeError(f"{again} 필요한 MIDI나 분리 음원이 폴더에 없어, '악보 만들기'로 한 번 다시 변환해야 합니다.")
    state = new_state(score_xml, os.path.basename(song_dir), parts, midi,
                      {"bpm": 120.0, "downbeat": 0.0, "beats": [], "beats_per_bar": 4})
    y = song_audio(score_xml, state)
    state["timing"] = _timing(beat_map_at(y))
    state["first"] = copy.deepcopy(state["timing"])
    return state


def _stems(song_dir: str) -> list:
    paths = [os.path.join(song_dir, "stems", f"{name}.wav") for name in STEMS]
    return [p for p in paths if os.path.exists(p)]


def song_audio(score_xml: str, state: dict, sr: int = 22050) -> np.ndarray:
    """The song in mono at `sr`: the converted file, or its separated stems added up when that is gone."""
    import librosa
    if state.get("audio") and os.path.exists(state["audio"]):
        return librosa.load(state["audio"], sr=sr, mono=True, duration=600.0)[0]
    stems = _stems(os.path.dirname(os.path.dirname(os.path.abspath(score_xml))))
    if not stems:
        raise RetimeError("원본 음원을 찾을 수 없습니다. 파일을 옮겼다면 원래 자리로 되돌려 주세요.")
    parts = [librosa.load(p, sr=sr, mono=True, duration=600.0)[0] for p in stems]
    y = np.zeros(max(len(p) for p in parts), np.float32)
    for p in parts:
        y[:len(p)] += p
    return y


# ---------- corrections: each takes a timing and returns the corrected one ----------

def _downbeat_index(timing: dict) -> int:
    return int(np.argmin(np.abs(np.asarray(timing["beats"]) - timing["downbeat"])))


def double_tempo(timing: dict) -> dict:
    """Every beat becomes two."""
    if timing["bpm"] * 2 > FASTEST_BPM:
        raise RetimeError(f"{FASTEST_BPM:.0f} BPM보다 빠르게는 적을 수 없습니다.")
    beats = np.asarray(timing["beats"])
    return _timing({**timing, "bpm": timing["bpm"] * 2,
                    "beats": np.sort(np.concatenate([beats, (beats[:-1] + beats[1:]) / 2]))})


def halve_tempo(timing: dict) -> dict:
    """Every two beats become one, the first beat of the bar staying one."""
    if timing["bpm"] / 2 < SLOWEST_BPM:
        raise RetimeError(f"{SLOWEST_BPM:.0f} BPM보다 느리게는 적을 수 없습니다.")
    return _timing({**timing, "bpm": timing["bpm"] / 2, "beats": timing["beats"][_downbeat_index(timing) % 2::2]})


def shift_downbeat(timing: dict, beats: int) -> dict:
    """The bars start `beats` beats later (earlier when negative)."""
    # Any bar's first beat marks the bars, so past either end of the song take the next bar's
    index = _downbeat_index(timing) + beats
    bar, count = timing["beats_per_bar"], len(timing["beats"])
    while index < 0:
        index += bar
    while index >= count:
        index -= bar
    return _timing({**timing, "downbeat": timing["beats"][index]})


def set_meter(timing: dict, beats_per_bar: int) -> dict:
    return _timing({**timing, "beats_per_bar": beats_per_bar})


def track_at(score_xml: str, state: dict, bpm: float) -> dict:
    """The beats found again in the song, near the tempo the user gives, in the current meter."""
    if not SLOWEST_BPM <= bpm <= FASTEST_BPM:
        raise RetimeError(f"템포는 {SLOWEST_BPM:.0f}에서 {FASTEST_BPM:.0f} BPM 사이로 입력해 주세요.")
    timing = state["timing"]
    return _timing(beat_map_at(song_audio(score_xml, state), bpm, timing["beats_per_bar"], timing["downbeat"]))


# ---------- results ----------

def was_edited(score_xml: str, state: dict) -> bool:
    """Whether the score was changed by hand (frets, lyrics) after it was built."""
    return os.path.exists(score_xml) and _digest(score_xml) != state["score_sha1"]


def rebuild(score_xml: str, state: dict, style: str = "tab") -> dict:
    """
    Engraves the song's notes again on state["timing"], with the corrections in
    state["drum_fixes"], and saves the state.
    A score changed by hand is kept in scores/backup/ first.
    Returns {"score_xml", "pdf_path" (None when LilyPond is missing), "backup" (or None)}.
    """
    from src import drum_fix
    from src.pdf_exporter import export_score_to_pdf
    from src.tab_builder import build_musicxml_score

    folder = os.path.dirname(os.path.abspath(score_xml))
    midi = {part: os.path.normpath(os.path.join(folder, path)) for part, path in state["midi"].items()}
    missing = [os.path.basename(p) for p in midi.values() if not os.path.exists(p)]
    if missing:
        raise RetimeError(f"MIDI 파일이 없어 악보를 다시 만들 수 없습니다: {', '.join(missing)}")

    parts, fixes = state["parts"], state.get("drum_fixes") or {}
    if fixes.get("all") == drum_fix.DROP:
        parts = [part for part in parts if part != "drums"]
        if not parts:
            raise RetimeError("드럼만 있는 악보에서는 드럼을 뺄 수 없습니다.")
    elif "drums" in parts and "drums" in midi:
        midi["drums"] = drum_fix.corrected_midi(midi["drums"], fixes)

    backup = None
    if was_edited(score_xml, state):
        name, ext = os.path.splitext(os.path.basename(score_xml))
        backup = os.path.join(folder, "backup", f"{name}_{time.strftime('%Y%m%d_%H%M%S')}{ext}")
        os.makedirs(os.path.dirname(backup), exist_ok=True)
        shutil.copy2(score_xml, backup)

    timing = state["timing"]
    build_musicxml_score(
        drum_midi_path=midi.get("drums", ""), bass_midi_path=midi.get("bass", ""),
        lead_midi_path=midi.get("lead", ""), rhythm_midi_path=midi.get("rhythm", ""),
        vocal_midi_path=midi.get("vocals", ""), output_xml_path=score_xml, song_title=state["title"],
        selected_parts=parts, bpm=timing["bpm"], downbeat=timing["downbeat"],
        beats=np.asarray(timing["beats"]), beats_per_bar=timing["beats_per_bar"], lyrics=state["lyrics"])
    state["score_sha1"] = _digest(score_xml)
    save_state(score_xml, state)
    return {"score_xml": score_xml, "pdf_path": export_score_to_pdf(score_xml, style=style), "backup": backup}


def click_preview(score_xml: str, state: dict, seconds: float = 25.0) -> str:
    """
    A WAV of the song with a click on every beat (a higher one on the first of each bar), from
    a quarter into it, where most bands are playing. Returns its path, in the song's folder.
    """
    import soundfile as sf
    sr = 22050
    y = song_audio(score_xml, state, sr)
    start = int(max(0.0, min(len(y) / sr * 0.25, len(y) / sr - seconds)) * sr)
    y = y[start:start + int(seconds * sr)]
    y = 0.6 * y / (np.abs(y).max() + 1e-6)
    timing = state["timing"]
    first = _downbeat_index(timing)
    t = np.arange(int(0.05 * sr)) / sr
    for k, beat in enumerate(timing["beats"]):
        at = int(beat * sr) - start
        if 0 <= at < len(y):
            bar_start = (k - first) % timing["beats_per_bar"] == 0
            click = (0.5 if bar_start else 0.3) * np.sin(2 * np.pi * (1760 if bar_start else 1175) * t) * np.exp(-60 * t)
            y[at:at + len(click)] += click[:len(y) - at]
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(score_xml))), "beat_preview.wav")
    sf.write(path, np.clip(y, -1, 1), sr)
    return path
