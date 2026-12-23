"""
Drum Correction Module
The transcriber mixes up some drums, and mostly the same way through a whole song: on this
kit it takes the ride for a crash, on that one a ringing snare for a tom. One choice per
drum ("every crash is a ride") then puts right what would be hundreds of notes by hand.

The choices are kept in the score's state (src/retime.py) as {"crash": "ride", "tom": "drop"},
with "all": "drop" for a song without drums. The transcribed drums.mid is never changed:
retime.rebuild() engraves the corrected copy made here, so every choice can be taken back.
"""

import os

import numpy as np
import pretty_midi

from src.drum_transcriber import NOTES
from src.retime import RetimeError, song_audio

# The drums a choice can be made for, by the GM pitches the score writes them with
GROUPS = {"crash": (49, 52, 55, 57), "ride": (51, 53, 59), "hat": (42, 44, 46), "tom": (41, 43, 45, 47, 48, 50)}
OTHERS = {"snare": (37, 38, 40), "kick": (35, 36)}
DROP = "drop"
CHOICES = {"crash": ("ride", "hat", DROP), "ride": ("crash", "hat", DROP), "hat": ("ride", "crash", DROP),
           "tom": ("snare", "kick", DROP)}
WRITTEN_AS = {"crash": "crash", "ride": "ride", "hat": "closed_hat", "snare": "snare", "kick": "kick"}  # in NOTES
SAME_STROKE_SEC = 0.03    # two notes of one drum closer than this are one stroke


def drum_midi(score_xml: str, state: dict) -> str:
    """The transcribed drums the score was made from."""
    if "drums" not in state["parts"] or "drums" not in state["midi"]:
        raise RetimeError("이 악보에는 드럼 파트가 없습니다.")
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(score_xml)), state["midi"]["drums"]))
    if not os.path.exists(path):
        raise RetimeError(f"MIDI 파일이 없어 드럼을 고칠 수 없습니다: {os.path.basename(path)}")
    return path


def _notes(midi_path: str) -> list:
    return [n for instrument in pretty_midi.PrettyMIDI(midi_path).instruments for n in instrument.notes]


def _group(pitch: int) -> str:
    return next((name for name, pitches in {**GROUPS, **OTHERS}.items() if pitch in pitches), "")


def count_strokes(midi_path: str) -> dict:
    """{"crash": 12, "ride": 340, ...}: how many of each drum were transcribed."""
    found = [_group(n.pitch) for n in _notes(midi_path)]
    return {name: found.count(name) for name in GROUPS}


def corrected_notes(notes: list, fixes: dict) -> list:
    """`notes` with every drum named in `fixes` written as another one, or left out."""
    if fixes.get("all") == DROP:
        return []
    kept = [n for n in notes if _group(n.pitch) not in fixes]
    times = {name: np.array([n.start for n in kept if _group(n.pitch) == name]) for name in {**GROUPS, **OTHERS}}
    last = {}
    for note in sorted(notes, key=lambda n: n.start):
        target = fixes.get(_group(note.pitch), DROP)
        if target == DROP:
            continue
        # A ride moved to the hats where a hat is written already is that same stroke
        near = times[target]
        if len(near) and np.abs(near - note.start).min() < SAME_STROKE_SEC:
            continue
        if target in last and note.start - last[target].start < SAME_STROKE_SEC:
            last[target].velocity = max(last[target].velocity, note.velocity)
            continue
        pitch, length, _ = NOTES[WRITTEN_AS[target]]
        last[target] = pretty_midi.Note(velocity=note.velocity, pitch=pitch, start=note.start, end=note.start + length)
        kept.append(last[target])
    return sorted(kept, key=lambda n: n.start)


def corrected_midi(midi_path: str, fixes: dict) -> str:
    """
    The MIDI to engrave: `midi_path` itself without corrections, else a corrected copy beside
    it (drums_corrected.mid). A copy left from corrections since taken back is removed.
    """
    path = os.path.splitext(midi_path)[0] + "_corrected.mid"
    if not fixes:
        if os.path.exists(path):
            os.remove(path)
        return midi_path
    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    midi.instruments.append(pretty_midi.Instrument(program=0, is_drum=True, name="Drum Kit"))
    midi.instruments[0].notes = corrected_notes(_notes(midi_path), fixes)
    midi.write(path)
    return path


def stroke_preview(score_xml: str, state: dict, group: str, seconds: float = 15.0) -> str:
    """
    A WAV of the separated drums (the song, when they are gone) where most strokes were
    transcribed as `group`, with a tick on each of them. Returns its path, in the song's folder.
    """
    import librosa
    import soundfile as sf
    strokes = np.sort([n.start for n in _notes(drum_midi(score_xml, state)) if _group(n.pitch) == group])
    if not len(strokes):
        raise RetimeError("이 곡에는 그렇게 적힌 음이 없습니다.")
    sr = 44100  # the cymbals are told apart by their highs
    song_dir = os.path.dirname(os.path.dirname(os.path.abspath(score_xml)))
    stem = os.path.join(song_dir, "stems", "drums.wav")
    y = librosa.load(stem, sr=sr, mono=True)[0] if os.path.exists(stem) else song_audio(score_xml, state, sr)
    starts = np.maximum(0, strokes - 1.0)
    start = starts[np.argmax([np.sum((strokes >= s) & (strokes < s + seconds)) for s in starts])]
    first = int(start * sr)
    y = y[first:first + int(seconds * sr)]
    y = 0.6 * y / (np.abs(y).max() + 1e-6)
    t = np.arange(int(0.04 * sr)) / sr
    # The tick keeps out of the way of what it marks: low for cymbals, high for toms
    tick = 0.3 * np.sin(2 * np.pi * (2500 if group == "tom" else 700) * t) * np.exp(-80 * t)
    for stroke in strokes:
        at = int(stroke * sr) - first
        if 0 <= at < len(y):
            y[at:at + len(tick)] += tick[:len(y) - at]
    path = os.path.join(song_dir, "drum_preview.wav")
    sf.write(path, np.clip(y, -1, 1), sr)
    return path
