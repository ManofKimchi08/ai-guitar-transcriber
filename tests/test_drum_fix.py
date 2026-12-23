"""
Tests for correcting which drums a finished score is written with: every stroke of a drum
moved to another one or left out, the transcribed MIDI kept as it was, corrections taken
back, a song without drums, and the preview that marks the strokes in question.
"""

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from unittest import mock

import numpy as np
import pretty_midi
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import drum_fix, retime
from src.tab_builder import build_musicxml_score

KICK, SNARE, CLOSED, OPEN, TOM, CRASH, RIDE = 36, 38, 42, 46, 47, 49, 51
SR = 44100


def note(pitch, start, velocity=90):
    return pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=start + 0.1)


def groove(bars=8):
    """120 BPM: kick and snare, a ride in eighths (written as a crash in the second half), hats
    with the ride on every bar's last beat, two toms a bar."""
    notes = []
    for bar in range(bars):
        t = 2.0 * bar
        notes += [note(KICK, t), note(KICK, t + 1.0), note(SNARE, t + 0.5), note(SNARE, t + 1.5)]
        notes += [note(RIDE if bar < bars // 2 else CRASH, t + 0.25 * k, 70) for k in range(8)]
        notes += [note(OPEN, t + 1.51), note(TOM, t + 1.25), note(TOM, t + 1.75)]
    return sorted(notes, key=lambda n: n.start)


def pitches(notes):
    return Counter(n.pitch for n in notes)


class TestCorrectedNotes(unittest.TestCase):
    def test_every_stroke_moves_and_the_rest_stays(self):
        before, after = groove(), drum_fix.corrected_notes(groove(), {"crash": "ride"})
        self.assertEqual(pitches(after), pitches(before) - Counter({CRASH: 32}) + Counter({RIDE: 32}))
        self.assertEqual([round(n.start, 6) for n in after], [round(n.start, 6) for n in before])
        self.assertEqual({n.velocity for n in after if n.pitch == RIDE}, {70})
        self.assertEqual([n.start for n in after], sorted(n.start for n in after))

    def test_two_drums_can_trade_places(self):
        after = pitches(drum_fix.corrected_notes(groove(bars=6), {"crash": "ride", "ride": "crash"}))
        self.assertEqual((after[CRASH], after[RIDE]), (24, 24))
        first = drum_fix.corrected_notes(groove(bars=6), {"crash": "ride", "ride": "crash"})[0:3]
        self.assertIn(CRASH, {n.pitch for n in first})  # it was a ride

    def test_a_stroke_the_drum_already_has_is_not_written_twice(self):
        """A ride 10 ms before an open hat, moved to the hats, is that hat; two drums moved
        to the same place at once are one stroke, as hard as the harder one."""
        after = drum_fix.corrected_notes(groove(), {"ride": "hat", "crash": "hat"})
        self.assertEqual((pitches(after)[OPEN], pitches(after)[CLOSED]), (8, 64 - 8))
        both = drum_fix.corrected_notes([note(CRASH, 1.0, 60), note(RIDE, 1.01, 100)], {"ride": "hat", "crash": "hat"})
        self.assertEqual([(n.pitch, n.velocity) for n in both], [(CLOSED, 100)])

    def test_left_out(self):
        self.assertEqual(pitches(drum_fix.corrected_notes(groove(), {"tom": "drop"}))[TOM], 0)
        self.assertEqual(drum_fix.corrected_notes(groove(), {"all": "drop"}), [])

    def test_every_choice_offered_works(self):
        for group, targets in drum_fix.CHOICES.items():
            for target in targets:
                after = pitches(drum_fix.corrected_notes(groove(), {group: target}))
                self.assertFalse(set(after) & set(drum_fix.GROUPS[group]), f"{group} -> {target}")


class TestRebuild(unittest.TestCase):
    """A song folder as the pipeline leaves it, with drums and a bass."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.song = os.path.join(tmp.name, "Song")
        for folder in ("scores", "midi", "stems"):
            os.makedirs(os.path.join(self.song, folder))
        self.drums = self.write("drums.mid", groove(), True)
        bass = self.write("bass.mid", [note(40, 0.5 * k) for k in range(32)], False)
        self.score = os.path.join(self.song, "scores", "Song_score.musicxml")
        self.make(["drums", "bass"], {"drums": self.drums, "bass": bass})

    def write(self, name, notes, is_drum):
        pm = pretty_midi.PrettyMIDI()
        pm.instruments.append(pretty_midi.Instrument(program=0 if is_drum else 33, is_drum=is_drum))
        pm.instruments[0].notes = notes
        path = os.path.join(self.song, "midi", name)
        pm.write(path)
        return path

    def make(self, parts, midi):
        beat_map = {"bpm": 120.0, "downbeat": 0.0, "beats": np.arange(33) * 0.5, "beats_per_bar": 4}
        build_musicxml_score(midi["drums"], midi.get("bass", ""), "", "", self.score, song_title="Song",
                             selected_parts=parts, **beat_map)
        retime.save_state(self.score, retime.new_state(self.score, "Song", parts, midi, beat_map))

    def written(self):
        """How many notes the score holds of each part's drum or string instrument."""
        root = ET.parse(self.score).getroot()
        return Counter(n.find("instrument").get("id") for n in root.iter("note") if n.find("instrument") is not None)

    def parts(self):
        return [p.get("id") for p in ET.parse(self.score).getroot().findall("part")]

    def rebuild(self, fixes, change=lambda timing: timing):
        state = retime.load_state(self.score)
        state["drum_fixes"], state["timing"] = fixes, change(state["timing"])
        with mock.patch("src.pdf_exporter.export_score_to_pdf", return_value=None):
            return retime.rebuild(self.score, state)

    def test_the_score_changes_and_the_transcription_stays(self):
        with open(self.drums, "rb") as f:
            transcribed = f.read()
        before = self.written()
        self.assertEqual((before["P1-I49"], before["P1-I51"]), (32, 32))
        result = self.rebuild({"crash": "ride", "tom": "drop"})
        self.assertIsNone(result["backup"])
        after = self.written()
        self.assertEqual((after["P1-I49"], after["P1-I51"], after["P1-I47"]), (0, 64, 0))
        self.assertEqual((after["P1-I36"], after["P1-I38"]), (before["P1-I36"], before["P1-I38"]))
        with open(self.drums, "rb") as f:
            self.assertEqual(f.read(), transcribed)
        corrected = os.path.join(self.song, "midi", "drums_corrected.mid")
        self.assertEqual(drum_fix.count_strokes(corrected), {"crash": 0, "ride": 64, "hat": 8, "tom": 0})
        # remembered, and taken back without a trace
        self.assertEqual(retime.load_state(self.score)["drum_fixes"], {"crash": "ride", "tom": "drop"})
        self.rebuild({})
        self.assertEqual(self.written(), before)
        self.assertFalse(os.path.exists(corrected))

    def test_a_corrected_tempo_keeps_the_corrected_drums(self):
        self.rebuild({"crash": "ride"})
        state = retime.load_state(self.score)
        state["timing"] = retime.halve_tempo(state["timing"])
        with mock.patch("src.pdf_exporter.export_score_to_pdf", return_value=None):
            retime.rebuild(self.score, state)
        self.assertEqual(self.written()["P1-I49"], 0)

    def test_two_windows_do_not_undo_each_other(self):
        """The tempo window opened before the drums were corrected still builds on them."""
        opened_before = retime.load_state(self.score)
        self.rebuild({"crash": "ride"})
        opened_before["timing"] = retime.halve_tempo(opened_before["timing"])
        state = retime.with_latest(self.score, opened_before, ("timing",))
        self.assertEqual((state["timing"]["bpm"], state["drum_fixes"]), (60.0, {"crash": "ride"}))
        self.assertFalse(retime.was_edited(self.score, state))

    def test_a_song_without_drums(self):
        self.rebuild({"all": "drop"})
        self.assertEqual(self.parts(), ["P2"])
        self.rebuild({})
        self.assertEqual(self.parts(), ["P1", "P2"])
        self.make(["drums"], {"drums": self.drums})
        with self.assertRaises(retime.RetimeError):
            self.rebuild({"all": "drop"})

    def test_a_score_without_a_drum_part_is_explained(self):
        state = retime.load_state(self.score)
        state["parts"] = ["bass"]
        with self.assertRaisesRegex(retime.RetimeError, "드럼 파트가 없습니다"):
            drum_fix.drum_midi(self.score, state)
        os.remove(self.drums)
        with self.assertRaisesRegex(retime.RetimeError, "drums.mid"):
            drum_fix.drum_midi(self.score, retime.load_state(self.score))

    def test_the_preview_ticks_on_the_strokes(self):
        """On a silent stem: the stretch with the most crashes, which play every 0.25 s from 8 s."""
        sf.write(os.path.join(self.song, "stems", "drums.wav"), np.zeros(17 * SR), SR)
        path = drum_fix.stroke_preview(self.score, retime.load_state(self.score), "crash", seconds=6.0)
        y, sr = sf.read(path)
        self.assertAlmostEqual(len(y) / sr, 6.0, delta=0.05)
        loud = np.flatnonzero(np.abs(y) > 0.02) / sr
        ticks = loud[np.r_[True, np.diff(loud) > 0.1]]
        self.assertEqual(len(ticks), 24)
        np.testing.assert_allclose(np.diff(ticks), 0.25, atol=0.005)
        with self.assertRaises(retime.RetimeError):
            state = retime.load_state(self.score)
            state["midi"]["drums"] = "../midi/bass.mid"
            drum_fix.stroke_preview(self.score, state, "ride")


if __name__ == "__main__":
    unittest.main()
