"""
Tests for correcting a finished score's tempo and bars: the corrections themselves, the
score engraved again on the corrected beats with the same notes, a hand-edited score kept
as a backup, songs converted before the beats were saved, and the beats found again at a
tempo the user gives.
"""

import json
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

import numpy as np
import pretty_midi
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import retime
from src.tab_builder import build_musicxml_score
from tests.test_beat_map import SR, band, beat_times


def timing(bpm=100.0, count=32, downbeat=1, meter=4):
    beats = 0.5 + np.arange(count) * 60.0 / bpm
    return {"bpm": bpm, "downbeat": round(float(beats[downbeat]), 4), "beats": [round(float(b), 4) for b in beats],
            "beats_per_bar": meter}


class TestCorrections(unittest.TestCase):
    def test_double_and_halve_undo_each_other(self):
        start = timing()
        twice = retime.double_tempo(start)
        self.assertEqual(twice["bpm"], 200.0)
        self.assertEqual(len(twice["beats"]), 2 * len(start["beats"]) - 1)
        self.assertIn(start["downbeat"], twice["beats"])
        back = retime.halve_tempo(twice)
        self.assertEqual(back["bpm"], 100.0)
        np.testing.assert_allclose(back["beats"], start["beats"], atol=1e-3)
        self.assertEqual(back["downbeat"], start["downbeat"])

    def test_halving_keeps_the_first_beat_of_the_bar(self):
        for downbeat in (0, 1, 2, 3):
            half = retime.halve_tempo(timing(downbeat=downbeat))
            self.assertIn(timing(downbeat=downbeat)["downbeat"], half["beats"])
            np.testing.assert_allclose(np.diff(half["beats"]), 1.2, atol=1e-3)

    def test_bars_move_by_whole_beats(self):
        start = timing(downbeat=1)
        self.assertEqual(retime.shift_downbeat(start, 1)["downbeat"], start["beats"][2])
        # before the first beat there is none: the same bars, marked a bar later
        self.assertEqual(retime.shift_downbeat(start, -2)["downbeat"], start["beats"][3])
        moved = start
        for _ in range(4):
            moved = retime.shift_downbeat(moved, 1)
        first, again = (np.argmin(np.abs(np.array(t["beats"]) - t["downbeat"])) for t in (start, moved))
        self.assertEqual(first % 4, again % 4)

    def test_tempos_no_score_can_use_are_refused(self):
        with self.assertRaises(retime.RetimeError):
            retime.double_tempo(timing(bpm=160.0))
        with self.assertRaises(retime.RetimeError):
            retime.halve_tempo(timing(bpm=50.0))
        with self.assertRaises(retime.RetimeError):
            retime.track_at("score.musicxml", {"timing": timing()}, 500.0)


class TestRebuild(unittest.TestCase):
    """A song folder as the pipeline leaves it: a 100 BPM band with a guitar in eighth notes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.song = os.path.join(tmp.name, "Song")
        for folder in ("scores", "midi", "stems"):
            os.makedirs(os.path.join(self.song, folder))
        self.beats = beat_times(np.full(48, 100.0))
        self.audio = os.path.join(tmp.name, "Song.wav")
        sf.write(self.audio, band(self.beats, seed=2), SR)
        pm = pretty_midi.PrettyMIDI()
        guitar = pretty_midi.Instrument(program=29)
        guitar.notes = [pretty_midi.Note(velocity=90, pitch=60 + j % 5, start=t, end=t + 0.3)
                        for j, t in enumerate(np.arange(self.beats[0], self.beats[40], 0.3))]
        pm.instruments.append(guitar)
        self.midi = os.path.join(self.song, "midi", "lead_guitar.mid")
        pm.write(self.midi)
        self.score = os.path.join(self.song, "scores", "Song_lead_score.musicxml")
        beat_map = {"bpm": 100.0, "downbeat": self.beats[0], "beats": self.beats, "beats_per_bar": 4}
        build_musicxml_score("", "", self.midi, "", self.score, song_title="Song", selected_parts=["lead"], **beat_map)
        retime.save_state(self.score, retime.new_state(self.score, "Song", ["lead"], {"lead": self.midi}, beat_map,
                                                       audio=self.audio))

    def engraved(self):
        root = ET.parse(self.score).getroot()
        notes = [n for n in root.iter("note") if n.find("rest") is None
                 and not any(t.get("type") == "stop" for t in n.findall("tie"))]
        return {"tempo": float(root.find(".//sound[@tempo]").get("tempo")), "bars": len(root.findall(".//measure")),
                "notes": len(notes), "meter": root.find(".//time/beats").text,
                "length": int(notes[0].find("duration").text)}

    def rebuild(self, change):
        state = retime.load_state(self.score)
        state["timing"] = change(state["timing"])
        with mock.patch("src.pdf_exporter.export_score_to_pdf", return_value=None):
            return retime.rebuild(self.score, state)

    def test_the_same_notes_on_twice_the_beats(self):
        before = self.engraved()
        self.assertAlmostEqual(before["tempo"], 100, delta=1)
        result = self.rebuild(retime.double_tempo)
        after = self.engraved()
        self.assertIsNone(result["backup"])
        self.assertAlmostEqual(after["tempo"], 200, delta=2)
        self.assertEqual(after["notes"], before["notes"])
        self.assertEqual(after["length"], 2 * before["length"])  # eighth notes became quarters
        self.assertAlmostEqual(after["bars"], 2 * before["bars"], delta=1)
        # the correction is remembered, and so is what the app heard first
        state = retime.load_state(self.score)
        self.assertEqual((state["timing"]["bpm"], state["first"]["bpm"]), (200.0, 100.0))

    def test_bars_of_three(self):
        self.rebuild(lambda t: retime.set_meter(t, 3))
        self.assertEqual(self.engraved()["meter"], "3")

    def test_a_hand_edited_score_is_kept(self):
        with open(self.score, "a", encoding="utf-8") as f:
            f.write("<!-- my fingering -->")
        self.assertTrue(retime.was_edited(self.score, retime.load_state(self.score)))
        backup = self.rebuild(lambda t: retime.shift_downbeat(t, 1))["backup"]
        with open(backup, encoding="utf-8") as f:
            self.assertIn("my fingering", f.read())
        self.assertFalse(retime.was_edited(self.score, retime.load_state(self.score)))
        self.assertEqual(os.listdir(os.path.join(self.song, "scores", "backup")), [os.path.basename(backup)])

    def test_missing_midi_is_explained_and_leaves_the_score(self):
        os.remove(self.midi)
        before = open(self.score, encoding="utf-8").read()
        with self.assertRaisesRegex(retime.RetimeError, "lead_guitar.mid"):
            self.rebuild(retime.double_tempo)
        self.assertEqual(open(self.score, encoding="utf-8").read(), before)

    def test_a_song_from_an_older_version(self):
        """No saved beats: they come from the stems, the parts from the score."""
        os.remove(retime.state_path(self.score))
        with self.assertRaises(retime.RetimeError):  # its stems were deleted
            retime.load_state(self.score)
        os.replace(self.audio, os.path.join(self.song, "stems", "drums.wav"))
        state = retime.load_state(self.score)
        self.assertEqual((state["parts"], list(state["midi"])), (["lead"], ["lead"]))
        self.assertAlmostEqual(state["timing"]["bpm"], 100, delta=2)

    def test_the_song_folder_can_be_moved(self):
        moved = self.song + " moved"
        os.replace(self.song, moved)
        self.score = os.path.join(moved, "scores", os.path.basename(self.score))
        self.rebuild(retime.double_tempo)
        self.assertAlmostEqual(self.engraved()["tempo"], 200, delta=2)

    def test_beats_are_found_again_at_the_given_tempo(self):
        """50 BPM asked of a 100 BPM song: every other beat, still on the music's own beats."""
        state = retime.load_state(self.score)
        found = retime.track_at(self.score, state, 50.0)
        self.assertAlmostEqual(found["bpm"], 50, delta=1)
        inside = [b for b in found["beats"] if self.beats[0] <= b <= self.beats[-1]]
        self.assertLess(np.median([np.abs(self.beats - b).min() for b in inside]), 0.03)

    def test_preview_clicks_on_the_beats(self):
        path = retime.click_preview(self.score, retime.load_state(self.score), seconds=10.0)
        y, sr = sf.read(path)
        self.assertAlmostEqual(len(y) / sr, 10.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
