"""
Tests for the guitar and bass networks (src/string_net.py) and for sharing the guitars' notes out
between lead and rhythm guitar, on plucked strings made here.
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import pretty_midi
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.guitar_splitter import share_notes, split_guitar_track
from src.string_net import BASS, GUITAR, HOP, SR, find_notes, hear_notes, listen, one_at_a_time, write_midi

SONG_SR = 44100
SCALE = [52, 55, 57, 59, 62, 64, 67, 69, 71, 74, 76, 79]
BASS_LINE = [28, 28, 31, 33, 35, 36, 38, 40, 43, 40, 38, 33]


def string(pitch, seconds, seed=0, sr=SONG_SR):
    """A plucked string (Karplus-Strong)."""
    period = sr / (440 * 2 ** ((pitch - 69) / 12))
    n = int(period)
    share = period - n
    line = np.random.default_rng(seed).uniform(-1, 1, n + 1)
    out = np.empty(int(seconds * sr))
    out[:n + 1] = line
    for a in range(n + 1, len(out), n):  # a period at a time
        b = min(len(out), a + n)
        i = np.arange(a, b)
        out[a:b] = 0.996 * ((1 - share) * (out[i - n] + out[i - n - 1]) / 2
                            + share * (out[i - n - 1] + out[np.maximum(0, i - n - 2)]) / 2)
    out[-200:] *= np.linspace(1, 0, 200)
    return out


def play(notes, seconds, seed=0):
    """Mono audio of [(start, end, pitch)]."""
    y = np.zeros(int(seconds * SONG_SR))
    for k, (start, end, pitch) in enumerate(notes):
        sound = string(pitch, end - start, seed + k)
        a = int(start * SONG_SR)
        y[a:a + len(sound)] += sound[:len(y) - a]
    return y


def right(found, notes):
    """How many of `notes` were found: same pitch, start within 50 ms."""
    return sum(any(f[2] == n[2] and abs(f[0] - n[0]) < 0.05 for f in found) for n in notes)


class TestStringNet(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, **tracks):
        """The paths of tracks written as {name: audio}, mono or (samples, 2)."""
        paths = {}
        for name, y in tracks.items():
            paths[name] = os.path.join(self.tmp.name, name + ".wav")
            sf.write(paths[name], y, SONG_SR)
        return paths

    def test_hears_a_melody(self):
        melody = [(0.5 + 0.4 * k, 0.9 + 0.4 * k, p) for k, p in enumerate(SCALE)]
        y = 0.3 * play(melody, 6)
        found = hear_notes(GUITAR, self.write(guitar=y, other=0 * y, piano=0 * y, drums=0 * y))
        self.assertGreaterEqual(right(found, melody), 10)
        self.assertLessEqual(len(found), 15)
        self.assertEqual(found, sorted(found))
        for start, end, pitch, velocity in found:
            self.assertTrue(0 <= start < end <= 6.1)
            self.assertTrue(GUITAR.first <= pitch <= GUITAR.last)
            self.assertTrue(40 <= velocity <= 120)

    def test_hears_a_bass_line(self):
        """Struck again at the same pitch, or an octave lower than before: a note each time."""
        line = [(0.5 + 0.4 * k, 0.9 + 0.4 * k, p) for k, p in enumerate(BASS_LINE)]
        y = 0.3 * play(line, 6)
        found = hear_notes(BASS, self.write(bass=y, guitar=0 * y, other=0 * y, piano=0 * y, drums=0 * y))
        self.assertGreaterEqual(right(found, line), 10)
        self.assertLessEqual(len(found), 14)
        for (start, end, pitch, velocity), following in zip(found, found[1:] + [(9,)]):
            self.assertTrue(0 <= start < end <= following[0])
            self.assertTrue(40 <= velocity <= 120)

    def test_silence_has_no_notes(self):
        y = np.zeros(3 * SONG_SR)
        self.assertEqual(hear_notes(GUITAR, self.write(guitar=y, other=y)), [])
        self.assertEqual(hear_notes(BASS, self.write(bass=y)), [])

    def test_leaves_out_what_the_gate_silenced(self):
        melody = [(0.5 + 0.4 * k, 0.9 + 0.4 * k, p) for k, p in enumerate(SCALE)]
        y = 0.3 * play(melody, 6)
        gated = np.where(np.arange(len(y)) < 2.9 * SONG_SR, y, 0)
        paths = self.write(guitar=y, gated=gated)
        found = hear_notes(GUITAR, {"guitar": paths["guitar"]}, gated=paths["gated"])
        self.assertTrue(found)
        self.assertLess(max(n[0] for n in found), 2.9)

    def test_hears_a_lead_between_two_wide_guitars(self):
        melody = [(0.5 + 0.4 * k, 0.9 + 0.4 * k, p) for k, p in enumerate(SCALE)]
        chords = [(0.5 + b, 1.4 + b, p) for b in range(5) for p in ((45, 52, 57) if b % 2 else (43, 50, 55))]
        lead = 0.2 * play(melody, 6)
        y = np.stack([lead + 0.2 * play(chords, 6, 100), lead + 0.2 * play(chords, 6, 200)], axis=1)
        found = hear_notes(GUITAR, self.write(guitar=y, other=0 * y, piano=0 * y, vocals=0 * y, drums=0 * y))
        self.assertGreaterEqual(right(found, melody), 7)  # (of 12)
        self.assertGreaterEqual(right(found, chords), 8)  # (of 15)

    def test_listen(self):
        """Own track, that with the others, everything; for the guitar left minus right, and some tracks alone."""
        tracks = {name: np.array([[a, 1.0], [b, 1.0]]) for name, a, b in
                  (("guitar", 3, 1), ("piano", 0, 4), ("other", 2, 2), ("bass", 5, 5), ("drums", 6, 0))}
        first = [float(y[0]) for y in listen(GUITAR, tracks)]
        self.assertEqual(first, [2, 6, 14, 1, -1, 2, 2, 2, 0])  # (no vocals)
        self.assertEqual(len(first), GUITAR.sounds)
        self.assertEqual([float(y[0]) for y in listen(BASS, tracks)], [5, 11, 14])

    def test_find_notes(self):
        struck, sounding = np.zeros((2, GUITAR.pitches, 200))
        struck[5, 19:22] = 0.5, 0.9, 0.6   # just after frame 20
        sounding[5, 20:50] = 0.9
        struck[5, 80], sounding[5, 80:130] = 0.8, 0.9
        struck[5, 100] = 0.7               # struck again while it sounds
        struck[9, 60] = 0.3                # too unsure
        notes = find_notes(struck, sounding, 40, 0.4)
        self.assertEqual([n[2] for n in notes], [45] * 3)
        for (start, end, _), (a, b) in zip(notes, ((20.05, 50), (80, 100), (100, 130))):
            self.assertAlmostEqual(start, a * HOP / SR, places=3)
            self.assertAlmostEqual(end, b * HOP / SR, places=3)

    def test_one_at_a_time(self):
        """Of notes struck together the surest is kept; none rings into the next."""
        struck = np.zeros((BASS.pitches, 200))
        for pitch, frame, sure in ((33, 50, 0.9), (45, 51, 0.6), (40, 100, 0.5), (28, 101, 0.8), (35, 105, 0.7)):
            struck[pitch - BASS.first, frame] = sure
        notes = [(1.0, 2.5, 33), (1.02, 1.8, 45), (2.0, 2.4, 40), (2.02, 2.6, 28), (2.1, 2.7, 35)]
        self.assertEqual(one_at_a_time(notes, struck, BASS.first), [(1.0, 2.02, 33), (2.02, 2.1, 28), (2.1, 2.7, 35)])
        self.assertEqual(one_at_a_time([], struck, BASS.first), [])

    def test_write_midi(self):
        path = write_midi([(0.5, 1.0, 64, 90), (1.0, 1.5, 67, 80)], os.path.join(self.tmp.name, "a.mid"), "guitar_lead")
        midi = pretty_midi.PrettyMIDI(path)
        self.assertEqual([i.name for i in midi.instruments], ["Lead Guitar"])
        self.assertEqual([(n.pitch, n.velocity) for n in midi.instruments[0].notes], [(64, 90), (67, 80)])
        write_midi([], path, "guitar_rhythm")  # a part that never plays
        self.assertEqual(sum(len(i.notes) for i in pretty_midi.PrettyMIDI(path).instruments), 0)


class TestShareNotes(unittest.TestCase):
    chords = [(0.5 + b, 1.4 + b, p) for b in range(6) for p in ((45, 52, 57, 60) if b % 2 else (43, 47, 50, 55))]
    # (pitches that are no chord note's nor its overtones': where one of them hides the melody, nothing can tell)
    melody = [(0.5 + 0.5 * k, 0.95 + 0.5 * k, p) for k, p in enumerate([61, 63, 65, 68, 70, 77] * 2)]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.wav = os.path.join(self.tmp.name, "guitar.wav")

    def split(self, left, right):
        y = np.stack([left, right], axis=1)
        sf.write(self.wav, y / np.abs(y).max() * 0.9, SONG_SR)
        self.notes = sorted(self.chords + self.melody)
        found = split_guitar_track(self.wav, self.tmp.name, notes=self.notes)
        return found, share_notes(self.notes, self.wav, found)

    def share(self, part, notes):
        return sum(n in part for n in notes) / len(notes)

    def test_a_centred_lead_over_two_takes(self):
        lead = 2.5 * play(self.melody, 7)
        found, (a, b) = self.split(lead + play(self.chords, 7, 100), lead + play(self.chords, 7, 200))
        self.assertEqual(found["method"], "stereo")
        self.assertGreater(self.share(a, self.melody), 0.8)
        self.assertGreater(self.share(b, self.chords), 0.8)
        self.assertEqual(sorted(a + b), self.notes)

    def test_centred_chords_and_a_lead_on_a_side(self):
        chords, lead = play(self.chords, 7, 100), play(self.melody, 7)
        found, _ = self.split(chords + 2.5 * lead, chords)
        a, b = share_notes(self.notes, self.wav, dict(found, method="stereo-swapped"))
        self.assertGreater(self.share(a, self.melody), 0.8)
        self.assertGreater(self.share(b, self.chords), 0.8)

    def test_no_lead_in_the_middle(self):
        found, (a, b) = self.split(play(self.chords, 7, 100), play(self.chords, 7, 200))
        self.assertIsNone(found["lead"])
        self.assertEqual((a, b), ([], self.notes))

    def test_a_mono_guitar_goes_by_what_it_plays(self):
        """Chords for three seconds, then a melody."""
        self.chords = [(0.2 + b, 1.0 + b, p) for b in range(4) for p in (45, 52, 57)]
        self.melody = [(4.5 + 0.3 * k, 4.78 + 0.3 * k, p) for k, p in enumerate(SCALE[:8])]
        y = play(self.chords + self.melody, 7)
        found, (a, b) = self.split(y, y)
        self.assertEqual(found["method"], "mono-texture")
        self.assertEqual(self.share(a, self.melody), 1)
        self.assertEqual(self.share(b, self.chords), 1)


if __name__ == "__main__":
    unittest.main()
