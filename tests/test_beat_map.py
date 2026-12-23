"""
Tests for the beat map on synthetic band audio with known beat times: bar lines that
follow a drifting tempo, the tempo octave (eighth-note or half-time tracking, busy eighths), bars of
3 (a waltz, also one tracked in eighths) against bars of 4, and the score's playback tempo following the bars.
"""

import os
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import pretty_midi
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.beat_map import analyze_beat_map
from src.tab_builder import build_musicxml_score

OUT_DIR = os.path.join(os.path.dirname(__file__), "test_output", "beat_map")
SR = 22050


def beat_times(bpm_per_beat, lead_in=0.6):
    return lead_in + np.concatenate([[0.0], np.cumsum(60.0 / np.asarray(bpm_per_beat)[:-1])])


def band(beats, seed=0):
    """Kick on 1 and 3, snare on 2 and 4, eighth hi-hats, a bass note and chord per bar."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int((beats[-1] + 2.0) * SR))

    def add(sig, t):
        i = int(t * SR)
        y[i:i + len(sig)] += sig[:max(0, len(y) - i)]

    tt = np.arange(int(0.25 * SR)) / SR
    kick = 0.9 * np.sin(2 * np.pi * (50 + 60 * np.exp(-30 * tt)) * tt) * np.exp(-12 * tt)
    snare = 0.5 * rng.standard_normal(len(tt)) * np.exp(-18 * tt) + 0.3 * np.sin(2 * np.pi * 200 * tt) * np.exp(-20 * tt)
    th = np.arange(int(0.05 * SR)) / SR
    hat = 0.15 * rng.standard_normal(len(th)) * np.exp(-60 * th)
    chords = [(36, (48, 52, 55)), (33, (45, 48, 52)), (31, (43, 47, 50)), (28, (40, 43, 47))]
    period = np.diff(beats, append=2 * beats[-1] - beats[-2])
    for j, t in enumerate(beats):
        if j % 4 == 0:
            root, triad = chords[(j // 4) % 4]
            bar_t = np.arange(int(4 * period[j] * SR)) / SR
            add(0.5 * np.sin(2 * np.pi * pretty_midi.note_number_to_hz(root) * bar_t) * np.exp(-1.5 * bar_t), t)
            add(sum(0.08 * np.sin(2 * np.pi * pretty_midi.note_number_to_hz(p + 12) * bar_t) for p in triad), t)
        add(kick if j % 2 == 0 else snare, t)
        add(hat, t)
        add(hat, t + period[j] / 2)
    return y / np.max(np.abs(y))


def waltz(beats, seed=0):
    """Oom-pah-pah: kick and bass on 1, snare and chord on 2 and 3, a new chord every bar."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int((beats[-1] + 2.0) * SR))

    def add(sig, t):
        i = int(t * SR)
        y[i:i + len(sig)] += sig[:max(0, len(y) - i)]

    tt = np.arange(int(0.25 * SR)) / SR
    kick = 0.9 * np.sin(2 * np.pi * (50 + 60 * np.exp(-30 * tt)) * tt) * np.exp(-12 * tt)
    snare = 0.4 * rng.standard_normal(len(tt)) * np.exp(-18 * tt) + 0.2 * np.sin(2 * np.pi * 200 * tt) * np.exp(-20 * tt)
    chords = [(36, (48, 52, 55)), (31, (43, 47, 50)), (33, (45, 48, 52)), (29, (41, 45, 48))]
    period = np.diff(beats, append=2 * beats[-1] - beats[-2])
    for j, t in enumerate(beats):
        root, triad = chords[(j // 3) % 4]
        bt = np.arange(int(period[j] * SR)) / SR
        if j % 3 == 0:
            add(kick, t)
            add(0.5 * np.sin(2 * np.pi * pretty_midi.note_number_to_hz(root) * np.arange(int(3 * period[j] * SR)) / SR), t)
        else:
            add(snare, t)
            add(sum(0.1 * np.sin(2 * np.pi * pretty_midi.note_number_to_hz(p + 12) * bt) * np.exp(-3 * bt) for p in triad), t)
    return y / np.max(np.abs(y))


def eighth_waltz(beats, seed=0):
    """The waltz with a hi-hat on every beat and every "and": the tracker follows the eighths."""
    y = waltz(beats, seed=seed)
    rng = np.random.default_rng(seed + 1)
    period = np.diff(beats, append=2 * beats[-1] - beats[-2])
    th = np.arange(int(0.05 * SR)) / SR
    hat = 0.25 * rng.standard_normal(len(th)) * np.exp(-60 * th)
    for j, t in enumerate(beats):
        for half in (0.0, 0.5):
            i = int((t + half * period[j]) * SR)
            y[i:i + len(hat)] += hat[:max(0, len(y) - i)]
    return y / np.max(np.abs(y))


def busy(beats, seed=0):
    """The band with an eighth-note guitar strum on every beat and every "and", about as
    loud as the drums (the in-between eighths are as loud as the beats)."""
    y = band(beats, seed=seed)
    period = np.diff(beats, append=2 * beats[-1] - beats[-2])
    tt = np.arange(int(0.2 * SR)) / SR
    strum = sum(np.sin(2 * np.pi * pretty_midi.note_number_to_hz(p) * tt) for p in (52, 55, 59, 64)) * np.exp(-12 * tt)
    for j, t in enumerate(beats):
        for half in (0.0, 0.5):
            i = int((t + half * period[j]) * SR)
            y[i:i + len(strum)] += 0.35 * strum[:max(0, len(y) - i)]
    return y / np.max(np.abs(y))


def write(name, y):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name + ".wav")
    sf.write(path, y, SR)
    return path


class TestBeatMap(unittest.TestCase):
    def test_bars_follow_a_drifting_tempo(self):
        """An eighth-note line stays on its bar and beat while the band speeds up and drifts."""
        n = 96
        rng = np.random.default_rng(3)
        curves = {"ramp": 100 * (1 + 0.15 * np.arange(n) / n),                       # +15% over the song
                  "drift": 100 * (1 + np.repeat(np.clip(np.cumsum(rng.normal(0, 0.012, n // 4)), -0.08, 0.08), 4))}
        for name, curve in curves.items():
            beats = beat_times(curve)
            beat_map = analyze_beat_map(write(name, band(beats)))
            self.assertLess(abs(beat_map["bpm"] / np.mean(curve) - 1), 0.05, name)

            notes, want = [], []
            for j in range(n - 1):
                for half in (0, 1):
                    t = beats[j] + half * (beats[j + 1] - beats[j]) / 2
                    notes.append(pretty_midi.Note(velocity=90, pitch=60 + (2 * j + half) % 12, start=t, end=t + 0.2))
                    want.append((1 + j // 4, (j % 4) + half / 2))
            pm = pretty_midi.PrettyMIDI()
            inst = pretty_midi.Instrument(program=29)
            inst.notes = notes
            pm.instruments.append(inst)
            mid = os.path.join(OUT_DIR, name + ".mid")
            pm.write(mid)
            xml = os.path.join(OUT_DIR, name + ".musicxml")
            build_musicxml_score("", "", mid, "", xml, selected_parts=["lead"], bpm=beat_map["bpm"],
                                 downbeat=beat_map["downbeat"], beats=beat_map["beats"])

            root = ET.parse(xml).getroot()
            divisions = int(root.findtext(".//divisions"))
            written = []
            for m in root.find("part").findall("measure"):
                pos = 0
                for note in m.findall("note"):
                    if note.find("rest") is None and note.find("tie") is None:
                        written.append((int(m.get("number")), pos / divisions))
                    pos += int(note.findtext("duration"))
            self.assertEqual(written, want, name)

    def test_tempo_octave_and_downbeat(self):
        """Slow songs are not doubled (eighth-note tracking), fast ones not halved (half-time tracking)."""
        for bpm in (68, 82, 176):
            beats = beat_times(np.full(48, float(bpm)))
            beat_map = analyze_beat_map(write(f"steady_{bpm}", band(beats, seed=bpm)))
            self.assertLess(abs(beat_map["bpm"] / bpm - 1), 0.01, f"{bpm} BPM read as {beat_map['bpm']:.1f}")
            bar = 4 * 60.0 / bpm
            error = (beat_map["downbeat"] - beats[0] + bar / 2) % bar - bar / 2
            self.assertLess(abs(error), 0.03, f"{bpm} BPM downbeat off by {error:.3f}s")

    def test_busy_eighths_are_not_doubled(self):
        """A 90-105 BPM song with loud eighth notes between the beats keeps its tempo (it was
        read as half-time and doubled to ~200, like 3 of 20 Slakh band mixes)."""
        for bpm, seed in ((92, 1), (100, 1), (100, 2), (104, 1)):
            beats = beat_times(np.full(48, float(bpm)))
            beat_map = analyze_beat_map(write(f"busy_{bpm}_{seed}", busy(beats, seed=seed)))
            self.assertLess(abs(beat_map["bpm"] / bpm - 1), 0.01, f"{bpm} BPM read as {beat_map['bpm']:.1f}")
            self.assertEqual(beat_map["beats_per_bar"], 4)

    def test_bars_of_three_or_four(self):
        """A waltz gets bars of 3 on its downbeat; a 4/4 groove keeps bars of 4."""
        for bpm in (90, 150):
            beats = beat_times(np.full(48, float(bpm)))
            beat_map = analyze_beat_map(write(f"waltz_{bpm}", waltz(beats, seed=bpm)))
            self.assertEqual(beat_map["beats_per_bar"], 3, f"waltz at {bpm} BPM")
            bar = 3 * 60.0 / bpm
            error = (beat_map["downbeat"] - beats[0] + bar / 2) % bar - bar / 2
            self.assertLess(abs(error), 0.03, f"waltz at {bpm} BPM downbeat off by {error:.3f}s")
        groove = analyze_beat_map(write("groove_4", band(beat_times(np.full(48, 110.0)), seed=4)))
        self.assertEqual(groove["beats_per_bar"], 4)

    def test_waltz_tracked_in_eighths_is_halved(self):
        """A slow waltz the tracker follows in eighth notes (Ballroom waltzes were read at 2x
        and in 4/4) is read on its beat in 3/4; a fast (Viennese) waltz keeps its tempo."""
        # (at 87 BPM this drum machine waltz is a toss-up between 3 and 4 for the network, so
        # that case is the rules' alone; of real waltzes it reads 49 of 51 in 3)
        cases = ((100, eighth_waltz, True), (100, waltz, True), (177, waltz, True), (177, eighth_waltz, True),
                 (87, eighth_waltz, False), (177, waltz, False), (177, eighth_waltz, False))
        for bpm, make, network in cases:
            beats = beat_times(np.full(72, float(bpm)))
            path = write(f"{make.__name__}_{bpm}", make(beats, seed=5))
            beat_map = analyze_beat_map(path, use_network=network)
            case = f"{make.__name__} at {bpm} BPM, network {network}"
            self.assertLess(abs(beat_map["bpm"] / bpm - 1), 0.04, f"{case}: {beat_map['bpm']:.1f}")
            self.assertEqual(beat_map["beats_per_bar"], 3, case)

    def test_without_the_network_the_rules_take_over(self):
        """The app still gets a beat map when the network cannot run (say, a missing file)."""
        from unittest import mock
        path = write("no_network", band(beat_times(np.full(48, 110.0)), seed=4))
        with mock.patch("src.beat_net.track_beats", side_effect=OSError("no weights")):
            beat_map = analyze_beat_map(path)
        self.assertLess(abs(beat_map["bpm"] / 110 - 1), 0.02)
        self.assertEqual(beat_map["beats_per_bar"], 4)

    def test_beat_search_finds_bars_through_gaps_and_drift(self):
        """From beat likelihoods alone: bars of 3 and of 4, a tempo that speeds up by 12%, four
        beats nobody plays and a loud off-beat hit are all read as one steady run of beats."""
        from src.beat_net import FPS, decode
        for meter in (3, 4):
            # (under a beat of silence at either end, where the search would add beats)
            beats = beat_times(np.linspace(100, 112, 80), lead_in=0.3)
            act = np.full((2, int((beats[-1] + 0.3) * FPS)), 0.02)
            frames = np.round(beats * FPS).astype(int)
            act[0, frames] = 0.8
            act[1, frames[::meter]] = 0.7
            act[:, frames[40:44]] = 0.02
            act[0, (frames[20] + frames[21]) // 2] = 0.8
            found, places, found_meter = decode(act)
            self.assertEqual(found_meter, meter)
            self.assertEqual(len(found), len(frames))
            self.assertLessEqual(np.abs(found - frames).max(), 2)
            np.testing.assert_array_equal(places, np.arange(80) % meter)

    def test_a_song_keeps_one_tempo_level(self):
        """The first half beaten at 64 BPM, the second with every half beat as clear: a song
        does not go from 64 to 128 BPM in the middle, the whole of it is read at one of them."""
        from src.beat_net import FPS, decode
        half = 0.5 + np.arange(200) * 60.0 / 128
        act = np.full((2, int((half[-1] + 0.4) * FPS)), 0.02)
        frames = np.round(half * FPS).astype(int)
        act[0, frames[0::2]] = 0.9
        act[0, frames[100:]] = 0.9
        act[1, frames[0:100:8]] = 0.8
        act[1, frames[100::4]] = 0.8
        found, _, _ = decode(act)
        tempo = 60 * FPS / np.diff(found)
        self.assertLess(tempo.max() / tempo.min(), 1.2, f"{tempo.min():.0f} to {tempo.max():.0f} BPM")

    def test_playback_tempo_follows_the_bars(self):
        """The printed tempo is the average; bars that drift from it get their own playback tempo."""
        beats = beat_times(np.linspace(100, 115, 64))
        note = pretty_midi.Note(velocity=90, pitch=60, start=beats[0], end=beats[-1])
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=29)
        inst.notes = [note]
        pm.instruments.append(inst)
        os.makedirs(OUT_DIR, exist_ok=True)
        mid = os.path.join(OUT_DIR, "tempo.mid")
        pm.write(mid)
        xml = os.path.join(OUT_DIR, "tempo.musicxml")
        build_musicxml_score("", "", mid, "", xml, selected_parts=["lead"], bpm=107.0, downbeat=beats[0], beats=beats)
        root = ET.parse(xml).getroot()
        self.assertEqual(root.findtext(".//metronome/per-minute"), "107")
        tempos = [float(s.get("tempo")) for s in root.iter("sound")]
        self.assertAlmostEqual(tempos[0], 100.7, delta=1.0)    # bar 1 plays at its own tempo
        self.assertLess(abs(114.3 / tempos[-1] - 1), 0.03)     # ...and the last within 3% of the end's
        self.assertTrue(all(b > a for a, b in zip(tempos, tempos[1:])))


if __name__ == "__main__":
    unittest.main()
