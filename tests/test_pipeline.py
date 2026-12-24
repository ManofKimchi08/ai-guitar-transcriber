"""
Unit and Integration Tests for AI Band Transcriber
"""

import os
import sys
import unittest
import numpy as np
import soundfile as sf
import pretty_midi
import xml.etree.ElementTree as ET

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.guitar_splitter import split_guitar_track
from src.drum_transcriber import transcribe_drums
from src.tab_builder import (optimize_tablature, build_musicxml_score, assign_chord_strings, quantize_onsets,
                             GUITAR_TUNING, BASS_TUNING)
from src.tab_builder import BAR_DIVISIONS, SIXTEENTH
from src.tab_builder import estimate_key
from src.chord_recognizer import STANDARD_VOICINGS, candidate_voicings
from src.pdf_exporter import convert_ly_to_tab_style
from src.fretboard_editor import ScoreFretEditor


class TestBandTranscriber(unittest.TestCase):
    def setUp(self):
        self.test_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_output"))
        os.makedirs(self.test_dir, exist_ok=True)

    def test_guitar_splitter_opposite_polarity_sides(self):
        """Sides in opposite polarity (a stereo widener) must survive a mono downmix."""
        sr = 22050
        duration = 1.0  # 1 second
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        
        # Center signal (Lead): 880 Hz tone
        center_lead = 0.5 * np.sin(2 * np.pi * 880 * t)
        # Side signal (Rhythm): 220 Hz tone with opposite phase
        side_rhythm = 0.5 * np.sin(2 * np.pi * 220 * t)
        
        left = center_lead + side_rhythm
        right = center_lead - side_rhythm
        stereo_audio = np.stack([left, right], axis=1)
        
        test_wav = os.path.join(self.test_dir, "test_guitar.wav")
        sf.write(test_wav, stereo_audio, sr)
        
        res = split_guitar_track(test_wav, self.test_dir)
        self.assertTrue(os.path.exists(res["lead"]))
        self.assertTrue(os.path.exists(res["rhythm"]))
        
        # Verify lead file is mono/center and rhythm is created
        lead_data, _ = sf.read(res["lead"])
        rhythm_data, _ = sf.read(res["rhythm"])
        self.assertGreater(len(lead_data), 0)
        self.assertGreater(len(rhythm_data), 0)

        # Chord recognition downmixes to mono; the rhythm stem must survive that.
        rhythm_mono = rhythm_data if rhythm_data.ndim == 1 else rhythm_data.mean(axis=1)
        self.assertGreater(np.sqrt(np.mean(rhythm_mono ** 2)), 0.1)

    def test_drum_transcriber(self):
        """Test drum transient and onset detection with synthetic kick and snare hits."""
        sr = 22050
        duration = 2.0
        audio = np.zeros(int(sr * duration))
        
        # Kick drum at t = 0.2s (60 Hz decaying sine)
        k_t = np.linspace(0, 0.15, int(sr * 0.15), endpoint=False)
        kick_hit = 0.8 * np.sin(2 * np.pi * 60 * k_t) * np.exp(-15 * k_t)
        idx_kick = int(0.2 * sr)
        audio[idx_kick:idx_kick + len(kick_hit)] += kick_hit
        
        # Snare drum at t = 1.0s (250 Hz + noise decaying)
        s_t = np.linspace(0, 0.15, int(sr * 0.15), endpoint=False)
        snare_hit = 0.7 * (np.sin(2 * np.pi * 250 * s_t) + 0.5 * np.random.randn(len(s_t))) * np.exp(-18 * s_t)
        idx_snare = int(1.0 * sr)
        audio[idx_snare:idx_snare + len(snare_hit)] += snare_hit
        
        drum_wav = os.path.join(self.test_dir, "test_drums.wav")
        sf.write(drum_wav, audio, sr)
        
        drum_mid = os.path.join(self.test_dir, "test_drums.mid")
        transcribe_drums(drum_wav, drum_mid)
        
        self.assertTrue(os.path.exists(drum_mid))
        pm = pretty_midi.PrettyMIDI(drum_mid)
        self.assertTrue(len(pm.instruments) > 0)
        self.assertTrue(pm.instruments[0].is_drum)
        
        pitches = [n.pitch for n in pm.instruments[0].notes]
        # Should detect kick (36) or snare (38)
        self.assertTrue(36 in pitches or 38 in pitches)

    def test_viterbi_tab_optimizer(self):
        """Test DP tab optimizer on an A minor pentatonic phrase: A3, C4, D4, E4, G4, A4."""
        # A minor pentatonic: 57 (A3), 60 (C4), 62 (D4), 64 (E4), 67 (G4), 69 (A4)
        midi_pitches = [57, 60, 62, 64, 67, 69]
        notes = [
            pretty_midi.Note(velocity=100, pitch=p, start=i * 0.25, end=(i + 1) * 0.25)
            for i, p in enumerate(midi_pitches)
        ]
        
        tab_result = optimize_tablature(notes, GUITAR_TUNING)
        self.assertEqual(len(tab_result), len(notes))
        
        # Check that frets and strings are valid
        for note, s, f in tab_result:
            self.assertIn(s, range(1, 7))
            self.assertIn(f, range(0, 23))
            # Verify pitch match: GUITAR_TUNING[s] + f == note.pitch
            self.assertEqual(GUITAR_TUNING[s] + f, note.pitch)

    def test_single_notes_between_chords_stay_near_the_hand(self):
        """After a G chord that only fits at the 10th-12th frets, a single F4 is fretted
        there (G string, 10th fret), not on the high E string's 1st fret."""
        chord = [pretty_midi.Note(velocity=90, pitch=p, start=0.0, end=0.5) for p in (67, 71, 74)]
        single = pretty_midi.Note(velocity=90, pitch=65, start=0.5, end=1.0)
        placed = optimize_tablature(chord + [single], GUITAR_TUNING)
        self.assertEqual(sorted(f for n, s, f in placed if n.start == 0.0), [10, 12, 12])
        (s, f), = [(s, f) for n, s, f in placed if n is single]
        self.assertEqual((s, f), (3, 10))

    def test_musicxml_generation(self):
        """Test building full multi-track MusicXML score."""
        drum_mid = os.path.join(self.test_dir, "test_drums.mid")
        xml_out = os.path.join(self.test_dir, "test_score.musicxml")
        
        build_musicxml_score(
            drum_midi_path=drum_mid,
            bass_midi_path="",
            lead_midi_path="",
            rhythm_midi_path="",
            output_xml_path=xml_out,
            song_title="Test Unit Score"
        )
        
        self.assertTrue(os.path.exists(xml_out))
        tree = ET.parse(xml_out)
        root = tree.getroot()
        self.assertEqual(root.tag, "score-partwise")

    def test_bass_notes_off_the_tab(self):
        """Notes under a four-string bass's E are written an octave up; high ones are fretted past the 15th."""
        midi = pretty_midi.PrettyMIDI()
        midi.instruments.append(pretty_midi.Instrument(program=33))
        midi.instruments[0].notes = [pretty_midi.Note(velocity=90, pitch=p, start=k * 0.5, end=k * 0.5 + 0.4)
                                     for k, p in enumerate((26, 28, 40, 58, 62, 60))]
        bass_mid, xml_out = (os.path.join(self.test_dir, name) for name in ("low_bass.mid", "low_bass.musicxml"))
        midi.write(bass_mid)
        build_musicxml_score("", bass_mid, "", "", xml_out, selected_parts=["bass"])
        written = [BASS_TUNING[int(t.findtext("string"))] + int(t.findtext("fret"))
                   for t in ET.parse(xml_out).getroot().iter("technical")]
        self.assertEqual(written, [38, 28, 40, 58, 62, 60])

    def test_chord_voicings_stay_playable(self):
        """Every recognizer voicing (open and barre) must come back from MIDI as a playable shape."""
        voicings = [(name, v) for name in STANDARD_VOICINGS for v in candidate_voicings(name)]
        for name, voicing in voicings:
            notes = [pretty_midi.Note(velocity=80, pitch=GUITAR_TUNING[s] + f, start=0.0, end=1.0)
                     for s, f in voicing]
            shape = [(s, f) for _, s, f in assign_chord_strings(notes, GUITAR_TUNING)]

            self.assertEqual(len(shape), len(voicing), name)
            self.assertEqual(len({s for s, _ in shape}), len(shape), f"{name}: string collision")
            self.assertEqual(sorted(GUITAR_TUNING[s] + f for s, f in shape),
                             sorted(n.pitch for n in notes), name)
            fretted = [f for _, f in shape if f > 0]
            if fretted:
                self.assertLessEqual(max(fretted) - min(fretted), 3, f"{name}: {shape}")

        # Regression: the Cm barre used to come back as x3-13-0-1-3
        cm = STANDARD_VOICINGS["Cm"]
        notes = [pretty_midi.Note(velocity=80, pitch=GUITAR_TUNING[s] + f, start=0.0, end=1.0) for s, f in cm]
        shape = sorted(((s, f) for _, s, f in assign_chord_strings(notes, GUITAR_TUNING)), reverse=True)
        self.assertEqual(shape, sorted(cm, reverse=True))

    def _build_single_part(self, part, notes, bpm=120.0):
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=0, is_drum=(part == "drums"))
        inst.notes = notes
        pm.instruments.append(inst)
        mid = os.path.join(self.test_dir, f"test_{part}_only.mid")
        pm.write(mid)
        xml_out = os.path.join(self.test_dir, f"test_{part}_only.musicxml")
        paths = {"drums": "", "bass": "", "lead": "", "rhythm": ""}
        paths[part] = mid
        build_musicxml_score(
            drum_midi_path=paths["drums"], bass_midi_path=paths["bass"],
            lead_midi_path=paths["lead"], rhythm_midi_path=paths["rhythm"],
            output_xml_path=xml_out, selected_parts=[part], bpm=bpm
        )
        return ET.parse(xml_out).getroot()

    def test_fast_run_never_stacks_into_chords(self):
        """Sequential notes denser than the 16th grid must not become a same-string chord."""
        run = [pretty_midi.Note(velocity=90, pitch=p, start=i * 0.07, end=i * 0.07 + 0.065)
               for i, p in enumerate([64, 65, 67, 69, 71, 72, 74, 76])]
        root = self._build_single_part("lead", run)
        self.assertEqual(root.findall(".//note/chord"), [])

    def test_chords_from_several_guitars_stay_playable(self):
        """Notes of two guitars sounding together (6:3 5:2 4:0 3:16 2:0 1:2 came out of
        a Slakh song) are cut down to a shape within MAX_CHORD_SPAN frets, bass kept."""
        from src.tab_builder import MAX_CHORD_SPAN
        chord = [pretty_midi.Note(velocity=90, pitch=p, start=0.0, end=0.5) for p in (43, 47, 50, 71, 59, 66)]
        placed = optimize_tablature(chord, GUITAR_TUNING)
        frets = [f for _, _, f in placed if f > 0]
        self.assertLessEqual(max(frets) - min(frets), MAX_CHORD_SPAN)
        self.assertEqual(len({s for _, s, _ in placed}), len(placed))
        self.assertIn(43, [n.pitch for n, _, _ in placed])
        self.assertGreaterEqual(len(placed), 4)

    def test_rhythm_guitar_strums_are_not_split_into_32nds(self):
        """A strum whose last notes come 50 ms late is one chord, and the rhythm guitar is
        never written in 32nds (a Slakh song had up to 8 strums a beat)."""
        notes = []
        for k in range(8):  # eighth-note strums at 120 BPM, the top notes 50 ms late
            t = 0.25 * k
            notes += [pretty_midi.Note(velocity=90, pitch=p, start=t, end=t + 0.2) for p in (40, 47, 52)]
            notes += [pretty_midi.Note(velocity=90, pitch=p, start=t + 0.05, end=t + 0.2) for p in (56, 59)]
            notes.append(pretty_midi.Note(velocity=90, pitch=64, start=t + 0.08, end=t + 0.2))  # a stray note
        root = self._build_single_part("rhythm", notes)
        starts = [n for n in root.findall(".//note") if n.find("chord") is None and n.find("rest") is None]
        durations = {int(n.find("duration").text) for n in starts}
        divisions = int(root.find(".//divisions").text)
        self.assertGreaterEqual(min(durations), divisions // 4)  # nothing shorter than a 16th
        notes_el = [n for n in root.findall(".//note") if n.find("rest") is None]
        sizes, size = [], 0
        for n in notes_el:
            if n.find("chord") is None:
                if size:
                    sizes.append(size)
                size = 1
            else:
                size += 1
        sizes.append(size)
        self.assertGreaterEqual(max(sizes), 5)  # the strum's late notes joined its chord

    def test_measures_are_exactly_full(self):
        """Every measure must add up to one 4/4 bar, chords counted once."""
        notes = []
        for i in range(40):  # strummed chords on uneven timing, some crossing bar lines
            start = i * 0.37
            for p in (40, 47, 52):
                notes.append(pretty_midi.Note(velocity=80, pitch=p, start=start, end=start + 0.9))
        root = self._build_single_part("rhythm", notes, bpm=97.0)
        for measure in root.iter("measure"):
            total = sum(int(n.findtext("duration")) for n in measure.findall("note")
                        if n.find("chord") is None)
            self.assertEqual(total, BAR_DIVISIONS, f"measure {measure.get('number')}")

    def test_quantized_chords_hold_one_note_per_string(self):
        """Even if upstream grouping disagrees, a written chord never reuses a string."""
        a = pretty_midi.Note(velocity=80, pitch=60, start=0.000, end=0.5)
        b = pretty_midi.Note(velocity=80, pitch=61, start=0.020, end=0.5)
        events = quantize_onsets([(a, 2, 1), (b, 2, 2)], seconds_per_div=0.125)
        for _, items, _ in events:
            strings = [s for _, s, _ in items]
            self.assertEqual(len(strings), len(set(strings)))

    def test_drum_hits_on_one_beat_share_a_slot(self):
        """Kick and hi-hat a few ms apart are one drum event, not two sequential ones."""
        hits = [pretty_midi.Note(velocity=100, pitch=36, start=0.0, end=0.1),
                pretty_midi.Note(velocity=100, pitch=42, start=0.04, end=0.1)]
        root = self._build_single_part("drums", hits)
        first = root.find("./part/measure[@number='1']")
        played = [n for n in first.findall("note") if n.find("rest") is None]
        self.assertEqual(len(played), 2)
        self.assertIsNotNone(played[1].find("chord"))

    def test_key_estimation(self):
        def scale(pitches, weights=None):
            weights = weights or [1.0] * len(pitches)
            notes, t = [], 0.0
            for p, w in zip(pitches, weights):
                notes.append(pretty_midi.Note(velocity=80, pitch=p, start=t, end=t + w))
                t += w
            return notes

        self.assertEqual(estimate_key(scale([60, 62, 64, 65, 67, 69, 71], [3, 1, 2, 1, 3, 1, 1]))[0], 0)    # C major
        self.assertEqual(estimate_key(scale([65, 67, 69, 70, 72, 74, 76], [3, 1, 2, 1, 3, 1, 1]))[0], -1)   # F major
        self.assertEqual(estimate_key(scale([64, 66, 67, 69, 71, 72, 74], [3, 1, 2, 1, 3, 1, 1])), (1, "minor"))  # E minor
        self.assertEqual(estimate_key([])[0], 0)

    def test_score_notation_details(self):
        """Tempo, octave clefs, string tuning, drum notation and flat spelling."""
        def write(name, notes, drum=False):
            pm = pretty_midi.PrettyMIDI()
            inst = pretty_midi.Instrument(program=0, is_drum=drum)
            inst.notes = notes
            pm.instruments.append(inst)
            path = os.path.join(self.test_dir, name)
            pm.write(path)
            return path

        N = pretty_midi.Note
        drums = write("nd.mid", [N(100, 36, 0.0, 0.1), N(100, 42, 0.0, 0.1), N(100, 38, 0.5, 0.6)], drum=True)
        bass = write("nb.mid", [N(90, 29, i * 0.5, i * 0.5 + 0.4) for i in range(4)])  # F1
        lead = write("nl.mid", [N(90, p, i * 0.5, i * 0.5 + 0.4) for i, p in enumerate([65, 70, 69, 65, 72, 70])])  # F major, with Bb
        xml_out = os.path.join(self.test_dir, "test_notation.musicxml")
        build_musicxml_score(drums, bass, lead, "", xml_out, selected_parts=["drums", "bass", "lead"], bpm=97.0)
        root = ET.parse(xml_out).getroot()

        # Tempo once, in the first part
        self.assertEqual(len(root.findall(".//direction/sound[@tempo]")), 1)
        self.assertEqual(root.find("./part[@id='P1']//metronome/per-minute").text, "97")

        # Guitar/bass: octave clef and one staff-tuning line per string, lowest string on line 1
        for pid, strings, lowest in (("P2", 4, ("E", "1")), ("P4", 6, ("E", "2"))):
            attrs = root.find(f"./part[@id='{pid}']/measure/attributes")
            self.assertEqual(attrs.findtext("clef/clef-octave-change"), "-1")
            tunings = attrs.findall("staff-details/staff-tuning")
            self.assertEqual(len(tunings), strings)
            line1 = attrs.find("staff-details/staff-tuning[@line='1']")
            self.assertEqual((line1.findtext("tuning-step"), line1.findtext("tuning-octave")), lowest)

        # Flat key: Bb is spelled B-flat, not A-sharp
        self.assertEqual(root.find("./part[@id='P4']/measure/attributes/key/fifths").text, "-1")
        steps = {(p.findtext("step"), p.findtext("alter")) for p in root.findall("./part[@id='P4']//pitch")}
        self.assertIn(("B", "-1"), steps)
        self.assertNotIn(("A", "1"), steps)

        # Drums: unpitched kit pieces that point at declared instruments; hi-hat as x
        declared = {i.get("id") for i in root.findall("./part-list/score-part[@id='P1']/score-instrument")}
        drum_notes = [n for n in root.findall("./part[@id='P1']//note") if n.find("rest") is None]
        self.assertTrue(all(n.find("unpitched") is not None for n in drum_notes))
        self.assertTrue(all(n.find("instrument").get("id") in declared for n in drum_notes))
        hihat = next(n for n in drum_notes if n.find("instrument").get("id") == "P1-I42")
        self.assertEqual((hihat.findtext("unpitched/display-step"), hihat.findtext("notehead")), ("G", "x"))

        # The fretboard editor offers only string instruments
        self.assertEqual([p["id"] for p in ScoreFretEditor(xml_out).parts], ["P2", "P4"])

    def test_long_notes_are_tied_across_bar_lines(self):
        """A note crossing a bar line, or lasting 5 sixteenths, becomes tied standard values."""
        notes = [pretty_midi.Note(velocity=90, pitch=64, start=1.5, end=3.0),   # beat 4 of bar 1 -> bar 2
                 pretty_midi.Note(velocity=90, pitch=67, start=3.0, end=3.625)]  # 5 sixteenths at 120 BPM
        root = self._build_single_part("lead", notes)
        played = [(m.get("number"), n) for m in root.iter("measure") for n in m.findall("note")
                  if n.find("rest") is None]
        summary = [(bar, int(n.findtext("duration")), [t.get("type") for t in n.findall("tie")])
                   for bar, n in played]
        q = SIXTEENTH  # durations in sixteenths
        self.assertEqual(summary, [("1", 4 * q, ["start"]), ("2", 8 * q, ["stop"]),
                                   ("2", 4 * q, ["start"]), ("2", 1 * q, ["stop"])])
        for _, n in played:  # notation programs draw ties from <tied>
            self.assertEqual(len(n.findall("notations/tied")), len(n.findall("tie")))
            self.assertIsNotNone(n.find("notations/technical/fret"))

    def test_bar_lines_follow_the_downbeat(self):
        """Bar 1 starts on the downbeat; earlier notes become a pickup after leading rests."""
        notes = [pretty_midi.Note(velocity=90, pitch=60, start=0.2, end=0.4),   # before the downbeat
                 pretty_midi.Note(velocity=90, pitch=62, start=0.7, end=0.9)]   # on the downbeat
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=29)
        inst.notes = notes
        pm.instruments.append(inst)
        mid = os.path.join(self.test_dir, "test_downbeat.mid")
        pm.write(mid)
        xml_out = os.path.join(self.test_dir, "test_downbeat.musicxml")
        build_musicxml_score("", "", mid, "", xml_out, selected_parts=["lead"], bpm=120.0, downbeat=0.7)
        root = ET.parse(xml_out).getroot()

        def onset_slots(measure):
            pos, result = 0, []
            for n in measure.findall("note"):
                if n.find("rest") is None and n.find("chord") is None:
                    result.append((pos, n.findtext("pitch/step")))
                if n.find("chord") is None:
                    pos += int(n.findtext("duration"))
            return result

        bar1, bar2 = root.findall("./part/measure")[:2]
        self.assertEqual(onset_slots(bar1), [(12 * SIXTEENTH, "C")])  # 0.5 s before the downbeat = 4 sixteenths early
        self.assertEqual(onset_slots(bar2), [(0, "D")])

    def test_silent_intro_adds_no_empty_bars(self):
        """Music starting on the third downbeat begins in bar 1, not after two empty bars."""
        notes = [pretty_midi.Note(velocity=90, pitch=60, start=4.3, end=4.8)]
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=29)
        inst.notes = notes
        pm.instruments.append(inst)
        mid = os.path.join(self.test_dir, "test_late_start.mid")
        pm.write(mid)
        xml_out = os.path.join(self.test_dir, "test_late_start.musicxml")
        build_musicxml_score("", "", mid, "", xml_out, selected_parts=["lead"], bpm=120.0, downbeat=0.3)
        first = ET.parse(xml_out).getroot().find("./part/measure[@number='1']")
        self.assertIsNone(first.findall("note")[0].find("rest"))  # the note opens bar 1

    def test_editor_moves_a_whole_tie_chain(self):
        notes = [pretty_midi.Note(velocity=90, pitch=64, start=1.5, end=3.0)]
        self._build_single_part("lead", notes)
        xml_path = os.path.join(self.test_dir, "test_lead_only.musicxml")
        editor = ScoreFretEditor(xml_path)
        self.assertEqual(len(editor.get_measure_notes("P4", 1)), 1)
        self.assertEqual(editor.get_measure_notes("P4", 2), [])  # the tied continuation is not a new note
        self.assertTrue(editor.update_note_position("P4", 1, 0, 2, 5))
        editor.save_xml()
        frets = [(n.findtext("notations/technical/string"), n.findtext("notations/technical/fret"))
                 for n in ET.parse(xml_path).getroot().iter("note") if n.find("rest") is None]
        self.assertEqual(frets, [("2", "5"), ("2", "5")])

    def test_lilypond_drums_and_tab_clefs(self):
        ly = (
            '\\layout {\n'
            '    \\context { \\Score\n'
            '        autoBeaming = ##f\n'
            '        }\n'
            '    }\n'
            'PartPOneVoiceOne =  \\relative f\' {\n'
            '    \\clef "percussion" \\time 4/4 f4 \\tempo 4=120 g\'\'4 }\n'
            'PartPTwoVoiceOne =  \\relative e,, {\n'
            '    \\tempo 4=120 \\clef "bass_8" \\key g \\major e4 e4\n'
            '    }\n'
            '\\score {\n'
            '        \\new DrumStaff\n'
            '        <<\n'
            '            \\set DrumStaff.instrumentName = "Drums"\n'
            '            \\context DrumVoice = "PartPOneVoiceOne" {  \\PartPOneVoiceOne }\n'
            '            >>\n'
            '    }\n'
        )
        out = convert_ly_to_tab_style(ly, style="tab")
        self.assertNotIn("DrumStaff", out)
        self.assertNotIn("DrumVoice", out)
        self.assertIn('clefs.percussion', out)
        # The bass clef is removed even when it does not directly follow the opening brace
        bass_def = out[out.index("PartPTwoVoiceOne ="):out.index("\\score")]
        self.assertNotIn("\\clef", bass_def)
        # Instrument names get room left of the staves (they ran off the page)
        self.assertIn("\\layout {\n    indent = 30\\mm\n    short-indent = 18\\mm\n    \\context { \\Score", out)
        self.assertEqual(out.count("indent = 30"), 1)


class TestGuitarEngine(unittest.TestCase):
    def test_guitar_parts_use_basic_pitch_or_fall_back(self):
        """Both guitar parts go to polyphonic basic-pitch; without it, to the old engines
        (CREPE for the lead, chord recognition for the rhythm part)."""
        from unittest import mock
        import src.pitch_transcriber as pt
        for available, engine in ((True, "transcribe_with_basic_pitch"), (False, "transcribe_pitch")):
            with mock.patch.object(pt, "basic_pitch_available", return_value=available), \
                    mock.patch.object(pt, "transcribe_with_basic_pitch", return_value="bp") as bp, \
                    mock.patch.object(pt, "transcribe_pitch", return_value="old") as old:
                for part in ("guitar_lead", "guitar_rhythm"):
                    pt.transcribe_guitar("in.wav", "out.mid", part)
                used = bp if available else old
                self.assertEqual([c.kwargs.get("instrument_name") for c in used.call_args_list],
                                 ["guitar_lead", "guitar_rhythm"], engine)
                (old if available else bp).assert_not_called()


class TestPipelineRun(unittest.TestCase):
    """The pipeline's own part of the work, with the engines mocked."""

    def setUp(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.song, self.out = os.path.join(tmp.name, "song.wav"), os.path.join(tmp.name, "out")
        sf.write(self.song, np.zeros(22050), 22050)
        self.stems, self.midi = (os.path.join(self.out, "song", d) for d in ("stems", "midi"))
        os.makedirs(self.stems)
        os.makedirs(self.midi)
        for name in ("drums", "bass", "guitar", "lead", "rhythm"):
            sf.write(os.path.join(self.stems, name + ".wav"), np.zeros(22050), 22050)

    def run_pipeline(self, **mocks):
        """The pipeline's result, and its mocks by name. `mocks`: what those that differ do."""
        from unittest import mock
        import src.pipeline as pipeline

        def write(wav, mid, *args, **kwargs):
            open(mid, "wb").close()

        does = {"split_guitar_track": {"return_value": {"lead": os.path.join(self.stems, "lead.wav"), "rhythm": None,
                                                        "method": "mono-texture", "chordal_share": 0.0}},
                "gate_stem": {"return_value": 1.0}, "transcribe_drums": {"side_effect": write},
                "transcribe_pitch": {"side_effect": write}, "transcribe_guitar": {"side_effect": write},
                "analyze_beat_map": {"return_value": {"bpm": 120.0, "downbeat": 0.0, "beats": [], "beats_per_bar": 4}},
                "build_musicxml_score": {}, "export_score_to_pdf": {"return_value": None}}
        patch = mock.patch.multiple(pipeline, **{k: mock.Mock(**v) for k, v in {**does, **mocks}.items()})
        with patch:
            result = pipeline.run_pipeline(self.song, self.out, skip_separation=True, lyrics=False, log=lambda *a: None)
            return result, {k: getattr(pipeline, k) for k in {**does, **mocks}}

    def test_skipped_part_leaves_no_old_midi(self):
        """A part this run skips (a mono guitar with no chords has no rhythm part) must not
        keep an earlier run's MIDI in the song's folder, where it passes for this run's."""
        stale = os.path.join(self.midi, "rhythm_guitar.mid")
        open(stale, "wb").close()
        result, _ = self.run_pipeline()
        self.assertNotIn("rhythm", result["midi_paths"])
        self.assertFalse(os.path.exists(stale))
        self.assertTrue(os.path.exists(os.path.join(self.midi, "lead_guitar.mid")))

    def test_guitar_notes_are_shared_out(self):
        """The network hears the whole guitar once; lead and rhythm get their share of its notes."""
        notes = [(0.1, 0.3, 64, 90), (0.1, 0.3, 45, 80), (0.5, 0.7, 67, 90)]
        parts = {"lead": os.path.join(self.stems, "lead.wav"), "rhythm": os.path.join(self.stems, "rhythm.wav"),
                 "method": "stereo"}
        result, used = self.run_pipeline(
            hear_notes={"return_value": notes}, split_guitar_track={"return_value": parts},
            share_notes={"return_value": ([notes[0], notes[2]], [notes[1]])})
        self.assertEqual(used["split_guitar_track"].call_args.kwargs["notes"], notes)
        used["transcribe_guitar"].assert_not_called()
        for part, pitches in (("lead", [64, 67]), ("rhythm", [45])):
            midi = pretty_midi.PrettyMIDI(result["midi_paths"][part])
            self.assertEqual([n.pitch for i in midi.instruments for n in i.notes], pitches)

    def test_without_the_guitar_network(self):
        """Each part is then heard by basic-pitch in its own track, as before."""
        parts = {"lead": os.path.join(self.stems, "lead.wav"), "rhythm": os.path.join(self.stems, "rhythm.wav"),
                 "method": "stereo"}
        result, used = self.run_pipeline(hear_notes={"side_effect": FileNotFoundError("guitar_net.npz")},
                                         split_guitar_track={"return_value": parts})
        self.assertEqual([c.args[2] for c in used["transcribe_guitar"].call_args_list], ["guitar_lead", "guitar_rhythm"])
        self.assertLessEqual({"lead", "rhythm"}, set(result["midi_paths"]))

    def test_the_bass_network_and_without_it(self):
        """The bass's notes are the network's; without it TorchCREPE follows the bass, as before."""
        result, used = self.run_pipeline(hear_notes={"return_value": [(0.1, 0.3, 33, 90), (0.5, 0.7, 26, 80)]},
                                         share_notes={"return_value": ([], [])})
        midi = pretty_midi.PrettyMIDI(result["midi_paths"]["bass"])
        self.assertEqual([(i.program, [n.pitch for n in i.notes]) for i in midi.instruments], [(33, [33, 26])])
        used["transcribe_pitch"].assert_not_called()
        result, used = self.run_pipeline(hear_notes={"side_effect": FileNotFoundError("bass_net.npz")})
        self.assertEqual([c.kwargs["instrument_name"] for c in used["transcribe_pitch"].call_args_list], ["bass"])
        self.assertIn("bass", result["midi_paths"])


if __name__ == "__main__":
    unittest.main()
