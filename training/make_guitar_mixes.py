"""
Makes what training/train_string_net.py learns the guitar from: 30-second band mixes whose guitar
notes are known, taken apart again by Demucs, because that is all the app gets to hear of a guitar
(other instruments leak in, and some of its notes end up in other tracks).

    python training/make_guitar_mixes.py DATA_DIR [--count 1000] [--processes 2]

DATA_DIR holds (all of it CC BY 4.0):
    slakh/<train|validation>/Track*/{metadata.yaml,MIDI/*.mid,stems/*.flac}
        Slakh2100-redux, zenodo.org/records/4599666: songs played by sampled instruments
    guitar-techs/<P1_chords|...|P3_music>/{audio/directinput,audio/micamp,midi}/
        Guitar-TECHS, zenodo.org/records/14963133: three guitarists on electric guitars
    guitarset/{mic,annotation}/     zenodo.org/records/3371780: six guitarists, acoustic guitar
    vocalset/FULL/<male1|...|female9>/**/*.wav      zenodo.org/records/1442513: singers
and gets guitar_mixes/<train|validation>/*.npz: the spectrograms the network is given, and the
notes. Two processes of two threads make six mixes a minute on 4 CPU cores.

GuitarSet's player 04, pieces 03, 06, 09 and 12 of Guitar-TECHS's P3_music and two singers are for
validation. Player 05, Slakh's test songs and EGSet12 (zenodo.org/records/11406378) are never used
here: they were kept for the test.
"""

import functools
import glob
import json
import os

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import resample_poly

from mixing import (N, SECONDS, SR, Songs, excerpt, highpass, level, load, lowpass, main, pan, peak, room,
                    string_net, tone, widen)
from src.string_net import FINE, GUITAR

# What the examples hold, and how many of each in a thousand: a Slakh song's own guitars ("song"),
# the same notes on strings sampled from Guitar-TECHS ("replayed"), the song just as it is
# ("as is"), a guitarist of Guitar-TECHS or GuitarSet over a Slakh song without its guitars, two of
# them at once ("duo"), a band without a guitar ("none"); "alone": without a band; "on record": the
# guitar as quiet and as wide as it is in pop songs, or in the middle like a solo, or a lead in the
# middle of wide guitars, and louder singers
KINDS = {"song": 110, "replayed": 110, "as is": 55, "techs": 95, "guitarset": 47, "duo": 21, "none": 17,
         "song alone": 7, "replayed alone": 14, "techs alone": 16, "guitarset alone": 9,
         "song on record": 148, "replayed on record": 148, "techs on record": 113, "guitarset on record": 82,
         "none on record": 10}
# Seconds between a Slakh guitar's notes in its MIDI file and in the sound: the same all through a plugin
LAG = {"AGML2.component": 0.0138, "elektrik_guitar.nkm": 0.0046, "funk_guitar.nkm": 0.029,
       "harmonic_guitar.nkm": 0.0011, "jazz_guitar.nkm": 0.0306, "jazz_guitar2.nkm": 0.0259,
       "jazz_guitar3.nkm": 0.0242, "jazz_guitar4.nkm": 0.0247, "nylon_guitar.nkm": 0.0084,
       "nylon_guitar2.nkm": 0.0065, "rhythm_rock_guitar.nkm": 0.007, "rock_guitar.nkm": 0.0293,
       "solo_guitar.nkm": 0.0134}


def amplifier(y, rng, kind=None):
    """A direct electric guitar signal through an amplifier and a cabinet, clean to metal."""
    drive = {"clean": (0.3, 1.2), "crunch": (3, 9), "lead": (12, 40), "metal": (40, 110)}
    kind = kind or rng.choice(list(drive), p=[0.34, 0.28, 0.22, 0.16])
    gain = np.exp(rng.uniform(*np.log(drive[kind])))
    y = highpass(y / (np.percentile(np.abs(y), 99.5) + 1e-6), rng.uniform(50, 110), 1)
    if kind != "clean":
        y = peak(y, rng.uniform(500, 1000), rng.uniform(0, 9), 0.7)
    if kind == "metal":
        y = highpass(y, rng.uniform(90, 160))
    x, bias = resample_poly(y, 4, 1), rng.uniform(0, 0.3)
    x = np.tanh(gain * x + bias) - np.tanh(bias)
    if kind in ("lead", "metal"):
        x = np.tanh(rng.uniform(1.2, 3) * x)
    y = resample_poly(x, 1, 4).astype(np.float32)[:len(y)]
    y = peak(y, rng.uniform(90, 200), rng.uniform(-5, 5))
    y = peak(y, rng.uniform(350, 1100), rng.uniform(-8, 6))
    y = peak(y, rng.uniform(1800, 3800), rng.uniform(-4, 7))
    return lowpass(highpass(y, rng.uniform(60, 105)), rng.uniform(5500, 9500) if kind == "clean"
                   else rng.uniform(3600, 6200))


def echo(y, rng):
    delay, gain = int(rng.uniform(0.18, 0.5) * SR), 10 ** (rng.uniform(-18, -8) / 20)
    out = y.copy()
    for k in (1, 2):
        out[k * delay:] += gain ** k * y[:-k * delay]
    return out


def place(y, rng, picture, where):
    """(2, samples) of a guitar in a mix: at `where`, or as `picture`, "wide" or "middle", tells."""
    if picture == "wide":
        return widen(y, rng)
    return pan(y, rng.uniform(-0.06, 0.06) if picture == "middle" else where)


def attacks(y, notes):
    """
    `notes` [(start, end, pitch)] moved to where the string is heard to be struck: Guitar-TECHS's
    come from a pickup that is 25 to 50 ms late (or early), the lower the string the more.
    """
    hop = 110
    fps = string_net.SR / hop
    y = librosa.resample(y, orig_sr=SR, target_sr=string_net.SR)
    sound = string_net.spectrogram(y, GUITAR, hop)[GUITAR.tone_rows:]
    early, late = int(0.09 * fps), int(0.09 * fps)
    found = []
    for start, _, pitch in notes:
        f, row = int(round(start * fps)), pitch - GUITAR.low
        if f - early < 6 or f + late + 6 >= sound.shape[1]:
            found.append((0, 0))
            continue
        rows = [min(GUITAR.semitones - 1, row + h) for h in (0, 12, 19)]
        rise = sound[rows, f - early - 5:f + late + 5].mean(axis=0)
        rise = rise[8:] - rise[:-8]
        k = int(np.argmax(rise))
        a = max(0, k - 3)
        near = rise[a:k + 4].clip(0) ** 2
        at = np.sum(np.arange(a, a + len(near)) * near) / max(near.sum(), 1e-9)
        found.append(((at - 5 + 4 - early) / fps, rise.max()))
    found = np.array(found).reshape(-1, 2)
    pitches, clear = np.array([n[2] for n in notes]), found[:, 1] > 5
    out = []
    for (start, end, pitch), (shift, _), sure in zip(notes, found, clear):
        near = found[clear & (np.abs(pitches - pitch) <= 5), 0]
        usual = np.median(near) if len(near) > 4 else np.median(found[clear, 0]) if clear.any() else 0
        if not sure or abs(shift - usual) > 0.035:
            shift = usual
        out.append((max(0, start + shift), max(start + shift + 0.03, end), pitch))
    return sorted(out)


def octaves_off(y, notes):
    """In which octave a sampled guitar sounds against its notes: -1, 0 or 1, None where it is not clear."""
    y = librosa.resample(y, orig_sr=SR, target_sr=string_net.SR)
    sound = string_net.spectrogram(y, GUITAR)[:GUITAR.tone_rows]
    fps, found = string_net.SR / string_net.HOP, []
    for start, end, pitch in notes:
        a = int((start + 0.06) * fps)
        b = max(a + 2, int(min(end, start + 0.4) * fps))
        row = (pitch - GUITAR.low) * FINE
        if 12 * FINE + 2 <= row < FINE * (GUITAR.semitones - 12) - 4 and b < sound.shape[1]:
            found.append([sound[row + d - 1:row + d + 2, a:b].max() for d in (-12 * FINE, 0, 12 * FINE)])
    if len(found) < 6:
        return 0
    below, own, above = np.array(found).T
    lower, higher = np.mean(below > own + 3), np.median(above - own)
    return -1 if lower > 0.6 else 1 if higher > 20 else 0 if lower < 0.35 and higher < 14 else None


class Strings:
    """Every fret of every string of Guitar-TECHS's two guitars, to play any notes with."""

    def __init__(self, folder):
        self.guitars = []
        for player in ("P1", "P2"):
            midi = f"{folder}/guitar-techs/{player}_singlenotes/midi/midi_allsinglenotes.mid"
            y = load(techs_audio(midi, "directinput"))
            notes = attacks(y, sorted((n.start, n.end, n.pitch) for i in pretty_midi.PrettyMIDI(midi).instruments
                                      for n in i.notes))
            samples = {}
            for (start, _, pitch), following in zip(notes, [n[0] for n in notes[1:]] + [len(y) / SR]):
                sound = y[int((start - 0.004) * SR):int(min(following - 0.08, start + 4.5) * SR)]
                if len(sound) > SR // 2 and np.abs(sound).max() > 1e-3:
                    sound = highpass(sound, 60, 1)
                    sound[:88] *= np.linspace(0, 1, 88)
                    samples.setdefault(pitch, []).append(sound / np.abs(sound[:SR // 2]).max())
            self.guitars.append(samples)

    def play(self, notes, rng):
        """(direct signal, the notes there were strings for)"""
        samples = self.guitars[rng.integers(len(self.guitars))]
        y, played, muted = np.zeros(N + 5 * SR, np.float32), [], rng.random() < 0.15
        for start, end, pitch, velocity in notes:
            source = next((pitch + d for d in (0, 1, -1, 2, -2) if pitch + d in samples), None)
            if source is None:
                continue
            sound = samples[source][rng.integers(len(samples[source]))]
            if source != pitch or rng.random() < 0.3:
                step = 2 ** ((pitch - source + rng.normal(0, 0.04)) / 12)
                sound = np.interp(np.arange(0, len(sound) - 1, step), np.arange(len(sound)), sound).astype(np.float32)
            size = int((min(end - start, 0.11) if muted else end - start) * SR) + int(0.02 * SR)
            sound = sound[:size].copy()
            fade = min(len(sound), int(rng.uniform(0.02, 0.06) * SR))
            sound[-fade:] *= np.linspace(1, 0, fade)
            start = max(0, start + rng.normal(0, 0.004))
            a = int(start * SR)
            y[a:a + len(sound)] += sound * (0.25 + 0.75 * velocity / 127) * 10 ** (rng.normal(0, 1.2) / 20)
            played.append((start, min(end, start + len(sound) / SR), pitch))
        return highpass(y[:N], 60, 1), played


def techs_audio(midi, kind):
    folder, name = os.path.split(midi)
    return os.path.join(folder, "..", "audio", kind, name.replace("midi_", kind + "_", 1)[:-4] + ".wav")


class Guitars(Songs):
    instrument = GUITAR

    def __init__(self, folder, split):
        super().__init__(folder, split)
        train = split == "train"
        players = ("00", "01", "02", "03") if train else ("04",)
        self.guitarset = sorted(os.path.basename(f)[:-8] for f in glob.glob(f"{folder}/guitarset/mic/*_mic.wav")
                                if os.path.basename(f)[:2] in players)
        held_out = {f"midi_{k:02d}.mid" for k in (3, 6, 9, 12)}
        self.techs = {}
        for name in ("music", "chords", "scales", "techniques"):
            found = sorted(glob.glob(f"{folder}/guitar-techs/P?_{name}/midi/*.mid"))
            if name == "music":
                found = [f for f in found if (os.path.basename(f) in held_out) != train]
            elif not train:
                found = []
            # (in harmonics another pitch sounds than the one that is fretted)
            self.techs[name] = [f for f in found if "armonic" not in f]
        self.strings = Strings(folder)

    @functools.lru_cache(200)
    def techs_notes(self, midi):
        notes = sorted((n.start, n.end, n.pitch) for i in pretty_midi.PrettyMIDI(midi).instruments for n in i.notes)
        return attacks(load(techs_audio(midi, "directinput")), notes)

    def guitarset_notes(self, name):
        with open(f"{self.folder}/guitarset/annotation/{name}.jams") as f:
            strings = [a for a in json.load(f)["annotations"] if a["namespace"] == "note_midi"]
        return sorted((n["time"], n["time"] + n["duration"], int(round(n["value"])))
                      for string in strings for n in string["data"])

    def song_notes(self, song, name, window):
        late = LAG.get(self.stems(song)[name]["plugin_name"].split("/")[-1], 0)
        return self.stem_notes(song, name, window, late)

    def slakh_guitars(self, song, window, rng, replayed, picture=None):
        parts, notes, wide = [], [], rng.random() < 0.6
        guitars = [(name, about) for name, about in self.stems(song).items() if about["inst_class"] == "Guitar"]
        for k, (name, about) in enumerate(guitars):
            played = self.song_notes(song, name, window)
            if not played or about["program_num"] == 31:  # (31: guitar harmonics)
                continue
            if replayed and (about["program_num"] > 25 or rng.random() < 0.5):
                y, played = self.strings.play([n for n in played if 40 <= n[2] <= 88], rng)
                if not played:
                    continue
                y = amplifier(y, rng, None if about["program_num"] > 28 else
                              rng.choice(["clean", "crunch"], p=[0.7, 0.3]))
                y = echo(y, rng) if rng.random() < 0.2 else y
            else:
                y = self.stem(song, name, window)
                played = [n[:3] for n in played]
                off = octaves_off(y, played)
                if off is None:
                    continue
                played = [(a, b, p + 12 * off) for a, b, p in played]
                y = tone(y, rng, 4) if rng.random() < 0.5 else y
            where = (-1) ** k * rng.uniform(0.4, 1) if wide and len(guitars) > 1 else rng.uniform(-0.6, 0.6)
            parts.append(place(y / level(y) * 10 ** (rng.normal(0, 2) / 20), rng, picture, where))
            notes += played
        return parts, notes

    def recorded_guitar(self, rng, source, picture=None):
        """A guitarist of GuitarSet or Guitar-TECHS: ((2, samples), notes)."""
        if source == "guitarset":
            name = self.guitarset[rng.integers(len(self.guitarset))]
            path, notes = f"{self.folder}/guitarset/mic/{name}_mic.wav", self.guitarset_notes(name)
        else:
            kinds = [k for k in self.techs if self.techs[k]]
            share = np.array([{"music": 0.36, "chords": 0.3, "scales": 0.25, "techniques": 0.09}[k] for k in kinds])
            takes = self.techs[rng.choice(kinds, p=share / share.sum())]
            midi = takes[rng.integers(len(takes))]
            path, notes = techs_audio(midi, "directinput"), self.techs_notes(midi)
        start = rng.uniform(0, max(0, sf.info(path).duration - SECONDS))
        miked = source == "techs" and techs_audio(midi, "micamp")
        if source == "guitarset":
            y = tone(load(path, start, N), rng)
        elif os.path.exists(miked) and rng.random() < 0.3:
            y = tone(load(miked, start, N), rng, 4)
        else:
            y = amplifier(load(path, start, N), rng)
        y = echo(y, rng) if source == "techs" and rng.random() < 0.2 else y
        y, where = y / level(y) * 10 ** (rng.normal(0, 2) / 20), rng.uniform(-0.8, 0.8)
        return place(y, rng, picture, where), excerpt(notes, start)

    def as_is(self, song, window):
        y, guitars, notes = np.zeros(N, np.float32), np.zeros(N, np.float32), []
        for name, about in self.stems(song).items():
            stem = self.stem(song, name, window)
            y += stem
            if about["inst_class"] == "Guitar" and about["program_num"] != 31:
                guitars += stem
                played = [n[:3] for n in self.song_notes(song, name, window)]
                notes += [(a, b, p + 12 * (octaves_off(stem, played) or 0)) for a, b, p in played]
        return (np.stack([y, y]), guitars, notes) if len(notes) >= 4 else None

    def mix(self, kind, rng):
        alone, record = kind.endswith(" alone"), kind.endswith(" on record")
        kind = kind.removesuffix(" alone").removesuffix(" on record")
        own = kind in ("song", "replayed", "as is")  # the song's own guitars are used
        song, window = self.pick(rng, "Guitar" if own else None)
        if kind == "as is":
            return self.as_is(song, window)
        if kind == "none":
            y = self.band(rng, song, window, ("Guitar",), record)
            return y + self.singing(rng, record) if rng.random() < 0.5 else y, np.zeros(N, np.float32), []
        picture = rng.choice(["wide", "middle", "lead"], p=[0.65, 0.15, 0.2]) if record else None
        lead, picture = picture == "lead", "wide" if picture == "lead" else picture
        if own:
            parts, notes = self.slakh_guitars(song, window, rng, kind == "replayed", picture)
        else:
            sources = [kind] if kind != "duo" else ["techs", "guitarset" if rng.random() < 0.3 else "techs"]
            parts, notes = zip(*(self.recorded_guitar(rng, source, picture) for source in sources))
            notes = sum(notes, [])
        if len(notes) < 4:
            return None
        y = sum(parts)
        if lead:
            solo, more = self.recorded_guitar(rng, "techs", "middle")
            y, notes = y + solo * 10 ** (rng.uniform(-2, 7) / 20), notes + more
        y = room(y, rng) if rng.random() < 0.5 else y
        side = level((y[0] - y[1]) / 2) if record else 0
        y = y / (level(y.mean(axis=0)) + side) * (2 ** 0.5 if record else 1)
        if alone:
            return y, y, notes
        y = y * 10 ** (rng.uniform(*((-17, 0) if record else (-10, 3))) / 20)
        # (a band whose keyboards are left out loses fewer of the guitar's notes to them)
        skip = () if own or rng.random() < 0.75 else ("Piano", "Organ", "Synth Pad", "Synth Lead")
        out = y + self.band(rng, song, window, ("Guitar", *skip), record)
        return out + self.singing(rng, record) if rng.random() < (0.85 if record else 0.4) else out, y, notes


if __name__ == "__main__":
    main(Guitars, KINDS, __doc__)
