"""
Makes what training/train_string_net.py learns the bass from: 30-second band mixes whose bass notes
are known, taken apart again by Demucs (see make_guitar_mixes.py).

    python training/make_bass_mixes.py DATA_DIR [--count 1000] [--processes 2]

DATA_DIR holds (all of it CC BY 4.0):
    slakh/<train|validation>/Track*/{metadata.yaml,MIDI/*.mid,stems/*.flac}
        Slakh2100-redux, zenodo.org/records/4599666: songs played by sampled instruments
    filobass/{audio_bass_stems,midi_fully_aligned}/
        FiloBass, zenodo.org/records/10069709: a double bass player over 48 jazz standards
    nsynth/<nsynth-train|...>/audio/bass_*.wav
        NSynth, magenta.tensorflow.org/datasets/nsynth: single notes, of 46 basses among others
    vocalset/FULL/<male1|...|female9>/**/*.wav      zenodo.org/records/1442513: singers
and gets bass_mixes/<train|validation>/*.npz: the spectrograms the network is given, and the notes.

Five pieces of FiloBass, two basses of NSynth and two singers are for validation. Eight more pieces,
Slakh's test songs and IDMT-SMT-Bass-Single-Track (zenodo.org/records/7544099) are never used here:
they were kept for the test.
"""

import functools
import glob
import os

import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import resample_poly

from mixing import N, SECONDS, SR, Songs, excerpt, highpass, level, load, lowpass, main, pan, peak, room
from src.string_net import BASS

# What the examples hold, and how many of each in a thousand: a Slakh song's own bass ("song"), the
# same notes on one of NSynth's basses ("replayed"), the song just as it is ("as is"), FiloBass over a
# Slakh song without its bass, a band without a bass ("none"); "alone": without a band
KINDS = {"song": 257, "replayed": 257, "as is": 129, "filobass": 241, "none": 40, "song alone": 17,
         "replayed alone": 29, "filobass alone": 30}
# Seconds between a Slakh bass's notes in its MIDI file and in the sound: the same all through a plugin
LAG = {"classic_bass.nkm": 0.01, "funk_bass.nkm": 0.005, "jazz_upright.nkm": 0.005, "pop_bass.nkm": 0.005,
       "scarbee_jay_bass_both.nkm": -0.005, "scarbee_jay_bass_slap_both.nkm": -0.01, "scarbee_mm_bass.nkm": 0.0125,
       "scarbee_pre_bass.nkm": 0.01, "scarbee_rickenbacker_bass.nkm": 0.03,
       "scarbee_rickenbacker_bass_palm_muted.nkm": 0.03, "upright_bass.nkm": 0.005, "upright_bass2.nkm": 0.005}
FOR_VALIDATION = {"Blues-By-Five", "Autumn-Leaves", "Honeysuckle-Rose", "Milestones", "Sweet-Georgia-Brown",
                  "bass_electronic_027", "bass_synthetic_098"}
FOR_TEST = {"Isotope", "Stella-By-Starlight", "Ladybird", "Doxy", "Out-of-the-Night", "I-ll-Remember-April",
            "Just-Friends", "Soon"}


def compressor(y, rng):
    """What is louder than a threshold is turned down, by a level that rises at once and falls slowly."""
    hop = 64
    peaks = np.abs(y[:len(y) // hop * hop]).reshape(-1, hop).max(axis=1)
    rise, fall = np.exp(-hop / SR / 0.005), np.exp(-hop / SR / rng.uniform(0.06, 0.25))
    followed, now = np.empty(len(peaks)), 0.0
    for k, x in enumerate(peaks):
        keep = rise if x > now else fall
        now = keep * now + (1 - keep) * x
        followed[k] = now
    threshold = np.percentile(followed, 95) * 10 ** (rng.uniform(-18, -5) / 20) + 1e-9
    gain = np.minimum(1, (np.maximum(followed, 1e-9) / threshold) ** (1 / rng.uniform(2, 8) - 1))
    return y * np.interp(np.arange(len(y)), np.arange(len(gain)) * hop + hop / 2, gain).astype(np.float32)


def pedals(y, rng):
    """A bass through some of: compressor, equalizer, an amplifier that growls more or less, tone knob."""
    y = y / (np.percentile(np.abs(y), 99.5) + 1e-6)
    if rng.random() < 0.6:
        y = compressor(y, rng)
    if rng.random() < 0.7:
        y = peak(y, rng.uniform(50, 160), rng.uniform(-6, 6), 0.7)
        y = peak(y, rng.uniform(300, 1200), rng.uniform(-8, 6), 0.7)
        y = peak(y, rng.uniform(1500, 5000), rng.uniform(-10, 8), 0.7)
    if rng.random() < 0.4:
        x = highpass(resample_poly(y, 4, 1), rng.uniform(5, 50), 1)  # (at four times the rate: 20 to 200 Hz)
        x = np.tanh(np.exp(rng.uniform(0, np.log(25))) * x + 0.1) - np.tanh(0.1)
        x = lowpass(resample_poly(x, 1, 4).astype(np.float32)[:len(y)], rng.uniform(1800, 6000))
        share = rng.uniform(0.2, 1)
        y = (1 - share) * y / level(y) + share * x / level(x)
    if rng.random() < 0.3:
        y = lowpass(y, np.exp(rng.uniform(np.log(350), np.log(4000))), 2)
    if rng.random() < 0.3:
        y = highpass(y, rng.uniform(35, 90))
    return y.astype(np.float32)


@functools.lru_cache(300)
def struck_note(path):
    """A note of NSynth from where it is struck, its loudest moment at 1."""
    y = load(path)
    peaks = np.abs(y[:len(y) // 88 * 88]).reshape(-1, 88).max(axis=1)
    loudest = peaks[:SR // 88].max()
    y = y[max(0, int(np.argmax(peaks > 0.1 * loudest)) * 88 - 176):] / (loudest + 1e-9)
    y[:88] *= np.linspace(0, 1, 88)
    return y


class Basses(Songs):
    instrument = BASS

    def __init__(self, folder, split):
        super().__init__(folder, split)
        train = split == "train"
        pieces = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{folder}/filobass/midi_fully_aligned/*.mid"))
        self.pieces = [p for p in pieces if p not in FOR_TEST and (p in FOR_VALIDATION) != train]
        self.basses = {}  # {name: {pitch: [(velocity, path)]}}
        for path in sorted(glob.glob(f"{folder}/nsynth/*/audio/bass_*.wav")):
            name, pitch, velocity = os.path.basename(path)[:-4].split("-")
            # (034 plays an arpeggio instead of a note)
            if (name in FOR_VALIDATION) != train and 22 <= int(pitch) <= 70 and name != "bass_synthetic_034":
                self.basses.setdefault(name, {}).setdefault(int(pitch), []).append((int(velocity), path))
        self.basses = {name: pitches for name, pitches in self.basses.items() if len(pitches) >= 12}

    def replay(self, notes, rng):
        """[(start, end, pitch, velocity)] on one of NSynth's basses: (signal, the notes it could play)"""
        real = [name for name in self.basses if "synthetic" not in name]
        names = real if real and rng.random() < 0.75 else list(self.basses)
        samples, muted = self.basses[names[rng.integers(len(names))]], rng.random() < 0.15
        y, played = np.zeros(N + 5 * SR, np.float32), []
        for start, end, pitch, velocity in notes:
            source = next((pitch + d for d in (0, 1, -1, 2, -2, 3, -3) if pitch + d in samples), None)
            if source is None:
                continue
            sound = struck_note(min(samples[source], key=lambda s: abs(s[0] - velocity))[1])
            if source != pitch:
                step = 2 ** ((pitch - source) / 12)
                sound = np.interp(np.arange(0, len(sound) - 1, step), np.arange(len(sound)), sound).astype(np.float32)
            end = min(end, start + 0.13) if muted else end
            sound = sound[:int((end - start + 0.02) * SR)].copy()
            fade = min(len(sound), int(rng.uniform(0.02, 0.06) * SR))
            sound[-fade:] *= np.linspace(1, 0, fade)
            start = max(0, start + rng.normal(0, 0.004))
            a = int(start * SR)
            y[a:a + len(sound)] += sound * (0.3 + 0.7 * velocity / 127) * 10 ** (rng.normal(0, 1.2) / 20)
            played.append((start, min(end, start + len(sound) / SR), pitch))
        return y[:N], played

    def filobass(self, rng):
        piece = self.pieces[rng.integers(len(self.pieces))]
        path = f"{self.folder}/filobass/audio_bass_stems/{piece}.mp3"
        midi = pretty_midi.PrettyMIDI(f"{self.folder}/filobass/midi_fully_aligned/{piece}.mid")
        start = rng.uniform(5, sf.info(path).duration - SECONDS - 5)
        return load(path, start, N), excerpt(sorted((n.start, n.end, n.pitch) for i in midi.instruments
                                                    for n in i.notes), start)

    def slakh_bass(self, song, window):
        """(the song's bass, its notes with their velocities)"""
        y, notes = np.zeros(N, np.float32), []
        for name, about in self.stems(song).items():
            if about["inst_class"] == "Bass":
                y += self.stem(song, name, window)
                late = LAG.get(about["plugin_name"].split("/")[-1], 0.005)
                # (every one of Slakh's basses sounds an octave lower than its file says)
                notes += [(a, b, p - 12, v) for a, b, p, v in self.stem_notes(song, name, window, late)]
        return y, sorted(notes)

    def mix(self, kind, rng):
        kind, alone = kind.replace(" alone", ""), kind.endswith("alone")
        song, window = self.pick(rng, "Bass" if kind in ("song", "replayed", "as is") else None)
        if kind == "none":
            y = self.band(rng, song, window, ("Bass",))
            return y + self.singing(rng) if rng.random() < 0.4 else y, np.zeros(N, np.float32), []
        y, notes = self.filobass(rng) if kind == "filobass" else self.slakh_bass(song, window)
        if len(notes) < 4:
            return None
        if kind == "replayed":
            y, notes = self.replay(notes, rng)
        notes = [n[:3] for n in notes]
        if kind == "as is":
            whole = sum(self.stem(song, name, window) for name in self.stems(song))
            return np.stack([whole, whole]), y, notes
        y = pedals(y, rng) if rng.random() < 0.7 else y
        y = pan(y / level(y), rng.normal(0, 0.08))
        y = room(y, rng) if rng.random() < 0.2 else y
        y = y / level(y.mean(axis=0))
        if alone:
            return y, y.mean(axis=0), notes
        y = y * 10 ** (rng.uniform(-11, 3) / 20)
        out = y + self.band(rng, song, window, ("Bass",))
        return out + self.singing(rng) if rng.random() < 0.4 else out, y.mean(axis=0), notes


if __name__ == "__main__":
    main(Basses, KINDS, __doc__)
