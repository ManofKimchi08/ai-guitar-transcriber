"""
Makes what training/train_guitar_net.py learns from: 30-second band mixes whose guitar notes are
known, taken apart again by Demucs, because that is all the app gets to hear of a guitar (other
instruments leak in, and some of its notes end up in other tracks).

    python training/make_guitar_mixes.py DATA_DIR [--count 1000] [--processes 2]

DATA_DIR holds (all of it CC BY 4.0):
    slakh/<train|validation>/Track*/{metadata.yaml,MIDI/*.mid,stems/*.flac}
        Slakh2100-redux, zenodo.org/records/4599666: songs played by sampled instruments
    guitar-techs/<P1_chords|...|P3_music>/{audio/directinput,audio/micamp,midi}/
        Guitar-TECHS, zenodo.org/records/14963133: three guitarists on electric guitars
    guitarset/{mic,annotation}/     zenodo.org/records/3371780: six guitarists, acoustic guitar
    vocalset/FULL/<male1|...|female9>/**/*.wav      zenodo.org/records/1442513: singers
and gets mixes/<train|validation>/*.npz: the spectrograms the network is given, and the notes. Two
processes of two threads made nine mixes a minute on 4 CPU cores.

GuitarSet's player 04, pieces 03, 06, 09 and 12 of Guitar-TECHS's P3_music and two singers are for
validation. Player 05, Slakh's test songs and EGSet12 (zenodo.org/records/11406378) are never used
here: they were kept for the test.
"""

import argparse
import functools
import glob
import json
import os
import sys
from multiprocessing import get_context

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
import yaml
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src import guitar_net
from src.guitar_net import FINE, LOW, SEMITONES

SR = 44100
SECONDS = 30
N = SECONDS * SR
WINDOWS = (45, 105)       # where in a Slakh song an example starts
# What the examples hold, and how many of each in a thousand: a Slakh song's own guitars ("song"),
# the same notes on strings sampled from Guitar-TECHS ("replayed"), the song just as it is
# ("as is"), a guitarist of Guitar-TECHS or GuitarSet over a Slakh song without its guitars, two of
# them at once ("duo"), a band without a guitar ("none"); "alone": without a band
KINDS = {"song": 217, "replayed": 217, "as is": 109, "techs": 193, "guitarset": 93, "duo": 43, "none": 34,
         "song alone": 14, "replayed alone": 29, "techs alone": 32, "guitarset alone": 19}
# Seconds between a Slakh guitar's notes in its MIDI file and in the sound: the same all through a plugin
LAG = {"AGML2.component": 0.0138, "elektrik_guitar.nkm": 0.0046, "funk_guitar.nkm": 0.029,
       "harmonic_guitar.nkm": 0.0011, "jazz_guitar.nkm": 0.0306, "jazz_guitar2.nkm": 0.0259,
       "jazz_guitar3.nkm": 0.0242, "jazz_guitar4.nkm": 0.0247, "nylon_guitar.nkm": 0.0084,
       "nylon_guitar2.nkm": 0.0065, "rhythm_rock_guitar.nkm": 0.007, "rock_guitar.nkm": 0.0293,
       "solo_guitar.nkm": 0.0134}


# ---------------------------------------------------------------- tones
def peak(y, freq, db, q=0.9):
    """An equalizer band."""
    gain, w = 10 ** (db / 40), 2 * np.pi * freq / SR
    alpha, c = np.sin(w) / 2 / q, np.cos(w)
    b, a = [1 + alpha * gain, -2 * c, 1 - alpha * gain], [1 + alpha / gain, -2 * c, 1 - alpha / gain]
    return lfilter(np.array(b) / a[0], np.array(a) / a[0], y).astype(np.float32)


def highpass(y, freq, order=2):
    return sosfilt(butter(order, freq, "high", fs=SR, output="sos"), y).astype(np.float32)


def lowpass(y, freq, order=4):
    return sosfilt(butter(order, freq, fs=SR, output="sos"), y).astype(np.float32)


def tone(y, rng, db=5):
    for low, high in ((80, 250), (400, 1500), (2000, 7000)):
        y = peak(y, rng.uniform(low, high), rng.uniform(-db, db), 0.7)
    return y


def level(y):
    """RMS of the half seconds in which something sounds."""
    n = SR // 2
    rms = np.array([np.sqrt(np.mean(y[a:a + n] ** 2) + 1e-12) for a in range(0, max(1, len(y) - n + 1), n)])
    return float(np.sqrt(np.mean(rms[rms > 0.1 * rms.max()] ** 2))) + 1e-9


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


def room(y, rng):
    """(2, samples): `y`, mono or stereo, in a room that sounds different left and right."""
    seconds = np.exp(rng.uniform(np.log(0.2), np.log(1.8)))
    n = int(seconds * SR)
    wet = 10 ** (rng.uniform(-26, -9) / 20)
    out = []
    for channel in (np.stack([y, y]) if y.ndim == 1 else y):
        tail = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * np.arange(n) / n).astype(np.float32)
        tail[:int(rng.uniform(0.002, 0.03) * SR)] = 0
        tail = lowpass(tail, rng.uniform(2500, 9000), 1)
        out.append(channel + wet * fftconvolve(channel, tail / np.sqrt(np.sum(tail ** 2)))[:len(channel)])
    return np.stack(out).astype(np.float32)


def echo(y, rng):
    delay, gain = int(rng.uniform(0.18, 0.5) * SR), 10 ** (rng.uniform(-18, -8) / 20)
    out = y.copy()
    for k in (1, 2):
        out[k * delay:] += gain ** k * y[:-k * delay]
    return out


def pan(y, place):
    """(2, samples), `place` from -1 (left) to 1 (right)."""
    angle = (place + 1) * np.pi / 4
    return np.stack([np.cos(angle) * y, np.sin(angle) * y]) * np.sqrt(2)


# ---------------------------------------------------------------- recordings
def load(path, start=0.0, size=None):
    """Mono audio at SR."""
    rate = sf.info(path).samplerate
    y, _ = sf.read(path, start=int(start * rate), frames=-1 if size is None else int(size * rate / SR) + 8,
                   dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    y = y if rate == SR else librosa.resample(y, orig_sr=rate, target_sr=SR)
    return y if size is None else np.pad(y, (0, max(0, size - len(y))))[:size]


def attacks(y, notes):
    """
    `notes` [(start, end, pitch)] moved to where the string is heard to be struck: Guitar-TECHS's
    come from a pickup that is 25 to 50 ms late (or early), the lower the string the more.
    """
    hop = 110
    fps = guitar_net.SR / hop
    y = librosa.resample(y, orig_sr=SR, target_sr=guitar_net.SR)
    sound = guitar_net.spectrogram(y, hop)[FINE * SEMITONES:]
    early, late = int(0.09 * fps), int(0.09 * fps)
    found = []
    for start, _, pitch in notes:
        f, row = int(round(start * fps)), pitch - LOW
        if f - early < 6 or f + late + 6 >= sound.shape[1]:
            found.append((0, 0))
            continue
        rows = [min(SEMITONES - 1, row + h) for h in (0, 12, 19)]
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


class Data:
    """The recordings of one split, "train" or "validation"."""

    def __init__(self, folder, split):
        self.folder, self.split = folder, split
        train = split == "train"
        self.songs = sorted(glob.glob(f"{folder}/slakh/{split}/Track*"))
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
        singers = ["male9", "female8"]
        if train:
            singers = [f"male{k}" for k in range(1, 9)] + [f"female{k}" for k in range(1, 8)]
        self.voices = [f for singer in singers
                       for f in sorted(glob.glob(f"{folder}/vocalset/FULL/{singer}/**/*.wav", recursive=True))]

    @functools.lru_cache(8)
    def stems(self, song):
        with open(f"{song}/metadata.yaml") as f:
            return {k: v for k, v in yaml.safe_load(f)["stems"].items() if os.path.exists(f"{song}/stems/{k}.flac")}

    def stem(self, song, name, window):
        return load(f"{song}/stems/{name}.flac", WINDOWS[window], N)

    def stem_notes(self, song, name, window):
        """[(start, end, pitch, velocity)] of a Slakh instrument, in a window of the song."""
        about = self.stems(song)[name]
        shift = LAG.get(about["plugin_name"].split("/")[-1], 0) - WINDOWS[window]
        midi = pretty_midi.PrettyMIDI(f"{song}/MIDI/{name}.mid")
        return sorted((n.start + shift, max(min(n.end + shift, SECONDS), n.start + shift + 0.03), n.pitch, n.velocity)
                      for i in midi.instruments for n in i.notes if 0 <= n.start + shift < SECONDS - 0.1)

    @functools.lru_cache(200)
    def techs_notes(self, midi):
        notes = sorted((n.start, n.end, n.pitch) for i in pretty_midi.PrettyMIDI(midi).instruments for n in i.notes)
        return attacks(load(self.techs_audio(midi, "directinput")), notes)

    @staticmethod
    def techs_audio(midi, kind):
        folder, name = os.path.split(midi)
        return os.path.join(folder, "..", "audio", kind, name.replace("midi_", kind + "_", 1)[:-4] + ".wav")

    def guitarset_notes(self, name):
        with open(f"{self.folder}/guitarset/annotation/{name}.jams") as f:
            strings = [a for a in json.load(f)["annotations"] if a["namespace"] == "note_midi"]
        return sorted((n["time"], n["time"] + n["duration"], int(round(n["value"])))
                      for string in strings for n in string["data"])


def excerpt(notes, start):
    return [(a - start, min(b - start, SECONDS), p) for a, b, p in notes if start <= a < start + SECONDS - 0.1]


class Strings:
    """Every fret of every string of Guitar-TECHS's two guitars, to play any notes with."""

    def __init__(self, folder):
        self.guitars = []
        for player in ("P1", "P2"):
            midi = f"{folder}/guitar-techs/{player}_singlenotes/midi/midi_allsinglenotes.mid"
            y = load(Data.techs_audio(midi, "directinput"))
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


# ---------------------------------------------------------------- mixes
def octaves_off(y, notes):
    """In which octave a sampled guitar sounds against its notes: -1, 0 or 1, None where it is not clear."""
    sound = guitar_net.spectrogram(librosa.resample(y, orig_sr=SR, target_sr=guitar_net.SR))[:FINE * SEMITONES]
    fps, found = guitar_net.SR / guitar_net.HOP, []
    for start, end, pitch in notes:
        a = int((start + 0.06) * fps)
        b = max(a + 2, int(min(end, start + 0.4) * fps))
        row = (pitch - LOW) * FINE
        if 12 * FINE + 2 <= row < FINE * (SEMITONES - 12) - 4 and b < sound.shape[1]:
            found.append([sound[row + d - 1:row + d + 2, a:b].max() for d in (-12 * FINE, 0, 12 * FINE)])
    if len(found) < 6:
        return 0
    below, own, above = np.array(found).T
    lower, higher = np.mean(below > own + 3), np.median(above - own)
    return -1 if lower > 0.6 else 1 if higher > 20 else 0 if lower < 0.35 and higher < 14 else None


def singing(data, rng):
    y, at = np.zeros(N, np.float32), int(rng.uniform(0, 4) * SR)
    while at < N - SR:
        voice = load(data.voices[rng.integers(len(data.voices))])
        size = min(len(voice), N - at)
        y[at:at + size] += voice[:size] / level(voice)
        at += len(voice) + int(rng.exponential(1.5) * SR)
    return room(tone(y, rng, 3), rng)


def band(data, rng, song, window, skip=()):
    """A Slakh song without its guitars, (2, samples), at level 1."""
    y = np.zeros((2, N), np.float32)
    for name, about in data.stems(song).items():
        kind = about["inst_class"]
        if kind != "Guitar" and kind not in skip:
            place = 0 if kind in ("Drums", "Bass") else rng.uniform(-0.7, 0.7)
            y += pan(data.stem(song, name, window) * 10 ** (rng.normal(0, 2.5) / 20), place)
    return y / level(y.mean(axis=0))


def slakh_guitars(data, strings, song, window, rng, replayed):
    parts, notes, wide = [], [], rng.random() < 0.6
    guitars = [(name, about) for name, about in data.stems(song).items() if about["inst_class"] == "Guitar"]
    for k, (name, about) in enumerate(guitars):
        played = data.stem_notes(song, name, window)
        if not played or about["program_num"] == 31:  # (31: guitar harmonics)
            continue
        if replayed and (about["program_num"] > 25 or rng.random() < 0.5):
            y, played = strings.play([n for n in played if 40 <= n[2] <= 88], rng)
            if not played:
                continue
            y = amplifier(y, rng, None if about["program_num"] > 28 else rng.choice(["clean", "crunch"], p=[0.7, 0.3]))
            y = echo(y, rng) if rng.random() < 0.2 else y
        else:
            y = data.stem(song, name, window)
            played = [n[:3] for n in played]
            off = octaves_off(y, played)
            if off is None:
                continue
            played = [(a, b, p + 12 * off) for a, b, p in played]
            y = tone(y, rng, 4) if rng.random() < 0.5 else y
        place = (-1) ** k * rng.uniform(0.4, 1) if wide and len(guitars) > 1 else rng.uniform(-0.6, 0.6)
        parts.append(pan(y / level(y) * 10 ** (rng.normal(0, 2) / 20), place))
        notes += played
    return parts, notes


def recorded_guitar(data, rng, source):
    """A guitarist of GuitarSet or Guitar-TECHS: ((2, samples), notes)."""
    if source == "guitarset":
        name = data.guitarset[rng.integers(len(data.guitarset))]
        path, notes = f"{data.folder}/guitarset/mic/{name}_mic.wav", data.guitarset_notes(name)
    else:
        kinds = [k for k in data.techs if data.techs[k]]
        share = np.array([{"music": 0.36, "chords": 0.3, "scales": 0.25, "techniques": 0.09}[k] for k in kinds])
        takes = data.techs[rng.choice(kinds, p=share / share.sum())]
        midi = takes[rng.integers(len(takes))]
        path, notes = data.techs_audio(midi, "directinput"), data.techs_notes(midi)
    start = rng.uniform(0, max(0, sf.info(path).duration - SECONDS))
    miked = source == "techs" and data.techs_audio(midi, "micamp")
    if source == "guitarset":
        y = tone(load(path, start, N), rng)
    elif os.path.exists(miked) and rng.random() < 0.3:
        y = tone(load(miked, start, N), rng, 4)
    else:
        y = amplifier(load(path, start, N), rng)
    y = echo(y, rng) if source == "techs" and rng.random() < 0.2 else y
    return pan(y / level(y) * 10 ** (rng.normal(0, 2) / 20), rng.uniform(-0.8, 0.8)), excerpt(notes, start)


def mix(data, strings, kind, rng):
    """((2, samples) of a band, its guitars alone, their notes), or None if there is hardly a note."""
    kind, alone = kind.replace(" alone", ""), kind.endswith("alone")
    needed = kind in ("song", "replayed", "as is")
    while True:  # a song with a band, and with guitars if they are to be used
        song, window = data.songs[rng.integers(len(data.songs))], int(rng.integers(len(WINDOWS)))
        kinds = [about["inst_class"] for about in data.stems(song).values()]
        if "Drums" in kinds and len(kinds) >= 4 and ("Guitar" in kinds) >= needed:
            break
    if kind == "as is":
        y, guitars, notes = np.zeros(N, np.float32), np.zeros(N, np.float32), []
        for name, about in data.stems(song).items():
            stem = data.stem(song, name, window)
            y += stem
            if about["inst_class"] == "Guitar" and about["program_num"] != 31:
                guitars += stem
                played = [n[:3] for n in data.stem_notes(song, name, window)]
                notes += [(a, b, p + 12 * (octaves_off(stem, played) or 0)) for a, b, p in played]
        return (np.stack([y, y]), guitars, notes) if len(notes) >= 4 else None
    if kind == "none":
        y = band(data, rng, song, window)
        y = y + singing(data, rng) * 10 ** (rng.uniform(-5, 4) / 20) if rng.random() < 0.5 else y
        return y, np.zeros(N, np.float32), []
    if kind in ("song", "replayed"):
        parts, notes = slakh_guitars(data, strings, song, window, rng, kind == "replayed")
    else:
        sources = [kind] if kind != "duo" else ["techs", "guitarset" if rng.random() < 0.3 else "techs"]
        parts, notes = [], []
        for source in sources:
            y, played = recorded_guitar(data, rng, source)
            parts.append(y)
            notes += played
    if len(notes) < 4:
        return None
    y = sum(parts)
    y = room(y, rng) if rng.random() < 0.5 else y
    y = y / level(y.mean(axis=0))
    if alone:
        return y, y.mean(axis=0), notes
    y = y * 10 ** (rng.uniform(-10, 3) / 20)
    # (a band whose keyboards are left out loses fewer of the guitar's notes to them)
    skip = () if needed or rng.random() < 0.75 else ("Piano", "Organ", "Synth Pad", "Synth Lead")
    out = y + band(data, rng, song, window, skip)
    if rng.random() < 0.4:
        out = out + singing(data, rng) * 10 ** (rng.uniform(-5, 4) / 20)
    return out, y.mean(axis=0), notes


# ---------------------------------------------------------------- what the app hears of them
def separate(mixes):
    """{track: (samples of all the mixes, one after another)} from Demucs."""
    import torch
    from demucs.apply import apply_model
    global _demucs
    if _demucs is None:
        from demucs.pretrained import get_model
        model = get_model("htdemucs_6s")
        _demucs = (model.models[0] if hasattr(model, "models") else model).eval()
    x, scales = [], []
    for y in mixes:
        mono = y.mean(axis=0)
        scales.append((mono.mean(), mono.std() + 1e-8))
        x.append((y - scales[-1][0]) / scales[-1][1])
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):  # (twice as fast where the CPU has AMX)
        out = apply_model(_demucs, torch.tensor(np.concatenate(x, axis=1))[None], shifts=0, split=True, overlap=0.1)
    out = out[0].float().numpy().mean(axis=1)
    for k, (_, scale) in enumerate(scales):
        out[:, k * N:(k + 1) * N] *= scale
    return dict(zip(_demucs.sources, out))


def pack(db):
    return np.clip(np.round((db + 100) * 2), 0, 255).astype(np.uint8)


def make(job):
    folder, split, examples = job
    global _data
    if folder not in _data:
        _data[folder] = {}
    if split not in _data[folder]:
        _data[folder][split] = Data(folder, split)
    if "strings" not in _data[folder]:
        _data[folder]["strings"] = Strings(folder)
    made = []
    for index, kind in examples:
        rng = np.random.default_rng([index, split == "train"])
        found = mix(_data[folder][split], _data[folder]["strings"], kind, rng)
        if found:
            y, guitars, notes = found
            # The loudest peaks are rounded off, as in a finished recording
            scale = 0.7 / (np.percentile(np.abs(y), 99.9) + 1e-9) * (1 if kind == "as is" else rng.uniform(0.5, 1.1))
            made.append((index, kind, np.tanh(0.9 * y * scale).astype(np.float32), guitars * scale, sorted(notes)))
    if not made:
        return 0
    tracks = separate([y for _, _, y, _, _ in made])
    for k, (index, kind, y, guitars, notes) in enumerate(made):
        guitar, piano, other = (tracks[t][k * N:(k + 1) * N] for t in ("guitar", "piano", "other"))
        sounds = {"guitar": guitar, "band": guitar + piano + other, "mix": y.mean(axis=0)}
        if index % 3 == 0:
            sounds["clean"] = guitars  # the guitars as nobody separated them
        sounds = {name: librosa.resample(s, orig_sr=SR, target_sr=guitar_net.SR) for name, s in sounds.items()}
        arrays = {name: pack(guitar_net.spectrogram(s)) for name, s in sounds.items()}
        np.savez(f"{folder}/mixes/{split}/{index:05d}.npz", kind=kind, notes=np.array(notes, np.float32).reshape(-1, 3),
                 **arrays)
    return len(made)


_demucs, _data = None, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("--count", type=int, default=1000, help="mixes to train on; a tenth more for validation")
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // args.processes)))
    jobs = []
    for split, count in (("validation", args.count // 10), ("train", args.count)):
        os.makedirs(f"{args.data}/mixes/{split}", exist_ok=True)
        rng = np.random.default_rng(split == "train")
        kinds = rng.choice(list(KINDS), size=count, p=np.array(list(KINDS.values())) / sum(KINDS.values()))
        todo = [(k, str(kind)) for k, kind in enumerate(kinds)
                if not os.path.exists(f"{args.data}/mixes/{split}/{k:05d}.npz")]
        jobs += [(args.data, split, todo[a:a + 6]) for a in range(0, len(todo), 6)]
    made = 0
    with get_context("spawn").Pool(args.processes) as pool:
        for count in pool.imap_unordered(make, jobs):
            made += count
            print(made, "mixes", flush=True)


if __name__ == "__main__":
    main()
