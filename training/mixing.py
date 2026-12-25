"""
What training/make_guitar_mixes.py, make_bass_mixes.py and guitar_parts.py have in common: songs of
Slakh2100 to play along with, singers, tones, rooms and the stereo picture of records, and Demucs,
which takes the mixes apart again.
"""

import argparse
import functools
import glob
import os
import sys
from multiprocessing import get_context

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
import yaml
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src import string_net

SR = 44100
SECONDS = 30
N = SECONDS * SR
WINDOWS = (45, 105)       # where in a Slakh song an example starts
SINGERS = {"train": [f"male{k}" for k in range(1, 9)] + [f"female{k}" for k in range(1, 8)],
           "validation": ["male9", "female8"]}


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


def pan(y, place):
    """(2, samples), `place` from -1 (left) to 1 (right)."""
    angle = (place + 1) * np.pi / 4
    return np.stack([np.cos(angle) * y, np.sin(angle) * y]) * np.sqrt(2)


# ---------------------------------------------------------------- left and right as on records
def delayed(y, samples):
    """`y` later by `samples`: one number, or one for every sample."""
    n = np.arange(len(y))
    return np.interp(n - samples, n, y).astype(np.float32)


def spread(y, rng):
    """(2, samples): a mono sound through a stereo chorus, a moment later on one side, or from two microphones."""
    way = rng.integers(3)
    if way == 0:
        swing = np.sin(2 * np.pi * rng.uniform(0.3, 1.5) * np.arange(len(y)) / SR)
        wet = rng.uniform(0.4, 1) * delayed(y, (rng.uniform(0.004, 0.012) + rng.uniform(0.0006, 0.002) * swing) * SR)
        sides = [y + wet, y - wet]
    elif way == 1:
        sides = [y, tone(delayed(y, rng.uniform(0.006, 0.028) * SR), rng, 4) * rng.uniform(0.6, 1)]
    else:
        sides = [tone(y, rng, 9), tone(delayed(y, rng.uniform(0.0002, 0.002) * SR), rng, 9)]
    return np.stack(sides[::-1] if rng.random() < 0.5 else sides)


def twice(y, rng):
    """(2, samples): `y` on one side and played once more on the other, a little off in time and pitch."""
    seconds, place = np.arange(len(y) // SR + 2), rng.uniform(0.6, 1)
    n = np.arange(len(y))
    off = rng.uniform(-0.02, 0.02) * SR + np.interp(n, seconds * SR, rng.normal(0, 0.006 * SR, len(seconds)))
    again = tone(np.interp(n * 2 ** (rng.uniform(-6, 6) / 1200) + off, n, y).astype(np.float32), rng)
    return pan(y, place) + pan(again * level(y) / level(again), -place)


def widen(y, rng):
    """(2, samples): a guitar, or singers in the background, as records have them."""
    way = rng.random()
    if way < 0.8:
        return twice(y, rng) if way < 0.45 else spread(y, rng)
    return pan(y, rng.choice([-1, 1]) * rng.uniform(0.35, 1))


# ---------------------------------------------------------------- recordings
def load(path, start=0.0, size=None):
    """Mono audio at SR."""
    rate = sf.info(path).samplerate
    y, _ = sf.read(path, start=int(start * rate), frames=-1 if size is None else int(size * rate / SR) + 8,
                   dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    y = y if rate == SR else librosa.resample(y, orig_sr=rate, target_sr=SR)
    return y if size is None else np.pad(y, (0, max(0, size - len(y))))[:size]


def excerpt(notes, start):
    return [(a - start, min(b - start, SECONDS), p) for a, b, p in notes if start <= a < start + SECONDS - 0.1]


class Songs:
    """The songs and singers of one split, "train" or "validation"."""

    def __init__(self, folder, split):
        self.folder, self.split = folder, split
        self.songs = sorted(glob.glob(f"{folder}/slakh/{split}/Track*"))
        self.voices = [f for singer in SINGERS[split]
                       for f in sorted(glob.glob(f"{folder}/vocalset/FULL/{singer}/**/*.wav", recursive=True))]

    @functools.lru_cache(8)
    def stems(self, song):
        with open(f"{song}/metadata.yaml") as f:
            return {k: v for k, v in yaml.safe_load(f)["stems"].items() if os.path.exists(f"{song}/stems/{k}.flac")}

    def stem(self, song, name, window):
        return load(f"{song}/stems/{name}.flac", WINDOWS[window], N)

    def stem_notes(self, song, name, window, late=0.0):
        """[(start, end, pitch, velocity)] of an instrument in a window of the song; it sounds `late` seconds
        after its notes in the MIDI file."""
        shift = late - WINDOWS[window]
        midi = pretty_midi.PrettyMIDI(f"{song}/MIDI/{name}.mid")
        return sorted((n.start + shift, max(min(n.end + shift, SECONDS), n.start + shift + 0.03), n.pitch, n.velocity)
                      for i in midi.instruments for n in i.notes if 0 <= n.start + shift < SECONDS - 0.1)

    def pick(self, rng, instrument=None):
        """(song, window) of a song with a band, and with `instrument` if it is given"""
        while True:
            song, window = self.songs[rng.integers(len(self.songs))], int(rng.integers(len(WINDOWS)))
            kinds = [about["inst_class"] for about in self.stems(song).values()]
            if "Drums" in kinds and len(kinds) >= 4 and (instrument is None or instrument in kinds):
                return song, window

    def parts(self, rng, song, window, skip, record=False):
        """{"piano", "other", "rhythm" (drums and bass): (2, samples)} of a song without the instruments of
        the classes `skip`. `record`: keyboards and cymbals are wide."""
        parts = {}
        for name, about in self.stems(song).items():
            kind = about["inst_class"]
            if kind in skip:
                continue
            place = 0 if kind in ("Drums", "Bass") else rng.uniform(-0.7, 0.7)
            y = self.stem(song, name, window) * 10 ** (rng.normal(0, 2.5) / 20)
            if record and kind == "Drums":
                skins = lowpass(y, rng.uniform(1500, 4000), 2)
                y = pan(skins, 0) + spread(y - skins, rng)
            else:
                y = spread(y, rng) if record and kind != "Bass" and rng.random() < 0.55 else pan(y, place)
            part = "rhythm" if kind in ("Drums", "Bass") else "piano" if kind == "Piano" else "other"
            parts[part] = parts.get(part, 0) + y
        return parts

    def band(self, rng, song, window, skip, record=False):
        """The same all together, at level 1."""
        y = sum(self.parts(rng, song, window, skip, record).values())
        return y / level(y.mean(axis=0))

    def voice(self, rng):
        """Somebody singing something else, mono."""
        y, at = np.zeros(N, np.float32), int(rng.uniform(0, 4) * SR)
        while at < N - SR:
            voice = load(self.voices[rng.integers(len(self.voices))])
            size = min(len(voice), N - at)
            y[at:at + size] += voice[:size] / level(voice)
            at += len(voice) + int(rng.exponential(1.5) * SR)
        return tone(y, rng, 3)

    def singing(self, rng, record=False):
        """(2, samples): a singer, 5 dB under the band to 4 dB over it, on records with others behind."""
        y = room(self.voice(rng), rng) * 10 ** (rng.uniform(-3 if record else -5, 5 if record else 4) / 20)
        if record and rng.random() < 0.45:
            y = y + room(widen(self.voice(rng), rng), rng) * 10 ** (rng.uniform(-14, -4) / 20)
        return y


# ---------------------------------------------------------------- what the app hears of them
def separate(mixes):
    """{track: (2, samples of all the mixes, one after another)} from Demucs."""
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
    out = out[0].float().numpy()
    for k, (_, scale) in enumerate(scales):
        out[..., k * N:(k + 1) * N] *= scale
    return dict(zip(_demucs.sources, out))


def pack(db):
    return np.clip(np.round((db + 100) * 2), 0, 255).astype(np.uint8)


def heard(instrument, tracks):
    """What the network is given of {track: (2, samples)}, in half dB from -100 up: (sounds, rows, frames)."""
    tracks = {name: librosa.resample(y, orig_sr=SR, target_sr=string_net.SR) for name, y in tracks.items()}
    return pack(np.stack([string_net.spectrogram(y, instrument) for y in string_net.listen(instrument, tracks)]))


def make(job):
    """Writes the examples [(index, kind)] of one split. `mixer(folder, split)`, made once in every
    process, has `instrument` and `mix(kind, rng)`: ((2, samples) of a band, the instrument alone, its
    notes), or None if there is hardly a note."""
    mixer, folder, split, examples = job
    if (folder, split) not in _mixers:
        _mixers[folder, split] = mixer(folder, split)
    mixer, made = _mixers[folder, split], []
    for index, kind in examples:
        rng = np.random.default_rng([index, split == "train"])
        found = mixer.mix(kind, rng)
        if found:
            y, clean, notes = found
            # The loudest peaks are rounded off, as in a finished recording, on records more than those
            loudest = kind.endswith("on record") and rng.random() < 0.6
            scale = 1 if kind == "as is" else rng.uniform(1.1, 2.6) if loudest else rng.uniform(0.5, 1.1)
            scale *= 0.7 / (np.percentile(np.abs(y), 99.9) + 1e-9)
            made.append((index, kind, np.tanh(0.9 * y * scale).astype(np.float32), clean * scale, sorted(notes)))
    if not made:
        return 0
    instrument, tracks = mixer.instrument, separate([y for _, _, y, _, _ in made])
    for k, (index, kind, y, clean, notes) in enumerate(made):
        arrays = {"heard": heard(instrument, {name: y[:, k * N:(k + 1) * N] for name, y in tracks.items()})}
        if index % 3 == 0:
            clean = np.broadcast_to(clean, (2, N)).astype(np.float32)
            arrays["clean"] = heard(instrument, {instrument.track: clean})  # as nobody separated it
        np.savez_compressed(f"{folder}/{instrument.track}_mixes/{split}/{index:05d}.npz", kind=kind,
                            notes=np.array(notes, np.float32).reshape(-1, 3), **arrays)
    return len(made)


_demucs, _mixers = None, {}


def main(mixer, kinds, doc):
    """The command line of both scripts. `kinds`: {what an example holds: how many of them in a thousand}"""
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("--count", type=int, default=1000, help="mixes to train on; a tenth more for validation")
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // args.processes)))
    jobs = []
    for split, count in (("validation", args.count // 10), ("train", args.count)):
        folder = f"{args.data}/{mixer.instrument.track}_mixes/{split}"
        os.makedirs(folder, exist_ok=True)
        rng = np.random.default_rng(split == "train")
        picked = rng.choice(list(kinds), size=count, p=np.array(list(kinds.values())) / sum(kinds.values()))
        todo = [(k, str(kind)) for k, kind in enumerate(picked) if not os.path.exists(f"{folder}/{k:05d}.npz")]
        jobs += [(mixer, args.data, split, todo[a:a + 6]) for a in range(0, len(todo), 6)]
    made = 0
    with get_context("spawn").Pool(args.processes) as pool:
        for count in pool.imap_unordered(make, jobs):
            made += count
            print(made, "mixes", flush=True)
