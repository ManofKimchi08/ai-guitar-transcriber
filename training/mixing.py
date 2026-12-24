"""
What training/make_guitar_mixes.py and make_bass_mixes.py have in common: songs of Slakh2100 to play
along with, singers, tones and rooms, and Demucs, which takes the mixes apart again.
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

    def band(self, rng, song, window, skip):
        """A song without the instruments of the classes `skip`, (2, samples), at level 1."""
        y = np.zeros((2, N), np.float32)
        for name, about in self.stems(song).items():
            kind = about["inst_class"]
            if kind not in skip:
                place = 0 if kind in ("Drums", "Bass") else rng.uniform(-0.7, 0.7)
                y += pan(self.stem(song, name, window) * 10 ** (rng.normal(0, 2.5) / 20), place)
        return y / level(y.mean(axis=0))

    def singing(self, rng):
        """Somebody singing something else, (2, samples), 5 dB under the band to 4 dB over it."""
        y, at = np.zeros(N, np.float32), int(rng.uniform(0, 4) * SR)
        while at < N - SR:
            voice = load(self.voices[rng.integers(len(self.voices))])
            size = min(len(voice), N - at)
            y[at:at + size] += voice[:size] / level(voice)
            at += len(voice) + int(rng.exponential(1.5) * SR)
        return room(tone(y, rng, 3), rng) * 10 ** (rng.uniform(-5, 4) / 20)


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
            # The loudest peaks are rounded off, as in a finished recording
            scale = 0.7 / (np.percentile(np.abs(y), 99.9) + 1e-9) * (1 if kind == "as is" else rng.uniform(0.5, 1.1))
            made.append((index, kind, np.tanh(0.9 * y * scale).astype(np.float32), clean * scale, sorted(notes)))
    if not made:
        return 0
    instrument, tracks = mixer.instrument, separate([y for _, _, y, _, _ in made])
    for k, (index, kind, y, clean, notes) in enumerate(made):
        own, *others = (tracks[t][k * N:(k + 1) * N] for t in (instrument.track, *instrument.others))
        sounds = {"track": own, "band": own + sum(others), "mix": y.mean(axis=0)}
        if index % 3 == 0:
            sounds["clean"] = clean  # the instrument as nobody separated it
        sounds = {name: librosa.resample(s, orig_sr=SR, target_sr=string_net.SR) for name, s in sounds.items()}
        arrays = {name: pack(string_net.spectrogram(s, instrument)) for name, s in sounds.items()}
        np.savez(f"{folder}/{instrument.track}_mixes/{split}/{index:05d}.npz", kind=kind,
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
