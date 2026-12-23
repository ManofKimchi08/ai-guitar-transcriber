"""
Guitar Network Module
A small convolutional network hears the guitar's notes in the tracks Demucs separates from a
band's mix. Demucs does not hand over a clean guitar: other instruments leak into its track, and
some of the notes end up in "other" and "piano". basic-pitch, which the app went by before, was
trained on clean recordings. This network was trained on 890 half-minute mixes whose guitar notes
are known, after Demucs had taken them apart (training/make_guitar_mixes.py, train_guitar_net.py),
and it hears the other tracks as well.

F of the notes (right pitch, start within 50 ms) on music it was not trained on, basic-pitch -> now:
  - EGSet12, 12 electric guitar solos, in a band 4 dB louder: 0.52 -> 0.70; without a band, but
    still taken through Demucs: 0.73 -> 0.83
  - GuitarSet's sixth player, acoustic guitar, in a band 4 dB louder: 0.53 -> 0.76
  - songs of Slakh2100's test set as they are: 0.39 -> 0.61
"""

import os

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix, vstack

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guitar_net.npz")
SR = 22050
HOP = 441                 # 50 frames a second
FFT = 8192
LOW, SEMITONES = 27, 98   # the spectrogram covers MIDI 27-124
FINE = 3                  # rows a semitone where the tone is measured (one where the attack is)
FIRST, LAST = 40, 88      # pitches it writes: open low E to the 24th fret of the high E string
PITCHES = LAST - FIRST + 1
HARMONICS = (0.5, 1, 2, 3, 4, 5, 6, 7)
STEPS = ((1, 1), (12, 1), (1, 2), (12, 4), (7, 1), (1, 8), (12, 2), (1, 16), (5, 1), (1, 1))
CHUNK, MARGIN = 1300, 100  # frames given to the network at a time, and what it hears around them
THRESHOLD = 0.45          # how likely a string has to be struck for a note to be written
LOUD = 99.5               # percentile of the mix's spectrogram that levels are measured from
QUIETEST = 15.0           # dB a passage's own level may lie under the song's: silence is not turned up
SILENCE = -55.0           # (songs are at -30 to -15)

_net = None
_kernels = None


def transform(y: np.ndarray, hop: int = HOP) -> np.ndarray:
    """
    (rows, frames), complex: how much of each pitch sounds in mono audio at SR, and in what phase.
    The first rows, FINE a semitone, are measured over long windows (they tell neighbouring pitches
    apart), the last ones, one a semitone, over short windows (they tell when a string is struck).
    """
    global _kernels
    if _kernels is None:
        t = (np.arange(FFT) - FFT / 2) / SR
        parts = []
        for cycles, longest, fine in ((34, 0.37, FINE), (10, 0.08, 1)):
            freqs = 440 * 2 ** ((LOW - 69 + np.arange(SEMITONES * fine) / fine) / 12)
            kernel = np.zeros((len(freqs), FFT), np.complex64)
            for i, f in enumerate(freqs):
                length = min(longest, cycles / f)
                window = np.where(np.abs(t) < length / 2, 0.5 + 0.5 * np.cos(2 * np.pi * t / length), 0)
                kernel[i] = window / window.sum() * np.exp(2j * np.pi * f * t)
            spectrum = np.conj(np.fft.fft(kernel, axis=1))[:, :FFT // 2 + 1] / FFT * 2
            spectrum[np.abs(spectrum) < 0.01 * np.abs(spectrum).max(axis=1, keepdims=True)] = 0
            parts.append(csr_matrix(spectrum.astype(np.complex64)))
        _kernels = vstack(parts).tocsr()
    frames = 1 + len(y) // hop
    y = np.pad(np.asarray(y, np.float32), (FFT // 2, FFT))
    out = np.empty((_kernels.shape[0], frames), np.complex64)
    for a in range(0, frames, 256):
        b = min(frames, a + 256)
        blocks = y[np.arange(FFT)[None] + hop * np.arange(a, b)[:, None]]
        out[:, a:b] = _kernels @ np.fft.rfft(blocks, axis=1).astype(np.complex64).T
    return out


def spectrogram(y: np.ndarray, hop: int = HOP) -> np.ndarray:
    """`transform` in dB, from -100 up."""
    z = transform(y, hop)
    return 10 * np.log10(z.real ** 2 + z.imag ** 2 + 1e-10)


class Listen(nn.Module):
    """3 pitches x 5 frames, `pitch_step` semitones and `time_step` frames apart (neighbours, octaves
    or fifths; a moment or seconds), added to its input."""

    def __init__(self, channels, pitch_step, time_step, dropout):
        super().__init__()
        self.n1 = nn.BatchNorm2d(channels)
        self.a = nn.Conv2d(channels, channels, (3, 5), padding=(pitch_step, 2 * time_step),
                           dilation=(pitch_step, time_step), bias=False)
        self.n2 = nn.BatchNorm2d(channels)
        self.b = nn.Conv2d(channels, channels, 1)
        self.d = nn.Dropout2d(dropout)

    def forward(self, x):
        return x + self.d(self.b(F.relu(self.n2(self.a(F.relu(self.n1(x)))))))


class GuitarNetLayers(nn.Module):
    """
    Spectrograms (batch, 3, rows, frames) of the guitar track, of guitar + piano + other and of the
    whole mix -> logits (batch, 2, PITCHES, frames): a string is struck, a string sounds.
    """

    def __init__(self, channels=48, steps=STEPS, dropout=0.0):
        super().__init__()
        n = 3 * len(HARMONICS)
        self.b0, self.b1 = nn.BatchNorm2d(n), nn.BatchNorm2d(n)
        self.tone = nn.Conv2d(n, channels, (FINE, 5), stride=(FINE, 1), padding=(0, 2))
        self.attack = nn.Conv2d(n, channels, (1, 5), padding=(0, 2))
        self.pitch = nn.Parameter(torch.zeros(1, channels, PITCHES, 1))
        self.blocks = nn.ModuleList([Listen(channels, p, t, dropout) for p, t in steps])
        self.g = nn.ModuleList([nn.Conv1d(2 * channels, channels, 1) for _ in range(len(steps) // 3)])
        self.n = nn.BatchNorm2d(channels)
        self.out = nn.Conv2d(channels, 2, 1)
        nn.init.constant_(self.out.bias, -3.0)
        # Where each pitch's harmonics are in the spectrogram: they become channels, so that the
        # same few weights hear every pitch
        octaves = np.log2(HARMONICS)[:, None]
        tone = np.round(12 * FINE * octaves) + FINE * (FIRST - LOW) - 1 + np.arange(FINE * PITCHES)
        attack = np.round(12 * octaves) + FIRST - LOW + np.arange(PITCHES)
        self.tone_rows = np.clip(tone, 0, FINE * SEMITONES - 1).astype(int)
        self.attack_rows = np.clip(attack, 0, SEMITONES - 1).astype(int) + FINE * SEMITONES

    def forward(self, x):
        h = (self.tone(self.b0(x[:, :, self.tone_rows].flatten(1, 2)))
             + self.attack(self.b1(x[:, :, self.attack_rows].flatten(1, 2))) + self.pitch)
        for i, block in enumerate(self.blocks):
            h = block(h)
            if i % 3 == 2:  # what all the pitches do at this moment
                h = h + self.g[i // 3](torch.cat([h.mean(2), h.amax(2)], 1))[:, :, None]
        return self.out(F.relu(self.n(h)))


def activations(guitar: np.ndarray, band: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """
    (2, PITCHES, frames): how likely each string is struck and sounds on each frame, from mono
    audio at SR: the guitar track, guitar + piano + other (Demucs puts some of the guitar's notes
    there) and the whole mix.
    """
    from src.beat_net import load_weights
    global _net
    if _net is None:
        _net = load_weights(GuitarNetLayers(), WEIGHTS).eval()
    x = np.stack([spectrogram(y) for y in (guitar, band, mix)])
    loud = x[2, :FINE * SEMITONES]  # how loud the song is
    least = max(SILENCE, np.percentile(loud[:, ::4], LOUD) - QUIETEST)
    frames = x.shape[2]
    out = np.empty((2, PITCHES, frames), np.float32)
    for a in range(0, frames, CHUNK):
        b = min(frames, a + CHUNK)
        lo, hi = max(0, a - MARGIN), min(frames, b + MARGIN)
        level = max(least, np.percentile(loud[:, lo:hi], LOUD))
        part = np.clip((x[None, :, :, lo:hi] - level + 70) / 70, 0, 1.4)
        with torch.no_grad():
            likely = torch.sigmoid(_net(torch.from_numpy(part.astype(np.float32))))[0].numpy()
        out[:, :, a:b] = likely[:, :, a - lo:b - lo]
    return out


def find_notes(struck: np.ndarray, sounding: np.ndarray, threshold: float, release: float = 0.35) -> list:
    """
    [(start, end, pitch)] in seconds, in time order, from how likely each pitch is struck and is
    sounding on each frame ((PITCHES, frames) each): a note starts at every peak of the first above
    `threshold` and lasts until the second falls under `release` for two frames or the string is
    struck again.
    """
    p = np.pad(struck, ((0, 0), (2, 2)))
    here = p[:, 2:-2]
    peak = ((here > threshold) & (here >= p[:, 1:-3]) & (here > p[:, 3:-1]) & (here >= p[:, :-4]) & (here > p[:, 4:]))
    notes = []
    for i in range(struck.shape[0]):
        frames = np.flatnonzero(peak[i])
        silent = sounding[i] < release
        silent = silent & np.append(silent[1:], True)
        for f, following in zip(frames, np.append(frames[1:], struck.shape[1])):
            around = p[i, f + 1:f + 4]
            start = (f + (around[2] - around[0]) / around.sum()) * HOP / SR  # between the frames
            quiet = np.flatnonzero(silent[f + 2:following])
            end = (f + 2 + quiet[0] if len(quiet) else following) * HOP / SR
            notes.append((float(max(0.0, start)), float(max(end, start + 0.04)), FIRST + i))
    return sorted(notes)


def velocities(notes: list, guitar: np.ndarray) -> list:
    """MIDI velocities 40-120 from how loud each note starts in the guitar track (mono audio at SR):
    100 at the level of the song's louder notes, 2 less for every dB under it."""
    power = 10 ** (spectrogram(guitar)[:FINE * SEMITONES] / 10)
    level = np.empty(len(notes))
    for k, (start, end, pitch) in enumerate(notes):
        a = min(power.shape[1] - 1, int(round((start + 0.02) * SR / HOP)))
        b = max(a + 2, int(round(min(end, start + 0.2) * SR / HOP)))
        rows = [(pitch + h - LOW) * FINE for h in (0, 12, 19, 24) if pitch + h < LOW + SEMITONES]
        level[k] = 10 * np.log10(sum(power[r - 1:r + 2, a:b].max() for r in rows) + 1e-10)
    loud = np.percentile(level, 90) if len(level) else 0.0
    return [int(v) for v in np.clip(100 + 2 * (level - loud), 40, 120)]


def hear_guitar(stems: dict, gated: str = None) -> list:
    """
    [(start, end, pitch, velocity)], in time order, of all the guitars of a song. `stems`: the paths
    of the tracks Demucs made of it; "guitar" is needed, without "piano" and "other" the notes that
    went there are lost, and all of them together are the mix. `gated`: the guitar track silenced
    where no guitar plays (stem_gate.py), notes there are left out.
    """
    def load(path):
        audio, sr = sf.read(path, always_2d=True, dtype="float32")
        return librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=SR)

    tracks = {name: load(path) for name, path in stems.items() if os.path.exists(path)}
    size = len(tracks["guitar"])
    tracks = {name: np.pad(y[:size], (0, max(0, size - len(y)))) for name, y in tracks.items()}
    band = sum(tracks[name] for name in ("guitar", "piano", "other") if name in tracks)
    struck, sounding = activations(tracks["guitar"], band, sum(tracks.values()))
    notes = find_notes(struck, sounding, THRESHOLD)
    if gated and os.path.exists(gated):
        heard = load(gated)
        notes = [n for n in notes if np.any(np.abs(heard[int((n[0] + 0.02) * SR):int((n[0] + 0.12) * SR)]) > 1e-7)]
    return [(*n, v) for n, v in zip(notes, velocities(notes, tracks["guitar"]))]


def write_midi(notes: list, path: str, part: str) -> str:
    """Writes `notes` [(start, end, pitch, velocity)] as the MIDI file of "guitar_lead" or "guitar_rhythm"."""
    midi = pretty_midi.PrettyMIDI()
    lead = part == "guitar_lead"
    guitar = pretty_midi.Instrument(program=29 if lead else 27, name="Lead Guitar" if lead else "Rhythm Guitar")
    guitar.notes = [pretty_midi.Note(velocity=v, pitch=p, start=s, end=e) for s, e, p, v in notes]
    midi.instruments.append(guitar)
    midi.write(path)
    return path
