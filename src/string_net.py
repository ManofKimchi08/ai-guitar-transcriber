"""
String Network Module
Two small convolutional networks hear the notes of a band's guitars and of its bass in the tracks
Demucs separates from the mix. Demucs does not hand over clean instruments: others leak into their
tracks, and some of their notes end up in "other" and "piano". basic-pitch and TorchCREPE, which the
app went by before, were trained on clean recordings. These networks were trained on half-minute
mixes whose notes are known, after Demucs had taken them apart (500 for the bass, 1700 for the
guitars and as much music again that is mixed while training: training/make_bass_mixes.py,
make_guitar_mixes.py, guitar_parts.py, train_string_net.py), and they hear the other tracks as well.
The one for the guitars then learnt from 597 real songs, given away by their artists, in which it
had said itself which notes are there, and from the same songs with their guitars turned down
(training/learn_from_records.py; training/records.csv names them): 0.41 -> 0.42 on the pop songs below.

F of the notes (right pitch, start within 50 ms) on music they were not trained on, before -> now:
  guitars
  - half a minute each of 69 pop songs of the RWC Music Database, as they were recorded: 0.26 -> 0.42
    (start within 100 ms: 0.34 -> 0.45), better in 58 songs and worse in 4
  - EGSet12, 12 electric guitar solos, in a band 4 dB louder: 0.52 -> 0.73; without a band, but
    still taken through Demucs: 0.73 -> 0.83
  - GuitarSet's sixth player, acoustic guitar, in a band 4 dB louder: 0.53 -> 0.78
  - 24 songs of Slakh2100's test set as they are: 0.39 -> 0.61
  bass
  - half a minute each of 34 pop songs of the RWC Music Database: 0.44 -> 0.72
  - IDMT-SMT-Bass-Single-Track, 17 lines on electric basses, in a band 4 dB louder: 0.68 -> 0.84;
    without a band: 0.71 -> 0.92
  - FiloBass, 8 jazz standards on the double bass, in a band 4 dB louder: 0.62 -> 0.92
  - 24 songs of Slakh2100's test set as they are: 0.55 -> 0.89
"""

import functools
import os
from dataclasses import dataclass

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix, vstack

SR = 22050
HOP = 441                 # 50 frames a second
FFT = 8192
FINE = 3                  # rows a semitone where the tone is measured (one where the attack is)
STEPS = ((1, 1), (12, 1), (1, 2), (12, 4), (7, 1), (1, 8), (12, 2), (1, 16), (5, 1), (1, 1))
CHUNK, MARGIN = 1300, 100  # frames given to the network at a time, and what it hears around them
LOUD = 99.5               # percentile of the mix's spectrogram that levels are measured from
QUIETEST = 15.0           # dB a passage's own level may lie under the song's: silence is not turned up
SILENCE = -55.0           # (songs are at -30 to -15)


@dataclass(frozen=True)
class Instrument:
    """What one of the networks hears, and what it writes."""
    track: str            # the track Demucs makes of it
    others: tuple         # tracks that get some of its notes too
    first: int            # the pitches it writes, `first` to `last`
    last: int
    harmonics: tuple      # where the sound of a pitch is looked for, times its frequency
    low: int              # the spectrogram covers `semitones` from this pitch up
    semitones: int
    threshold: float      # how likely a string has to be struck for a note to be written
    sides: bool = False   # whether it also hears what is different left and right
    apart: tuple = ()     # tracks it hears by themselves as well

    @property
    def pitches(self) -> int:
        return self.last - self.first + 1

    @property
    def sounds(self) -> int:
        """How many spectrograms the network is given (`listen`)."""
        return (6 if self.sides else 3) + len(self.apart)

    @property
    def tone_rows(self) -> int:
        """The spectrogram's first rows, where the tone is measured; the rest are for the attack."""
        return FINE * self.semitones

    @property
    def weights(self) -> str:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{self.track}_net.npz")


# From the open low E to the 24th fret of the high E string. On records guitars are quiet, 14 dB under
# the mix, but wide: left and right differ in their track as much as they agree. And one in six notes
# that a network without the piano's track wrote was the piano's
GUITAR = Instrument("guitar", ("piano", "other"), 40, 88, (0.5, 1, 2, 3, 4, 5, 6, 7), 27, 98, 0.6,
                    sides=True, apart=("piano", "other", "vocals"))
# From the open B of a five-string bass to the 24th fret of the G string
BASS = Instrument("bass", ("guitar", "piano", "other"), 23, 67, (0.5, 1, 2, 3, 4, 5, 6, 8), 22, 92, 0.55)


@functools.lru_cache(maxsize=None)
def _kernels(low, semitones):
    t = (np.arange(FFT) - FFT / 2) / SR
    parts = []
    for cycles, longest, fine in ((34, 0.37, FINE), (10, 0.08, 1)):
        freqs = 440 * 2 ** ((low - 69 + np.arange(semitones * fine) / fine) / 12)
        kernel = np.zeros((len(freqs), FFT), np.complex64)
        for i, f in enumerate(freqs):
            length = min(longest, cycles / f)
            window = np.where(np.abs(t) < length / 2, 0.5 + 0.5 * np.cos(2 * np.pi * t / length), 0)
            kernel[i] = window / window.sum() * np.exp(2j * np.pi * f * t)
        spectrum = np.conj(np.fft.fft(kernel, axis=1))[:, :FFT // 2 + 1] / FFT * 2
        spectrum[np.abs(spectrum) < 0.01 * np.abs(spectrum).max(axis=1, keepdims=True)] = 0
        parts.append(csr_matrix(spectrum.astype(np.complex64)))
    return vstack(parts).tocsr()


def transform(y: np.ndarray, instrument: Instrument, hop: int = HOP) -> np.ndarray:
    """
    (rows, frames), complex: how much of each pitch sounds in mono audio at SR, and in what phase.
    The first rows, FINE a semitone, are measured over long windows (they tell neighbouring pitches
    apart), the last ones, one a semitone, over short windows (they tell when a string is struck).
    """
    kernels = _kernels(instrument.low, instrument.semitones)
    frames = 1 + len(y) // hop
    y = np.pad(np.asarray(y, np.float32), (FFT // 2, FFT))
    out = np.empty((kernels.shape[0], frames), np.complex64)
    for a in range(0, frames, 256):
        b = min(frames, a + 256)
        blocks = y[np.arange(FFT)[None] + hop * np.arange(a, b)[:, None]]
        out[:, a:b] = kernels @ np.fft.rfft(blocks, axis=1).astype(np.complex64).T
    return out


def spectrogram(y: np.ndarray, instrument: Instrument, hop: int = HOP) -> np.ndarray:
    """`transform` in dB, from -100 up."""
    z = transform(y, instrument, hop)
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


class StringNetLayers(nn.Module):
    """
    Spectrograms (batch, sounds, rows, frames) of what `listen` returns -> logits (batch, 2, pitches,
    frames): a string is struck, a string sounds.
    """

    def __init__(self, instrument, channels=48, steps=STEPS, dropout=0.0):
        super().__init__()
        n = instrument.sounds * len(instrument.harmonics)
        self.b0, self.b1 = nn.BatchNorm2d(n), nn.BatchNorm2d(n)
        self.tone = nn.Conv2d(n, channels, (FINE, 5), stride=(FINE, 1), padding=(0, 2))
        self.attack = nn.Conv2d(n, channels, (1, 5), padding=(0, 2))
        self.pitch = nn.Parameter(torch.zeros(1, channels, instrument.pitches, 1))
        self.blocks = nn.ModuleList([Listen(channels, p, t, dropout) for p, t in steps])
        self.g = nn.ModuleList([nn.Conv1d(2 * channels, channels, 1) for _ in range(len(steps) // 3)])
        self.n = nn.BatchNorm2d(channels)
        self.out = nn.Conv2d(channels, 2, 1)
        nn.init.constant_(self.out.bias, -3.0)
        # Where each pitch's harmonics are in the spectrogram: they become channels, so that the
        # same few weights hear every pitch
        octaves, up = np.log2(instrument.harmonics)[:, None], instrument.first - instrument.low
        tone = np.round(12 * FINE * octaves) + FINE * up - 1 + np.arange(FINE * instrument.pitches)
        attack = np.round(12 * octaves) + up + np.arange(instrument.pitches)
        self.tone_rows = np.clip(tone, 0, instrument.tone_rows - 1).astype(int)
        self.attack_rows = np.clip(attack, 0, instrument.semitones - 1).astype(int) + instrument.tone_rows

    def forward(self, x):
        h = (self.tone(self.b0(x[:, :, self.tone_rows].flatten(1, 2)))
             + self.attack(self.b1(x[:, :, self.attack_rows].flatten(1, 2))) + self.pitch)
        for i, block in enumerate(self.blocks):
            h = block(h)
            if i % 3 == 2:  # what all the pitches do at this moment
                h = h + self.g[i // 3](torch.cat([h.mean(2), h.amax(2)], 1))[:, :, None]
        return self.out(F.relu(self.n(h)))


@functools.lru_cache(maxsize=None)
def _network(instrument):
    from src.beat_net import load_weights
    return load_weights(StringNetLayers(instrument), instrument.weights).eval()


def listen(instrument: Instrument, tracks: dict) -> list:
    """
    The mono signals the network of an instrument is given of a song, from the tracks Demucs made of
    it, {name: (2, samples)}: the instrument's own track, that one with the other tracks its notes are
    in, and the whole mix. For the guitar then the difference of left and right of these three, and
    the tracks that are most easily taken for it.
    """
    own, silence = tracks[instrument.track], np.zeros_like(tracks[instrument.track])
    band = own + sum(tracks.get(name, silence) for name in instrument.others)
    three = own, band, sum(tracks.values())
    sides = [(y[0] - y[1]) / 2 for y in three] if instrument.sides else []
    return [y.mean(axis=0) for y in three] + sides + [tracks.get(k, silence).mean(axis=0) for k in instrument.apart]


def activations(instrument: Instrument, sounds: list) -> np.ndarray:
    """
    (2, pitches, frames): how likely each string is struck and sounds on each frame, from what
    `listen` returns, at SR.
    """
    net = _network(instrument)
    x = np.stack([spectrogram(y, instrument) for y in sounds])
    loud = x[2, :instrument.tone_rows]  # how loud the song is
    least = max(SILENCE, np.percentile(loud[:, ::4], LOUD) - QUIETEST)
    frames = x.shape[2]
    out = np.empty((2, instrument.pitches, frames), np.float32)
    for a in range(0, frames, CHUNK):
        b = min(frames, a + CHUNK)
        lo, hi = max(0, a - MARGIN), min(frames, b + MARGIN)
        level = max(least, np.percentile(loud[:, lo:hi], LOUD))
        part = np.clip((x[None, :, :, lo:hi] - level + 70) / 70, 0, 1.4)
        with torch.no_grad():
            likely = torch.sigmoid(net(torch.from_numpy(part.astype(np.float32))))[0].numpy()
        out[:, :, a:b] = likely[:, :, a - lo:b - lo]
    return out


def find_notes(struck: np.ndarray, sounding: np.ndarray, first: int, threshold: float, release: float = 0.35) -> list:
    """
    [(start, end, pitch)] in seconds, in time order, from how likely each pitch, from `first` up, is
    struck and is sounding on each frame ((pitches, frames) each): a note starts at every peak of the
    one above `threshold` and lasts until the other falls under `release` for two frames or the
    string is struck again.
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
            notes.append((float(max(0.0, start)), float(max(end, start + 0.04)), first + i))
    return sorted(notes)


def one_at_a_time(notes: list, struck: np.ndarray, first: int, apart: float = 0.05) -> list:
    """`notes` of find_notes as a single line: of those that start within `apart` seconds of each other
    the likeliest one, and each until the next one starts."""
    line = []
    for start, end, pitch in notes:
        f = int(round(start * SR / HOP))
        sure = struck[pitch - first, max(0, f - 1):f + 2].max()
        if line and start - line[-1][0] < apart:
            if sure <= line[-1][3]:
                continue
            line.pop()
        line.append((start, end, pitch, sure))
    starts = [n[0] for n in line[1:]] + [np.inf]
    return [(start, min(end, following), pitch) for (start, end, pitch, _), following in zip(line, starts)]


def velocities(notes: list, track: np.ndarray, instrument: Instrument) -> list:
    """MIDI velocities 40-120 from how loud each note starts in the instrument's track (mono audio at
    SR): 100 at the level of the song's louder notes, 2 less for every dB under it."""
    power = 10 ** (spectrogram(track, instrument)[:instrument.tone_rows] / 10)
    level = np.empty(len(notes))
    for k, (start, end, pitch) in enumerate(notes):
        a = min(power.shape[1] - 1, int(round((start + 0.02) * SR / HOP)))
        b = max(a + 2, int(round(min(end, start + 0.2) * SR / HOP)))
        rows = [(pitch + h - instrument.low) * FINE for h in (0, 12, 19, 24)]
        level[k] = 10 * np.log10(sum(power[r - 1:r + 2, a:b].max() for r in rows if r < len(power)) + 1e-10)
    loud = np.percentile(level, 90) if len(level) else 0.0
    return [int(v) for v in np.clip(100 + 2 * (level - loud), 40, 120)]


def hear_notes(instrument: Instrument, stems: dict, gated: str = None) -> list:
    """
    [(start, end, pitch, velocity)], in time order, of all the guitars of a song or of its bass.
    `stems`: the paths of the tracks Demucs made of it; the instrument's own is needed, without the
    others the notes that went there are lost, and all of them together are the mix. `gated`: the
    instrument's track silenced where it does not play (stem_gate.py), notes there are left out.
    """
    def load(path):
        audio, sr = sf.read(path, always_2d=True, dtype="float32")
        return librosa.resample(audio.T[[0, -1]], orig_sr=sr, target_sr=SR)

    tracks = {name: load(path) for name, path in stems.items() if os.path.exists(path)}
    size = tracks[instrument.track].shape[1]
    tracks = {name: np.pad(y[:, :size], ((0, 0), (0, max(0, size - y.shape[1])))) for name, y in tracks.items()}
    sounds = listen(instrument, tracks)
    struck, sounding = activations(instrument, sounds)
    notes = find_notes(struck, sounding, instrument.first, instrument.threshold)
    if instrument is BASS:
        notes = one_at_a_time(notes, struck, BASS.first)
    if gated and os.path.exists(gated):
        heard = load(gated).mean(axis=0)
        notes = [n for n in notes if np.any(np.abs(heard[int((n[0] + 0.02) * SR):int((n[0] + 0.12) * SR)]) > 1e-7)]
    return [(*n, v) for n, v in zip(notes, velocities(notes, sounds[0], instrument))]


MIDI_PARTS = {"guitar_lead": (29, "Lead Guitar"), "guitar_rhythm": (27, "Rhythm Guitar"), "bass": (33, "Electric Bass")}


def write_midi(notes: list, path: str, part: str) -> str:
    """Writes `notes` [(start, end, pitch, velocity)] as the MIDI file of one of MIDI_PARTS."""
    midi = pretty_midi.PrettyMIDI()
    program, name = MIDI_PARTS[part]
    track = pretty_midi.Instrument(program=program, name=name)
    track.notes = [pretty_midi.Note(velocity=v, pitch=p, start=s, end=e) for s, e, p, v in notes]
    midi.instruments.append(track)
    midi.write(path)
    return path
