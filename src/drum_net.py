"""
Drum Network Module
A small convolutional network (400,000 weights, 0.8 MB in drum_net.npz) hears which drums are
struck when. It tells apart what the frequency-band rules in drum_transcriber.py cannot:
soft snare strokes from the hats around them, a ride from a hat, and toms.

Trained from scratch for this project (training/train_drum_net.py) on STAR Drums (drum stems
of real songs, synthesized again from their transcriptions), E-GMD (drummers on electronic
kits) and drummers' performances played on sampled acoustic kits, partly after mixing them with
music and separating them again with Demucs. Hits (F, within 50 ms) on the 23 band recordings
of MDB-Drums, kept out of training and tuning, against the rules, on the recorded drum track
and on the one Demucs separates from the mix:
                          recorded drums     separated by Demucs
  all hits                0.71 -> 0.89       0.64 -> 0.85
  kick                    0.95 -> 0.96       0.88 -> 0.91
  snare                   0.64 -> 0.85       0.55 -> 0.80
  hi-hat                  0.78 -> 0.91       0.69 -> 0.87
  crash or ride           0.31 -> 0.84       0.31 -> 0.81
  toms (90 strokes)       none -> 0.74       none -> 0.55
Its weak points are crashes (F 0.56 there, 0.45 for the three drummers of ENST-Drums playing to
music), taken for rides and the other way round, mostly the same way through a whole song, and
toms (0.46 for those drummers), which Demucs thins out.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.beat_net import Residual

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drum_net.npz")
SR = 44100
HOP = 441                 # 100 frames a second
MELS = 84
# What the network answers for every frame. "open" says that a hat struck there is an open
# one; "high_tom" and "low_tom" the same of a tom (neither: a middle one).
OUTPUTS = ("kick", "snare", "hat", "open", "tom", "high_tom", "low_tom", "crash", "ride")
THRESHOLDS = {"kick": 0.55, "snare": 0.6, "hat": 0.55, "open": 0.7, "tom": 0.7, "crash": 0.5, "ride": 0.65}
MIN_GAP = 3               # frames between two hits of one drum

_net = None


class DrumNetLayers(nn.Module):
    """Mel spectrogram (batch, MELS, frames) -> logits (batch, len(OUTPUTS), frames)."""

    def __init__(self, channels=64, dilations=(1, 2, 4, 8, 16, 32, 64, 1), dropout=0.0):
        super().__init__()
        self.bn = nn.BatchNorm1d(MELS)
        front = [nn.Conv2d(1, 16, (5, 3), stride=(2, 1), padding=(2, 1)), nn.BatchNorm2d(16), nn.ELU(), nn.Identity(),
                 nn.Dropout2d(dropout)]
        for a, b, pool in ((16, 32, 3), (32, 48, 2)):
            front += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ELU(), nn.MaxPool2d((pool, 1)),
                      nn.Dropout2d(dropout)]
        self.f = nn.Sequential(*front)
        self.p = nn.Conv1d(48 * 7, channels, 1)
        self.t = nn.Sequential(*[Residual(channels, d, dropout) for d in dilations])
        self.h = nn.Sequential(nn.BatchNorm1d(channels), nn.ELU(), nn.Conv1d(channels, len(OUTPUTS), 1))

    def forward(self, x):
        return self.h(self.t(self.p(self.f(self.bn(x)[:, None]).flatten(1, 2))))


def spectrogram(y: np.ndarray) -> np.ndarray:
    """The network's input from mono audio at SR."""
    import librosa
    y = y / (np.abs(y).max() + 1e-6)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=HOP, n_mels=MELS, fmin=30, fmax=17000,
                                         power=1.0)
    return np.log1p(1000 * mel / 32).astype(np.float32)


def activations(y: np.ndarray) -> np.ndarray:
    """(len(OUTPUTS), frames): how likely each drum is struck on each frame of `y` (mono, at SR)."""
    from src.beat_net import load_weights
    global _net
    if _net is None:
        _net = load_weights(DrumNetLayers(), WEIGHTS).eval()
    with torch.no_grad():
        return torch.sigmoid(_net(torch.from_numpy(spectrogram(y))[None]))[0].numpy()


def pick_hits(likely: np.ndarray, threshold: float) -> tuple:
    """(frames, exact positions between frames) of the peaks above `threshold`."""
    around = likely.copy()
    for k in range(1, MIN_GAP):
        around[k:] = np.maximum(around[k:], likely[:-k])
        around[:-k] = np.maximum(around[:-k], likely[k:])
    frames = np.where((likely >= around) & (likely > threshold))[0]
    frames = frames[(frames > 0) & (frames < len(likely) - 1)]
    if len(frames) == 0:
        return frames, np.zeros(0)
    frames = frames[np.concatenate([[True], np.diff(frames) >= MIN_GAP])]
    a, b, c = likely[frames - 1], likely[frames], likely[frames + 1]
    return frames, frames + np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-6), -0.5, 0.5)


def find_hits(y: np.ndarray) -> list:
    """[(time in seconds, kind)], kind one of kick, snare, closed_hat, open_hat, high_tom, mid_tom,
    low_tom, crash and ride, in time order, from mono audio at SR."""
    act = dict(zip(OUTPUTS, activations(y)))

    def nearby(name, frame):
        return act[name][max(0, frame - 2):frame + 3].max()

    hits = []
    for drum in ("kick", "snare", "hat", "tom", "crash", "ride"):
        for frame, position in zip(*pick_hits(act[drum], THRESHOLDS[drum])):
            kind = drum
            if drum == "hat":
                kind = "open_hat" if nearby("open", frame) > THRESHOLDS["open"] else "closed_hat"
            elif drum == "tom":
                high, low = nearby("high_tom", frame), nearby("low_tom", frame)
                kind = "mid_tom" if max(high, low) < 0.5 else "high_tom" if high >= low else "low_tom"
            hits.append((position * HOP / SR, kind))
    return sorted(hits)
