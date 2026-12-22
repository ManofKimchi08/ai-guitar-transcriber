"""
Beat Network Module
A small convolutional network (270,000 weights, 0.5 MB in beat_net.npz) hears where the
beats and the bars' first beats fall, and a dynamic-programming search then finds the
steady run of beats, in bars of 3 or 4, that explains the whole song best.

Trained from scratch for this project (training/train_beat_net.py) on Ballroom, GuitarSet,
half of BabySlakh with remixes of its stems, and GTZAN's real records. On songs kept out of
the training, beats (F) and first beats of the bar (F), against the rules of v1.5.1:
  GTZAN, 199 excerpts of records in ten genres   0.747 -> 0.865    0.411 -> 0.634
  MDB-Drums, 23 band recordings                  0.847 -> 0.943    0.445 -> 0.675
  Ballroom, 138 dance excerpts                   0.763 -> 0.930    0.500 -> 0.806
  GuitarSet, 20 recordings of a guitar alone     0.434 -> 0.672    0.250 -> 0.541
  BabySlakh, 10 band mixes                       0.795 -> 0.773    0.715 -> 0.736 (within chance)
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "beat_net.npz")
SR = 22050
HOP = 220
MELS = 64
FPS = SR / (2 * HOP)      # the network works on pairs of spectrogram frames, ~50 a second
MIN_BPM, MAX_BPM = 48, 230
# Search costs, set on 100 excerpts of GTZAN used for nothing else
TEMPO_CHANGE_COST = 60.0  # per beat, times |log(interval / previous interval)|
TEMPO_PRIOR_COST = 4.0    # per second, times (octaves from TEMPO_CENTER)^2: without it the
TEMPO_CENTER = 130.0      # search took twice or half the tempo of clear 110 BPM songs
LEVEL_JUMP_TOLERANCE = 0.08  # how near 1.5, 2 or 3 times the tempo counts as a changed level

_net = None


class Residual(nn.Module):
    """A dilated convolution with a gate, added to its input."""

    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.n = nn.BatchNorm1d(channels)
        self.c = nn.Conv1d(channels, 2 * channels, 5, padding=2 * dilation, dilation=dilation)
        self.o = nn.Conv1d(channels, channels, 1)
        self.d = nn.Dropout1d(dropout)

    def forward(self, x):
        return x + self.d(self.o(F.glu(self.c(self.n(x)), dim=1)))


class BeatNetLayers(nn.Module):
    """Mel spectrogram (batch, MELS, frames) -> beat and downbeat logits (batch, 2, frames)."""

    def __init__(self, channels=48, layers=10, dropout=0.0):
        super().__init__()
        self.bn = nn.BatchNorm1d(MELS)
        front = []
        for a, b, pool in ((1, 16, 4), (16, 24, 4), (24, 32, 2)):
            front += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ELU(), nn.MaxPool2d((pool, 1)),
                      nn.Dropout2d(dropout)]
        self.f = nn.Sequential(*front)
        self.p = nn.Conv1d(64, channels, 1)
        # Dilations 1..512: the last layer hears about 40 s either side
        self.t = nn.Sequential(*[Residual(channels, 2 ** i, dropout) for i in range(layers)])
        self.h = nn.Sequential(nn.BatchNorm1d(channels), nn.ELU(), nn.Conv1d(channels, 2, 1))

    def forward(self, x):
        return self.h(self.t(self.p(self.f(self.bn(x)[:, None]).flatten(1, 2))))


def load_weights(net: BeatNetLayers, path: str = WEIGHTS) -> BeatNetLayers:
    with np.load(path) as data:
        weights = {k: torch.from_numpy(data[k].astype(np.float32)) for k in data.files}
    missing, unexpected = net.load_state_dict(weights, strict=False)
    if unexpected or any("num_batches" not in k for k in missing):
        raise ValueError(f"{path} does not fit the network")
    return net


def activations(y: np.ndarray) -> np.ndarray:
    """(2, frames) at FPS: how likely each moment of `y` (mono, at SR) is a beat / a bar's first beat."""
    import librosa
    global _net
    if _net is None:
        _net = load_weights(BeatNetLayers()).eval()
    y = y / (np.abs(y).max() + 1e-6)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=MELS, fmin=30, fmax=10000,
                                         power=1.0)
    x = torch.from_numpy(np.log1p(1000 * mel / 32).astype(np.float32))[None]
    with torch.no_grad():
        return torch.sigmoid(_net(F.avg_pool1d(x, 2)))[0].numpy()


def _best_paths(beat, down, rest, shortest, longest, tempo_cost, meter):
    """
    score[t, b, i]: the best run of beats that ends on frame t, on beat b of the bar, after
    an interval of shortest + i frames; back[t, b, i]: the index of the interval before it.
    """
    frames, n = len(beat), longest - shortest + 1
    score = np.full((frames, meter, n), -1e18, np.float32)
    back = np.full((frames, meter, n), -1, np.int16)
    for t in range(frames):
        for b in range(meter):
            here = down[t] if b == 0 else beat[t]
            for i in range(n):
                start = t - shortest - i
                if start < 0:
                    if t < longest:
                        score[t, b, i] = here + rest[t]  # the first beat
                    continue
                before = b - 1 if b else meter - 1
                best, which = -1e18, -1
                for j in range(max(0, i - 6), min(n, i + 7)):
                    s = score[start, before, j] - TEMPO_CHANGE_COST * abs(np.log((shortest + i) / (shortest + j)))
                    if s > best:
                        best, which = s, j
                score[t, b, i] = best + here + rest[t] - rest[start + 1] - tempo_cost[i]
                back[t, b, i] = which
    return score, back


_compiled = None


def _search(act: np.ndarray, meters, slowest: float, fastest: float, center: float):
    """(score, beat frames, places in the bar, beats per bar) of the best run between two tempos, or None."""
    global _compiled
    if _compiled is None:
        import numba  # comes with librosa
        _compiled = numba.njit(fastmath=True)(_best_paths)
    shortest, longest = int(60 * FPS / fastest), int(np.ceil(60 * FPS / slowest))
    frames = act.shape[1]
    if frames <= 2 * longest:
        return None
    tiny = 1e-4
    p_beat = np.clip(act[0], tiny, 1 - tiny)
    p_down = np.clip(np.minimum(act[1], act[0]), tiny, 1 - tiny)
    beat = np.log(np.clip(p_beat - p_down, tiny, 1)).astype(np.float32)
    down = np.log(p_down).astype(np.float32)
    rest = np.concatenate([[0.0], np.cumsum(np.log(1 - p_beat))]).astype(np.float32)
    seconds = np.arange(shortest, longest + 1) / FPS
    tempo_cost = (TEMPO_PRIOR_COST * seconds * np.log2(60 / seconds / center) ** 2).astype(np.float32)

    best = None
    for meter in meters:
        score, back = _compiled(beat, down, rest, shortest, longest, tempo_cost, meter)
        # The last beat falls within the last `longest` frames
        end = score[frames - longest:] + (rest[frames] - rest[np.arange(frames - longest, frames) + 1])[:, None, None]
        t, b, i = np.unravel_index(int(np.argmax(end)), end.shape)
        total = float(end[t, b, i])
        if best is not None and total <= best[0]:
            continue
        t, path = t + frames - longest, []
        while t >= 0:
            path.append((t, b))
            previous = back[t, b, i]
            if previous < 0:
                break
            t, b, i = t - shortest - i, (b - 1) % meter, previous
        path = np.array(path[::-1])
        best = (total, path[:, 0], path[:, 1], meter)
    return best


def decode(act: np.ndarray, meters=(3, 4), bpm: float = None):
    """
    The run of beats that explains the activations best: (beat frames, each beat's place in
    its bar from 0, beats per bar), or None when the recording is too short for one.
    With `bpm`, only tempos within 8% of it are considered.
    """
    if bpm:
        best = _search(act, meters, bpm / 1.08, bpm * 1.08, bpm)
        return best and best[1:]
    best = _search(act, meters, MIN_BPM, MAX_BPM, TEMPO_CENTER)
    if best is None:
        return None
    if len(best[1]) > 24:
        # A song that goes from 64 to 128 BPM has not sped up, the search has changed its
        # mind about what a beat is (1 of 20 full-length songs): hold it to one of the two
        tempo = 60 * FPS / np.convolve(np.diff(best[1]), np.ones(8) / 8, mode="valid")
        slow, fast = float(tempo.min()), float(tempo.max())
        if any(abs(fast / slow / ratio - 1) < LEVEL_JUMP_TOLERANCE for ratio in (1.5, 2.0, 3.0)):
            steady = [_search(act, meters, t / 1.2, t * 1.2, TEMPO_CENTER) for t in (slow, fast)]
            steady = [s for s in steady if s is not None]
            if steady:
                best = max(steady, key=lambda s: s[0])
    return best[1:]


def track_beats(y: np.ndarray, bpm: float = None, meters=(3, 4)):
    """
    (beat times in seconds, index of the first downbeat, beats per bar), or None without a
    clear run of beats. `bpm` and `meters` hold the search to a tempo and bars the user gave.
    """
    act = activations(y)
    decoded = decode(act, meters, bpm)
    if decoded is None or len(decoded[0]) < 8:
        return None
    frames, places, meter = decoded
    # Between frames: the peak of a parabola through the activation around each beat
    inner = np.clip(frames, 1, act.shape[1] - 2)
    a, b, c = act[0][inner - 1], act[0][inner], act[0][inner + 1]
    curve = a - 2 * b + c
    shift = np.where(curve < -1e-6, 0.5 * (a - c) / np.where(curve < -1e-6, curve, 1.0), 0.0)
    times = (frames + np.clip(shift, -0.5, 0.5)) / FPS
    return times, int(np.argmax(places == 0)), int(meter)
