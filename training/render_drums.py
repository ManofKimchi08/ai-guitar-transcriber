"""
Plays drummers' performances on acoustic kits, for training/train_drum_net.py:

    python training/render_drums.py DATA_DIR [--count 700]

DATA_DIR needs two folders, both CC BY 4.0:
    hits/<kit>/<piece>-<0..9>.wav   StemGMD_single_hits.zip of zenodo.org/records/7882857: nine
                                    pieces of ten kits, each struck at ten velocities
    groove/                         the MIDI of the Groove MIDI Dataset (groove-v1.0.0-midionly.zip,
                                    magenta.tensorflow.org/datasets/groove)

Each of the 40 s performances it writes to DATA_DIR/rendered gets a kit of its own: pieces of
several kits, tuned, damped and balanced at random, some kicks and snares ringing the way
toms do, in a random room. Toms and crashes, rare elsewhere, are picked more often.
"""

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import fftconvolve

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from train_drum_net import MIDI, SR

SECONDS = 40
# What is struck: (piece in hits/, semitones, dB, name of the drums in train_drum_net.py's terms)
PIECES = {"kick": ("kick", 0, 0), "snare": ("snare", 0, 0), "hat": ("hihat_closed", 0, 0), "pedal": ("hihat_closed", 0, -5),
          "open": ("hihat_open", 0, 0), "high_tom": ("hi_tom", 0, 1), "mid_tom": ("mid_tom", 0, 1),
          "low_tom": ("low_tom", 0, 1), "crash": ("crash_left", 0, 0), "crash2": ("crash_left", 2.5, 0),
          "splash": ("crash_left", 6, -2), "ride": ("ride", 0, 0), "bell": ("ride", 1, 2)}
STRUCK = {35: "kick", 36: "kick", 38: "snare", 40: "snare", 22: "hat", 42: "hat", 44: "pedal", 26: "open", 46: "open",
          48: "high_tom", 50: "high_tom", 45: "mid_tom", 47: "mid_tom", 41: "low_tom", 43: "low_tom", 58: "low_tom",
          49: "crash", 52: "crash2", 57: "crash2", 55: "splash", 51: "ride", 59: "ride", 53: "bell"}
DRUMS = {piece: MIDI[pitch] for pitch, piece in STRUCK.items()}
LONGEST = {"kick": 0.8, "snare": 1, "hihat_closed": 0.6, "hihat_open": 2.5, "hi_tom": 2, "mid_tom": 2, "low_tom": 2.5,
           "crash_left": 5, "ride": 5}  # seconds
HATS = ("hat", "open", "pedal")
WORTH = {"tom": 1.5, "crash": 2, "ride": 0.6}

_hits = {}


def load_hits(folder):
    for kit in sorted(os.listdir(folder)):
        for piece, longest in LONGEST.items():
            layers = []
            for level in range(10):
                y, _ = sf.read(f"{folder}/{kit}/{piece}-{level}.wav", dtype="float32")
                y = y.mean(axis=1)
                loud = np.abs(y)
                attack = int(np.argmax(loud > 0.15 * loud[:SR // 5].max()))
                y = y[max(0, attack - 40):][:int(longest * SR)].copy()
                fade = len(y) // 10
                y[-fade:] *= np.linspace(1, 0, fade)
                layers.append(y)
            _hits[kit, piece] = layers


def performances(folder):
    with open(f"{folder}/info.csv") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train" and float(row["duration"]) >= 12:
                midi = pretty_midi.PrettyMIDI(f"{folder}/{row['midi_filename']}")
                yield sorted((n.start, STRUCK[n.pitch], n.velocity) for i in midi.instruments for n in i.notes
                             if n.pitch in STRUCK)


def worth(strokes):
    return sum(WORTH.get(DRUMS[piece][0], 0) for _, piece, velocity in strokes if velocity > 25)


def vary(strokes, rng):
    """Another tempo and, at times, the hats played on the ride or the crash, or the ride on the hats."""
    pace, change = rng.uniform(0.85, 1.18), rng.random()
    if change < 0.22:
        moved = {"hat": "ride", "open": "ride"}
    elif change < 0.30:
        moved = {"hat": "crash", "open": "crash", "ride": "crash"}
        strokes = [s for s in strokes if s[1] not in moved or s[2] >= 45]
    elif change < 0.36:
        moved = {"ride": "hat"}
    else:
        moved = {}
    last, out = {}, []
    for time, piece, velocity in strokes:
        piece = moved.get(piece, piece)
        if time * pace - last.get(piece, -9) >= 0.025:
            last[piece] = time * pace
            out.append((time * pace, piece, velocity))
    return out


def stretch(strokes, rng):
    starts = np.arange(0, max(1, strokes[-1][0] - SECONDS * 0.6), 5.0)
    share = np.array([worth([s for s in strokes if a <= s[0] < a + SECONDS]) for a in starts]) + 0.1
    a = starts[rng.choice(len(starts), p=share ** 1.5 / (share ** 1.5).sum())]
    return [(t - a + 0.05, piece, velocity) for t, piece, velocity in strokes if a <= t < a + SECONDS]


def make_kit(rng):
    """{piece: (its ten samples, speed, gain, decay in seconds, (Hz, decay, level) of a ringing body or None)}"""
    names = sorted({kit for kit, _ in _hits})
    base, kit = names[rng.integers(len(names))], {}
    for piece, (sample, semitones, db) in PIECES.items():
        source = base if rng.random() < 0.65 else names[rng.integers(len(names))]
        solid = sample in ("kick", "snare")
        tuning = semitones + rng.normal(0, 3.2 if solid else 2)
        decay = 9.0
        if solid and rng.random() < 0.35:
            decay = np.exp(rng.uniform(np.log(0.08), np.log(0.5)))
        elif not solid and sample != "hihat_closed":
            decay = np.exp(rng.uniform(np.log(0.25), np.log(4)))
        body = None
        if solid and rng.random() < 0.3:  # a kick without a pillow, a snare without its wires
            body = ((rng.uniform(45, 95), rng.uniform(0.08, 0.35), rng.uniform(0.1, 0.6)) if sample == "kick" else
                    (rng.uniform(160, 300), rng.uniform(0.05, 0.25), rng.uniform(0.1, 0.5)))
        kit[piece] = (_hits[source, sample], 2 ** (tuning / 12), 10 ** ((db + rng.normal(0, 3)) / 20), decay, body)
    return kit


def play(strokes, rng):
    kit = make_kit(rng)
    n = int((strokes[-1][0] + 2) * SR)
    out, ringing = np.zeros(n + 8 * SR, np.float32), {}
    for time, piece, velocity in strokes:
        layers, speed, gain, decay, body = kit[piece]
        layer = int(np.clip(round((velocity - 30) / 97 * 9 + rng.normal(0, 0.4)), 0, 9))
        y = layers[layer]
        y = np.interp(np.arange(0, len(y) - 1, speed * (1 + rng.normal(0, 0.003))), np.arange(len(y)), y)
        seconds = np.arange(len(y)) / SR
        if body:
            y = y + body[2] * np.abs(y).max() * np.sin(2 * np.pi * body[0] * seconds) * np.exp(-seconds / body[1])
        y = (y * np.exp(-seconds / decay) * gain * min(1, velocity / 30) ** 1.5).astype(np.float32)
        start, plate = int(time * SR), "hat" if piece in HATS else piece
        if plate in ringing and (ringing[plate][2] == "open" or piece in ("crash", "crash2")):
            began, old, _ = ringing[plate]  # a new stroke stops an open hat, and half stops a crash
            tail = old[start - began:]
            stop = 1.0 if plate == "hat" else 0.5
            out[start:start + len(tail)] -= tail * stop * np.minimum(1, np.arange(len(tail)) / (0.03 * SR)).astype(np.float32)
        out[start:start + len(y)] += y
        ringing[plate] = (start, y, piece)
    y = out[:n]
    if rng.random() < 0.7:  # a room
        m = int(np.exp(rng.uniform(np.log(0.12), np.log(0.9))) * SR)
        dull = np.exp(-2 * np.pi * rng.uniform(2500, 12000) / SR)
        room = np.convolve(rng.normal(size=m) * np.exp(-6.9 * np.arange(m) / m), (1 - dull) * dull ** np.arange(60))[:m]
        y = y + 10 ** (rng.uniform(-24, -5) / 20) * fftconvolve(y, room / np.sqrt((room ** 2).sum()))[:n]
    y = y / (np.abs(y).max() + 1e-6)
    if rng.random() < 0.4:
        drive = rng.uniform(1, 4)
        y = np.tanh(drive * y) / np.tanh(drive)
    return 0.95 * y


def render(job):
    number, strokes, folder = job
    rng = np.random.default_rng([7, number])
    strokes = stretch(vary(strokes, rng), rng)
    sf.write(f"{folder}/{number:04d}.flac", play(strokes, rng), SR)
    with open(f"{folder}/{number:04d}.json", "w") as f:
        json.dump({"hits": [(time, DRUMS[piece], velocity) for time, piece, velocity in strokes]}, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("--count", type=int, default=700)
    args = parser.parse_args()
    songs = list(performances(f"{args.data}/groove"))
    share = np.array([worth(s) / (s[-1][0] + 5) + 0.3 for s in songs])
    chosen = np.random.default_rng(1).choice(len(songs), args.count, p=share / share.sum())
    os.makedirs(f"{args.data}/rendered", exist_ok=True)
    with Pool(initializer=load_hits, initargs=(f"{args.data}/hits",)) as pool:
        pool.map(render, [(i, songs[j], f"{args.data}/rendered") for i, j in enumerate(chosen)], chunksize=4)
    print(args.count, "performances")


if __name__ == "__main__":
    main()
