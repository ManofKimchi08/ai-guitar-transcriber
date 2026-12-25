"""
The other half of what training/train_string_net.py learns the guitar from: guitars, bands and singers
kept apart, which it mixes itself, different every time, and takes apart as Demucs does real songs.

    python training/guitar_parts.py DATA_DIR [--count 700] [--processes 4]

DATA_DIR is that of make_guitar_mixes.py; it gets guitar_parts/<guitar|band|singer>/*.npz. A minute
and a half for a hundred on 4 CPU cores.

Demucs learned from records, and there it hears a guitar better than among make_guitar_mixes.py's
sampled instruments. Measured at the guitar's notes, its track is 1 dB weaker than guitar, piano and
other together in 17 pop songs, but 7 to 11 dB weaker in those mixes. A network that knows only them
trusts the guitar's track too little, and writes the piano's notes too: on records the piano is what
leaks into that track. `Parts.example` leaves both to chance, around what was measured.
"""

import argparse
import glob
import os
from multiprocessing import get_context

import numpy as np
from make_guitar_mixes import Guitars
from mixing import N, heard, level, room, widen

from src.string_net import FINE, GUITAR

KINDS = {"song": 46, "techs": 18, "guitarset": 16, "singer": 20}  # how many of each in a hundred
FPS = 50


def picture(y):
    """The spectrograms (middle and side, rows, frames) of (2, samples), at one level whatever they are."""
    size = level(y.mean(axis=0)) + level((y[0] - y[1]) / 2)
    return heard(GUITAR, {"guitar": 0.1 * y / size})[[0, 3]]


def make(job):
    """Writes one song's band and its guitars, or one guitarist, or one singer."""
    folder, index, kind = job
    global _guitars
    if _guitars is None:
        _guitars = Guitars(folder, "train")
    rng = np.random.default_rng([index, 2])
    found = {}
    if kind == "singer":
        y = room(_guitars.voice(rng), rng)
        if rng.random() < 0.5:
            behind = room(widen(_guitars.voice(rng), rng), rng)
            y = y / level(y.mean(axis=0)) + behind * 10 ** (rng.uniform(-14, -3) / 20)
        found["singer"] = dict(sounds=picture(y))
    elif kind == "song":
        song, window = _guitars.pick(rng, "Guitar")
        parts = _guitars.parts(rng, song, window, ("Guitar",), record=True)
        size = level(sum(parts.values()).mean(axis=0))
        silence = np.zeros((2, N), np.float32)
        parts = [0.1 * parts.get(name, silence) / size for name in ("piano", "other", "rhythm")]
        found["band"] = dict(sounds=np.stack([heard(GUITAR, {"guitar": y.astype(np.float32)})[[0, 3]] for y in parts]))
        for replayed in (False, True):
            guitars, notes = _guitars.slakh_guitars(song, window, rng, replayed, "wide")
            if len(notes) >= 4:
                y = sum(guitars)
                found["guitar", replayed] = dict(sounds=picture(room(y, rng) if rng.random() < 0.5 else y), notes=notes)
    else:
        y, notes = _guitars.recorded_guitar(rng, kind, "wide")
        if len(notes) >= 4:
            found["guitar"] = dict(sounds=picture(room(y, rng) if rng.random() < 0.5 else y), notes=notes)
    for name, arrays in found.items():
        name, second = (name, "") if isinstance(name, str) else (name[0], "ab"[name[1]])
        if "notes" in arrays:
            arrays["notes"] = np.array([n[:3] for n in arrays["notes"]], np.float32)
        np.savez_compressed(f"{folder}/guitar_parts/{name}/{index:05d}{second}.npz", **arrays)
    return 1


_guitars = None


# ---------------------------------------------------------------- mixed and taken apart while training
POWER = (10 ** (np.arange(256) / 20 - 10)).astype(np.float32)  # of what `heard` returns
POWER[0] = 0


def share(x):
    return 1 / (1 + np.exp(-x))


def gain(db):
    return 10 ** (db / 10)


def drift(rng, frames, size):
    """(rows, frames) of random numbers about `size` large that change over a second and most of an octave."""
    height = np.append(np.arange(GUITAR.tone_rows) / FINE, np.arange(GUITAR.semitones)) / GUITAR.semitones * 8.999
    knots = rng.normal(0, size, (10, frames // FPS + 2)).astype(np.float32)
    row, column = height.astype(int), np.arange(frames) / FPS + 0.99 * rng.random()
    part = (height - row)[:, None].astype(np.float32)
    knots = knots[row] * (1 - part) + knots[row + 1] * part
    left = np.minimum(column.astype(int), knots.shape[1] - 2)
    part = (column - left).astype(np.float32)
    return knots[:, left] * (1 - part) + knots[:, left + 1] * part


class Parts:
    """What `make` wrote. `targets(notes, frames)` makes the training targets of a guitar's notes."""

    def __init__(self, folder, targets):
        def load(name):
            return {os.path.basename(f)[:-4]: dict(np.load(f)) for f in sorted(glob.glob(f"{folder}/{name}/*.npz"))}

        self.guitars, self.bands, self.singers = (load(name) for name in ("guitar", "band", "singer"))
        for guitar in self.guitars.values():
            guitar["targets"] = targets(guitar["notes"], guitar["sounds"].shape[2])

    def __bool__(self):
        return bool(self.guitars and self.bands and self.singers)

    def example(self, rng, rows, frames):
        """
        (what the network is given, in dB (sounds, rows, frames), the guitars' targets), from a random
        place of one or two random guitars among a random band and singer. `rows`: which rows of the
        spectrograms to take, for another pitch, -1 for silence.
        """
        def pick(kind):
            return list(kind)[rng.integers(len(kind))]

        def cut(sounds, at, db):
            return POWER[sounds[:, :, at:at + frames][:, rows]] * gain(db) * (rows >= 0)[:, None]

        def leak(low, high):
            return gain(rng.uniform(low, high) + drift(rng, frames, 5))

        def given(mean, spread):  # the share of a sound that Demucs gives to one track
            return share(rng.normal(mean, spread) + drift(rng, frames, rng.uniform(0.4, 2.8)))

        first = pick(self.guitars)
        own = first[:5] in self.bands and rng.random() < 0.75  # its own song's band
        band = self.bands[first[:5] if own else pick(self.bands)]["sounds"]
        last = band.shape[3] - frames
        at = int(rng.integers(0, last))
        there = at if own else int(rng.integers(0, last))
        p, o, r = (cut(sounds, there, rng.uniform(*db)) * (rng.random() > without)
                   for sounds, db, without in zip(band, ((-12, 3), (-12, 1), (1, 9)), (0.12, 0.12, 0.04)))
        v = cut(self.singers[pick(self.singers)]["sounds"], int(rng.integers(0, last)), rng.uniform(2, 12))
        v = v * (rng.random() < 0.88)

        # Piano and others are given to the guitar's track; of what is left, to their own
        p_guitar, o_guitar, p_own, o_own = given(-1.7, 1.9), given(-2.5, 1.7), given(-1.8, 2.5), given(3.5, 1.5)
        mix = p + o + v + r
        track = p * p_guitar + o * o_guitar + v * leak(-40, -14) + r * leak(-42, -14)
        piano = p * (1 - p_guitar) * p_own + o * (1 - o_guitar) * (1 - o_own) + (v + r) * leak(-58, -22)
        other = p * (1 - p_guitar) * (1 - p_own) + o * (1 - o_guitar) * o_own + (v + r) * leak(-36, -12)
        vocals = v + r * leak(-45, -20)

        # A guitar, wide or in the middle as solos are; or a lead in the middle and another that is
        # wide; or none at all
        count = rng.choice(3, p=[0.07, 0.56, 0.37])
        wanted, loudness = [np.zeros_like(self.guitars[first]["targets"][..., :frames])], rng.uniform(-19, 0)
        for k in range(count):
            guitar = self.guitars[pick(self.guitars) if k else first]
            at = int(rng.integers(0, last)) if k else at
            g = cut(guitar["sounds"], at, loudness + (rng.uniform(-7, 5) if k else 0))
            middle = rng.random() < (0.35 if count == 1 else 0.1 if k else 1)
            g[1] = g[0] * gain(rng.uniform(-60, -16)) if middle else g[1] * gain(rng.uniform(-1, 6))
            mine = given(2.2, 1.8)
            to_piano, to_vocals = gain(rng.uniform(-45, -4)), gain(rng.uniform(-35, -3 if middle else -7))
            mix, track, lost = mix + g, track + g * mine, g * (1 - mine)
            piano, vocals = piano + lost * to_piano, vocals + lost * to_vocals
            other = other + lost * max(0, 1 - to_piano - to_vocals)
            wanted.append(guitar["targets"][..., at:at + frames])
        three = np.stack([track, track + piano + other, mix])
        power = np.concatenate([three[:, 0], three[:, 1], [piano[0], other[0], vocals[0]]])
        return 10 * np.log10(power + 1e-10), np.max(wanted, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("--count", type=int, default=700)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    for name in ("guitar", "band", "singer"):
        os.makedirs(f"{args.data}/guitar_parts/{name}", exist_ok=True)
    kinds = np.random.default_rng(2).choice(list(KINDS), size=args.count, p=np.array(list(KINDS.values())) / 100)
    with get_context("spawn").Pool(args.processes) as pool:
        for k, _ in enumerate(pool.imap_unordered(make, [(args.data, i, str(kind)) for i, kind in enumerate(kinds)])):
            if k % 50 == 49:
                print(k + 1, "of", args.count, flush=True)


if __name__ == "__main__":
    main()
