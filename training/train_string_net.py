"""
Trains src/guitar_net.npz or src/bass_net.npz, the networks src/string_net.py hears the notes of the
guitars and of the bass with. The app does not need this file; it is here so the networks can be
trained again, with more music.

    python training/train_string_net.py <guitar|bass> DATA_DIR OUT.npz [--steps 6000] [--start WEIGHTS.npz]

DATA_DIR/<guitar|bass>_mixes/<train|validation>/*.npz are the examples of make_guitar_mixes.py and
make_bass_mixes.py; half of what the guitar network learns from is mixed here, of guitar_parts.py's
guitars, bands and singers. 100 steps take 105 seconds on 4 CPU cores, for the guitar 150. Every 500
steps the notes found in the validation examples are scored (F: right pitch, start within 50 ms), and
the best weights so far are written to OUT.npz. learn_from_records.py then trains the guitar network
on with real songs.
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from mir_eval.transcription import match_notes
from mir_eval.util import midi_to_hz

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.beat_net import load_weights
from src.string_net import BASS, FINE, GUITAR, HOP, LOUD, SILENCE, SR, StringNetLayers, find_notes

CROP = 300                # 6 s per example
BATCH = 12
MOVE = 3                  # semitones an example may be transposed by, up or down
THRESHOLDS = (0.3, 0.35, 0.4, 0.45, 0.5)


def targets(notes, frames, instrument):
    """(2, pitches + 2 * MOVE, frames), 0-255: a string is struck (fading over two frames), a string sounds."""
    struck, sounds = np.zeros((2, instrument.pitches + 2 * MOVE, frames), np.float32)
    for start, end, pitch in notes:
        row, at = int(pitch) - instrument.first + MOVE, start * SR / HOP
        if 0 <= row < len(struck):
            a, b = max(0, int(at) - 1), min(frames, int(at) + 4)
            struck[row, a:b] = np.maximum(struck[row, a:b], (1 - np.abs(np.arange(a, b) - at) / 2).clip(0))
            first = max(0, round(at))
            sounds[row, first:max(first + 2, round(end * SR / HOP))] = 1
    return (np.stack([struck, sounds]) * 255).astype(np.uint8)


def moved(instrument, move):
    """Which rows of the spectrograms to take to hear a song `move` semitones away, -1 for silence."""
    tones, semitones = instrument.tone_rows, instrument.semitones
    tone, attack = np.arange(tones) + FINE * move, np.arange(semitones) + move
    return np.append(np.where((tone >= 0) & (tone < tones), tone, -1),
                     np.where((attack >= 0) & (attack < semitones), tones + attack, -1))


def save(net, path):
    """Writes the weights as src/beat_net.load_weights reads them, in half precision."""
    np.savez_compressed(path, **{k: v.numpy().astype(np.float16 if v.numel() > 64 else np.float32)
                                 for k, v in net.state_dict().items() if "num_batches" not in k})


class Examples:
    def __init__(self, paths, instrument, parts=None):
        self.instrument, self.parts = instrument, parts
        self.sounds, self.targets, self.notes, self.loud, self.kinds = [], [], [], [], []
        for path in paths:
            with np.load(path) as z:
                # The instrument as it was before the mix, where it was kept, is an example of its own
                self.sounds.append([z[k] for k in ("heard", "clean") if k in z.files])
                self.notes.append(z["notes"])
                self.kinds.append(str(z["kind"]))
            mix = self.sounds[-1][0][2]
            self.targets.append(targets(self.notes[-1], mix.shape[1], instrument))
            self.loud.append(float(np.percentile(mix[:instrument.tone_rows], LOUD)) / 2 - 100)

    def example(self, rng, rows):
        """(dB (sounds, rows, frames), how loud the song is, targets) of a random place of a random mix;
        `rows`: which rows of the spectrograms to take, -1 for silence."""
        i = rng.integers(len(self.sounds))
        clean = len(self.sounds[i]) == 2 and rng.random() < 0.3
        a = rng.integers(0, self.targets[i].shape[2] - CROP)
        x = self.sounds[i][clean][:, rows, a:a + CROP] * (rows >= 0)[:, None] / 2.0 - 100
        if clean:
            x += rng.uniform(-8, 0)
        if self.instrument.sides:  # a song in mono, or a narrower or wider one
            x[3:6] += -100 if rng.random() < 0.08 else rng.uniform(-6, 12)
        return x, self.loud[i], self.targets[i][..., a:a + CROP]

    def batch(self, rng):
        tones, semitones, pitches = self.instrument.tone_rows, self.instrument.semitones, self.instrument.pitches
        sounds = np.empty((BATCH, self.instrument.sounds, tones + semitones, CROP), np.float32)
        wanted = np.empty((BATCH, 2, pitches, CROP), np.float32)
        height = np.append(np.arange(tones) / FINE, np.arange(semitones))
        for k in range(BATCH):
            move = int(rng.integers(-MOVE, MOVE + 1))
            rows = moved(self.instrument, move)
            if self.parts and k % 2:
                x, y = self.parts.example(rng, rows, CROP)
                loud = max(SILENCE, np.percentile(x[2, :tones], LOUD))
            else:
                x, loud, y = self.example(rng, rows)
            # Another tone and level
            db = np.interp(height, np.linspace(0, semitones, 6), rng.uniform(-4, 4, 6)) + rng.uniform(-8, 6)
            sounds[k] = np.clip((x - loud + 70 + db[:, None]) / 70, 0, 1.4)
            wanted[k] = y[:, MOVE + move:MOVE + move + pitches] / 255
        return torch.from_numpy(sounds), torch.from_numpy(wanted)


def once(notes, apart=0.05):
    """Two guitars striking the same pitch together are one note."""
    out, last = [], {}
    for start, end, pitch in sorted(map(tuple, notes)):
        if pitch in last and start - last[pitch] < apart:
            continue
        last[pitch] = start
        out.append((start, end, pitch))
    return out


def score(net, examples):
    """(mean F over the kinds of examples, the threshold it is at, {kind: F}, notes heard where it does not play)"""
    counts, false = {}, []
    net.eval()
    for sounds, notes, loud, kind in zip(examples.sounds, examples.notes, examples.loud, examples.kinds):
        x = np.clip((sounds[0].astype(np.float32) / 2 - 100 - loud + 70) / 70, 0, 1.4)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            likely = net(torch.from_numpy(x)[None])
        struck, sounding = torch.sigmoid(likely[0].float()).numpy()
        true = once(notes)
        for t in THRESHOLDS:
            found = find_notes(struck, sounding, examples.instrument.first, t)
            if not true:
                false += [len(found)] * (t == 0.4)
                continue
            (a, p), (b, q) = ((np.array([(n[0], max(n[1], n[0] + 0.01)) for n in s]).reshape(-1, 2),
                               midi_to_hz(np.array([n[2] for n in s], float))) for s in (true, found))
            right = len(match_notes(a, p, b, q, offset_ratio=None)) if found else 0
            counts.setdefault(t, {}).setdefault(kind, []).append((2 * right, len(true) + len(found)))
    each = {t: {k: np.divide(*np.sum(v, axis=0)) for k, v in kinds.items()} for t, kinds in counts.items()}
    best = max(each, key=lambda t: np.mean(list(each[t].values())))
    return np.mean(list(each[best].values())), best, each[best], np.mean(false or [0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instrument", choices=("guitar", "bass"))
    parser.add_argument("data")
    parser.add_argument("out")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--start", help="weights (.npz) to train on from")
    args = parser.parse_args()
    instrument = {"guitar": GUITAR, "bass": BASS}[args.instrument]
    train, validation = (Examples(sorted(glob.glob(f"{args.data}/{args.instrument}_mixes/{split}/*.npz")), instrument)
                         for split in ("train", "validation"))
    if instrument is GUITAR:
        from guitar_parts import Parts
        train.parts = Parts(f"{args.data}/guitar_parts", lambda notes, frames: targets(notes, frames, GUITAR))
    print(len(train.sounds), "examples,", len(validation.sounds), "for validation",
          "and parts to mix" if train.parts else "", flush=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net, average = StringNetLayers(instrument, dropout=0.05), StringNetLayers(instrument)
    if args.start:
        load_weights(net, args.start)
    average.load_state_dict(net.state_dict())
    weights = [p for p in net.parameters() if p.ndim > 1]
    optimizer = torch.optim.AdamW([{"params": weights, "weight_decay": 0.02},
                                   {"params": [p for p in net.parameters() if p.ndim <= 1], "weight_decay": 0}],
                                  lr=3e-3, betas=(0.9, 0.98))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=args.steps, pct_start=0.1,
                                                   final_div_factor=100)
    losses, best, started = [], -1, time.time()
    for step in range(1, args.steps + 1):
        sounds, wanted = train.batch(rng)
        with torch.autocast("cpu", dtype=torch.bfloat16):  # (three times as fast where the CPU has AMX)
            likely = net(sounds)
        likely = likely.float()
        loss = (F.binary_cross_entropy_with_logits(likely[:, 0], wanted[:, 0], pos_weight=torch.tensor(2.0))
                + 0.4 * F.binary_cross_entropy_with_logits(likely[:, 1], wanted[:, 1]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        schedule.step()
        losses.append(loss.item())
        keep = min(0.998, step / (step + 9))
        with torch.no_grad():
            for a, b in zip(average.state_dict().values(), net.state_dict().values()):
                a.lerp_(b, 1 - keep) if a.dtype.is_floating_point else a.copy_(b)
        if step % 500 == 0 or step == args.steps:
            f, threshold, kinds, false = score(average, validation)
            kinds = ", ".join(f"{k} {v:.3f}" for k, v in kinds.items())
            print(f"{step}: loss {np.mean(losses[-500:]):.4f}, {time.time() - started:.0f} s, F {f:.3f} at {threshold} "
                  f"({kinds}), {false:.0f} notes where it does not play", flush=True)
            if f > best:
                best = f
                save(average, args.out)


if __name__ == "__main__":
    main()
