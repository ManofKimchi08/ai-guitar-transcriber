"""
Trains src/guitar_net.npz or src/bass_net.npz, the networks src/string_net.py hears the notes of the
guitars and of the bass with. The app does not need this file; it is here so the networks can be
trained again, with more music.

    python training/train_string_net.py <guitar|bass> DATA_DIR OUT.npz [--steps 6000] [--start WEIGHTS.npz]

DATA_DIR/<guitar|bass>_mixes/<train|validation>/*.npz are the examples of make_guitar_mixes.py and
make_bass_mixes.py. 100 steps take 105 seconds on 4 CPU cores. Every 500 steps the notes found in the
validation examples are scored (F: right pitch, start within 50 ms), and the best weights so far are
written to OUT.npz.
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
from src.string_net import BASS, FINE, GUITAR, HOP, LOUD, SR, StringNetLayers, find_notes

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


class Examples:
    def __init__(self, paths, instrument):
        self.instrument = instrument
        self.sounds, self.targets, self.notes, self.loud, self.kinds = [], [], [], [], []
        for path in paths:
            with np.load(path) as z:
                kinds = [("track", "band", "mix")] + ([("clean",) * 3] if "clean" in z.files else [])
                # The instrument as it was before the mix, where it was kept, is an example of its own
                self.sounds.append([np.stack([z[k] for k in pair]) for pair in kinds])
                self.notes.append(z["notes"])
                self.targets.append(targets(z["notes"], z["mix"].shape[1], instrument))
                self.loud.append(float(np.percentile(z["mix"][:instrument.tone_rows], LOUD)))
                self.kinds.append(str(z["kind"]))

    def batch(self, rng):
        rows, semitones, pitches = self.instrument.tone_rows, self.instrument.semitones, self.instrument.pitches
        sounds = np.empty((BATCH, 3, rows + semitones, CROP), np.float32)
        wanted = np.empty((BATCH, 2, pitches, CROP), np.float32)
        height = np.concatenate([np.arange(rows) / FINE, np.arange(semitones)])
        for k, i in enumerate(rng.integers(len(self.sounds), size=BATCH)):
            clean = len(self.sounds[i]) == 2 and rng.random() < 0.3
            a, move = rng.integers(0, self.targets[i].shape[2] - CROP), int(rng.integers(-MOVE, MOVE + 1))
            tone, attack = np.arange(rows) + FINE * move, np.arange(semitones) + move
            low, high = tone.clip(0, rows - 1), attack.clip(0, semitones - 1)
            there = np.append(tone == low, attack == high)
            x = self.sounds[i][clean][:, np.append(low, rows + high), a:a + CROP] * there[:, None]
            # Another tone and level
            db = np.interp(height, np.linspace(0, semitones, 6), rng.uniform(-4, 4, 6))
            db += rng.uniform(-14, 4) if clean else rng.uniform(-8, 6)
            sounds[k] = np.clip(((x - self.loud[i]) / 2 + 70 + db[:, None]) / 70, 0, 1.4)
            kept = slice(MOVE + move, MOVE + move + pitches)
            wanted[k] = self.targets[i][:, kept, a:a + CROP] / 255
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
        x = np.clip(((sounds[0].astype(np.float32) - loud) / 2 + 70) / 70, 0, 1.4)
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
    print(len(train.sounds), "examples,", len(validation.sounds), "for validation", flush=True)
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
                np.savez_compressed(args.out, **{
                    k: v.numpy().astype(np.float16 if v.numel() > 64 else np.float32)
                    for k, v in average.state_dict().items() if "num_batches" not in k})


if __name__ == "__main__":
    main()
