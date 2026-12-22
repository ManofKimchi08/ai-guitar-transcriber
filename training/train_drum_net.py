"""
Trains src/drum_net.npz, the network src/drum_net.py finds drum hits with. The app does not
need this file; it is here so the network can be trained again, with more music.

    python training/train_drum_net.py DATA_DIR OUT.npz [--steps 3000] [--start WEIGHTS.npz]

DATA_DIR holds:
    star/<mtg-jamendo|ismir04>/{annotation,audio/...}   the "training" folder of STAR Drums,
        zenodo.org/records/15690078 (Weber et al., TISMIR 2025). 877 re-synthesized drum
        stems, 433 separated original ones (their labels come from an automatic
        transcriber) and 140 non-drum stems were used of the 6,000 songs. Its validation and
        test folders come from MUSDB18, which shares songs with MDB-Drums: leave them out.
    egmd/*.parquet      E-GMD, 43 electronic kits played by drummers (CC BY 4.0),
        huggingface.co/datasets/turian/E-GMD; 4 of its 287 files, 5.8 hours, were used
    guitarset/mic/*.wav zenodo.org/records/3371780, 60 files, as more non-drum sound

100 steps take 75 seconds on 4 CPU cores. The network in the app had 1300 steps on part of the
data, then --start runs of 3000 and 2600 steps on all of it. Kept out of training: 8% of the STAR songs and E-GMD's
validation and test performances, which with IDMT-SMT-Drums chose the thresholds in
src/drum_net.py. MDB-Drums (github.com/CarlSouthall/MDBDrums) was used for testing only.
"""

import argparse
import glob
import io
import os
import random
import re
import sys
import zlib
from collections import defaultdict
from multiprocessing import Pool

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.beat_net import load_weights
from src.drum_net import MELS, OUTPUTS, SR, DrumNetLayers, spectrogram

FRAMES = 800              # 8 s per example
BATCH = 16
MIX = {"synthesized": 0.45, "egmd": 0.33, "separated": 0.22}  # shares of the examples
RARE = {"open", "tom", "crash", "ride"}                       # a third of the examples hold one of these
STAR = {"BD": ["kick"], "SD": ["snare"], "SS": ["snare"], "CHH": ["hat"], "PHH": ["hat"], "OHH": ["hat", "open"],
        "HT": ["tom", "high_tom"], "MT": ["tom"], "LT": ["tom", "low_tom"], "CRC": ["crash"], "SPC": ["crash"],
        "CHC": ["crash"], "RD": ["ride"], "RB": ["ride"]}
MIDI = {**{p: ["kick"] for p in (35, 36)}, **{p: ["snare"] for p in (37, 38, 40)}, **{p: ["hat"] for p in (22, 42, 44)},
        **{p: ["hat", "open"] for p in (26, 46)}, **{p: ["tom", "high_tom"] for p in (48, 50)},
        **{p: ["tom"] for p in (45, 47)}, **{p: ["tom", "low_tom"] for p in (41, 43, 58)},
        **{p: ["crash"] for p in (49, 52, 55, 57)}, **{p: ["ride"] for p in (51, 53, 59)}}
POSITIVE_WEIGHT = {"kick": 2, "snare": 2.5, "hat": 2, "open": 5, "tom": 5, "high_tom": 8, "low_tom": 8, "crash": 8,
                   "ride": 5}


def loudness_spectrum(y, sr):
    y = y.mean(axis=1) if y.ndim > 1 else y
    return spectrogram(librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y).astype(np.float16)


def star_song(path):
    """(kind, group, spectrogram, [(time, drums or None for a sound the network does not name, velocity)])"""
    folder, name = os.path.split(path)
    song = re.split(r"_(?:re_synth_drum|original_drum|non_drum)", name)[0]
    mel = loudness_spectrum(*sf.read(path, dtype="float32"))
    if folder.endswith("non_drum"):
        return "rest", song, mel, []
    annotation = glob.glob(os.path.join(folder, "..", "..", "annotation", f"{song}_mix_*.txt"))[0]
    if zlib.crc32((os.path.basename(os.path.dirname(os.path.dirname(folder))) + song).encode()) % 100 < 8:
        return "held out", song, mel, []
    with open(annotation) as f:
        hits = [(float(t), STAR.get(drum), int(v)) for t, drum, v in (line.split() for line in f)]
    synthesized = folder.endswith("re_synthesized_drum")
    if not synthesized:
        hits = [(t, drums, 100) for t, drums, _ in hits]
    return "synthesized" if synthesized else "separated", annotation.rsplit("_mix_", 1)[1], mel, hits


def egmd_file(path):
    import pyarrow.parquet as pq
    songs = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["split", "kit_name", "audio", "midi"]):
        for row in batch.to_pylist():
            if row["split"] == "train":
                midi = pretty_midi.PrettyMIDI(io.BytesIO(row["midi"]))
                hits = [(n.start, MIDI.get(n.pitch), n.velocity) for i in midi.instruments for n in i.notes]
                songs.append(("egmd", row["kit_name"], loudness_spectrum(*sf.read(io.BytesIO(row["audio"]["bytes"]),
                                                                                 dtype="float32")), hits))
    return songs


def guitar(path):
    return "rest", path, loudness_spectrum(*sf.read(path, dtype="float32")), []


def linear(mel):
    return np.expm1(mel.astype(np.float32))


def stretch(songs, rng):
    """Eight seconds of a random song: (linear spectrogram, targets, weights)."""
    kinds = [k for k in MIX if songs[k]]
    share = np.array([MIX[k] for k in kinds])
    groups = songs[kinds[rng.choice(len(kinds), p=share / share.sum())]]
    group = groups[list(groups)[rng.integers(len(groups))]]
    mel, hits = group[rng.integers(len(group))]
    last = max(0, mel.shape[1] - FRAMES)
    start = int(rng.integers(0, last + 1))
    rare = [t for t, drums, v in hits if drums and v > 20 and RARE & set(drums)]
    if rare and rng.random() < 0.35:
        start = int(np.clip(rare[rng.integers(len(rare))] * 100 - rng.integers(50, FRAMES - 50), 0, last))
    x = linear(mel[:, start:start + FRAMES])
    n = x.shape[1]
    target, weight = np.zeros((len(OUTPUTS), FRAMES), np.float32), np.ones((len(OUTPUTS), FRAMES), np.float32)
    weight[:, n:] = 0
    unsure = []
    for time, drums, velocity in hits:
        f = round(time * 100) - start
        if not 0 <= f < n:
            continue
        rows = [OUTPUTS.index(d) for d in drums] if drums else list(range(len(OUTPUTS)))
        if not drums or velocity < 14:  # a clap, a cowbell, a stroke too soft to hear: no answer is wrong
            unsure.append((rows, max(0, f - 2), f + 3))
            continue
        for row in rows:
            for g, value in ((f - 1, 0.5), (f + 1, 0.5), (f, 1.0)):
                if 0 <= g < FRAMES:
                    target[row, g] = max(target[row, g], value)
    for rows, a, b in unsure:
        for row in rows:
            weight[row, a:b][target[row, a:b] == 0] = 0
    return np.pad(x, ((0, 0), (0, FRAMES - n))), target, weight


def example(songs, rest, rng):
    """A stretch with leaked instruments, another tone and level, sometimes dulled or doubled."""
    def other():
        m = rest[rng.integers(len(rest))]
        a = int(rng.integers(0, max(1, m.shape[1] - FRAMES)))
        m = linear(m[:, a:a + FRAMES])
        return np.pad(m, ((0, 0), (0, FRAMES - m.shape[1])))

    x, target, weight = stretch(songs, rng)
    if rest and rng.random() < 0.06:  # a song without drums: only what leaked into the stem
        x, target, weight = other(), np.zeros_like(target), np.ones_like(weight)
    level = np.sqrt((x ** 2).mean()) + 1e-4
    if rng.random() < 0.1:
        x2, target2, weight2 = stretch(songs, rng)
        x = np.sqrt(x ** 2 + (rng.uniform(0.3, 1) * x2) ** 2)
        target = np.maximum(target, target2)
        weight = np.where(target > 0, np.maximum(weight, weight2), np.minimum(weight, weight2))
    if rest and rng.random() < 0.6:
        leak = other()
        x = np.sqrt(x ** 2 + (leak * level / (np.sqrt((leak ** 2).mean()) + 1e-6)
                              * 10 ** (rng.uniform(-40, -8) / 20)) ** 2)
    tone = np.interp(np.linspace(0, 1, MELS), np.linspace(0, 1, 5), rng.normal(0, 4, 5)) + rng.uniform(-8, 4)
    x = x * 10 ** (tone / 20)[:, None]
    if rng.random() < 0.2:
        x[int(rng.integers(55, 82)):] *= rng.uniform(0, 0.05)
    return np.log1p(x).astype(np.float32), target, weight.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("out")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--start", help="weights (.npz) to train on from")
    parser.add_argument("--limit", type=int, help="use only this many files of each kind (a quick check)")
    args = parser.parse_args()

    songs, rest = defaultdict(lambda: defaultdict(list)), []
    star = [f for kind in ("re_synthesized_drum", "original_drum", "non_drum")
            for f in sorted(glob.glob(f"{args.data}/star/*/audio/{kind}/*.flac"))[:args.limit]]
    guitars = sorted(glob.glob(f"{args.data}/guitarset/mic/*.wav"))
    guitars = random.Random(0).sample(guitars, min(60, len(guitars)))[:args.limit]
    with Pool() as pool:
        loaded = pool.map(star_song, star, chunksize=4) + pool.map(guitar, guitars)
        for part in pool.imap(egmd_file, sorted(glob.glob(f"{args.data}/egmd/*.parquet"))[:args.limit]):
            loaded += part
    for kind, group, spectrum, hits in loaded:
        if kind == "rest":
            rest.append(spectrum)
        elif kind != "held out" and len(hits) > 4:
            songs[kind][group].append((spectrum, hits))
    print({kind: sum(map(len, groups.values())) for kind, groups in songs.items()}, "songs,", len(rest), "without drums",
          flush=True)

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = DrumNetLayers(dropout=0.1)
    if args.start:
        load_weights(net, args.start)
    average = {k: v.clone() for k, v in net.state_dict().items()}
    optimizer = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3 if args.start else 4e-3, total_steps=args.steps,
                                                   pct_start=0.12)
    positive = torch.tensor([float(POSITIVE_WEIGHT[k]) for k in OUTPUTS])[None, :, None]
    losses = []
    for step in range(1, args.steps + 1):
        x, target, weight = (torch.from_numpy(np.stack(v))
                             for v in zip(*[example(songs, rest, rng) for _ in range(BATCH)]))
        loss = F.binary_cross_entropy_with_logits(net(x), target, weight, reduction="sum",
                                                  pos_weight=positive) / weight.sum()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        for k, v in net.state_dict().items():
            average[k] = average[k] * 0.996 + v * 0.004 if v.is_floating_point() else v.clone()
        losses.append(loss.item())
        if step % 100 == 0 or step == args.steps:
            print(step, round(float(np.mean(losses[-100:])), 4), flush=True)
    np.savez_compressed(args.out, **{k: v.numpy().astype(np.float32 if "running_" in k else np.float16)
                                     for k, v in average.items() if "num_batches" not in k})


if __name__ == "__main__":
    main()
