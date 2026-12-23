"""
Trains src/drum_net.npz, the network src/drum_net.py finds drum hits with. The app does not
need this file; it is here so the network can be trained again, with more music.

    python training/train_drum_net.py DATA_DIR OUT.npz [--steps 3000] [--start WEIGHTS.npz]
                                       [--average WEIGHTS.npz ...]

DATA_DIR holds:
    star/<mtg-jamendo|ismir04>/{annotation,audio/...}   the "training" folder of STAR Drums,
        zenodo.org/records/15690078 (Weber et al., TISMIR 2025). Of its 6,000 songs, 1,100
        re-synthesized drum stems (240 of them the richest in ride, crash and toms), 433
        separated original ones (labelled by an automatic transcriber) and 140 non-drum stems
        were used. Its validation and test folders come from MUSDB18, which shares songs with
        MDB-Drums: leave them out.
    egmd/*.parquet      E-GMD, 43 electronic kits played by drummers (CC BY 4.0),
        huggingface.co/datasets/turian/E-GMD; 10 of its 287 files, 11 hours, were used
    rendered/*.{flac,json}  700 performances on acoustic kits (training/render_drums.py)
    guitarset/mic/*.wav zenodo.org/records/3371780, 60 files, as more non-drum sound
    mixes/*.json, separated/htdemucs_6s/*/drums.wav     band mixes made of the above and taken
        apart again by Demucs, as the app hears drums (training/make_drum_mixes.py)

100 steps take 80 seconds on 4 CPU cores. The network in the app had six runs, 16,500 steps in
all, each from the weights of the one before (--start) and on more data; what this file does is
the last. Its weights are the mean of the third, fifth and sixth run's (--average), which was
better than any of them: the third knew crashes best, the later ones hats and toms.

Never trained on, but used to choose the runs and the thresholds in src/drum_net.py: 8% of the
STAR songs, E-GMD's validation and test performances, IDMT-SMT-Drums, and ENST-Drums
(zenodo.org/records/21506051), three drummers on their own kits. ENST-Drums is for research
only (CC BY-NC-ND), which the app's MIT license is not: do not train the app's weights on it.
MDB-Drums (github.com/CarlSouthall/MDBDrums) was used for testing only.
"""

import argparse
import glob
import io
import json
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
from scipy.signal import lfilter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.beat_net import load_weights
from src.drum_net import MELS, OUTPUTS, SR, DrumNetLayers, spectrogram

FRAMES = 800              # 8 s per example
BATCH = 16
# Shares of the examples; "original" are STAR's separated original drums
MIX = {"synthesized": 0.17, "egmd": 0.15, "original": 0.08, "rendered": 0.24, "mixes": 0.36}
RARE = {"open", "tom", "crash", "ride"}                       # a third of the examples hold one of these
STAR = {"BD": ["kick"], "SD": ["snare"], "SS": ["snare"], "CHH": ["hat"], "PHH": ["hat"], "OHH": ["hat", "open"],
        "HT": ["tom", "high_tom"], "MT": ["tom"], "LT": ["tom", "low_tom"], "CRC": ["crash"], "SPC": ["crash"],
        "CHC": ["crash"], "RD": ["ride"], "RB": ["ride"]}
MIDI = {**{p: ["kick"] for p in (35, 36)}, **{p: ["snare"] for p in (37, 38, 40)}, **{p: ["hat"] for p in (22, 42, 44)},
        **{p: ["hat", "open"] for p in (26, 46)}, **{p: ["tom", "high_tom"] for p in (48, 50)},
        **{p: ["tom"] for p in (45, 47)}, **{p: ["tom", "low_tom"] for p in (41, 43, 58)},
        **{p: ["crash"] for p in (49, 52, 55, 57)}, **{p: ["ride"] for p in (51, 53, 59)}}
POSITIVE_WEIGHT = {"kick": 2, "snare": 2.5, "hat": 2, "open": 4, "tom": 3, "high_tom": 6, "low_tom": 6, "crash": 3,
                   "ride": 3}
# Hearing the first where only one of the others was struck is a mistake that counts this much
# more. Without it, rides lit up the crash as well (1 in 4 crashes written was one).
CONFUSED = {"crash": (("ride",), 4), "ride": (("crash",), 4), "hat": (("ride", "crash", "snare"), 3),
            "tom": (("kick", "snare"), 3)}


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
    return "synthesized" if synthesized else "original", annotation.rsplit("_mix_", 1)[1], mel, hits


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


def mix(path):
    """A mix from make_drum_mixes.py, its drums as Demucs separates them."""
    with open(path) as f:
        about = json.load(f)
    name = os.path.basename(path)[:-5]
    drums = os.path.join(os.path.dirname(path), "..", "separated", "htdemucs_6s", name, "drums.wav")
    # (strokes softer than 22 are not to be heard in a band)
    hits = [(t, kinds if v >= 22 else None, v) for t, kinds, v in about["hits"]]
    return "mixes", about["kit"], loudness_spectrum(*sf.read(drums, dtype="float32")), hits


def rendered(path):
    with open(path) as f:
        hits = json.load(f)["hits"]
    return "rendered", "rendered", loudness_spectrum(*sf.read(path[:-5] + ".flac", dtype="float32")), hits


def guitar(path):
    return "rest", path, loudness_spectrum(*sf.read(path, dtype="float32")), []


def linear(mel):
    return np.expm1(mel.astype(np.float32))


def stretch(songs, rng):
    """Eight seconds of a random song: (linear spectrogram, targets, weights)."""
    kinds = [k for k in MIX if songs[k]]
    share = np.array([MIX[k] for k in kinds])
    kind = kinds[rng.choice(len(kinds), p=share / share.sum())]
    groups = songs[kind]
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
    near = {d: np.convolve(target[OUTPUTS.index(d)] == 1, np.ones(7), "same") > 0 for d in OUTPUTS}
    # Both at once is rare: the transcriber behind STAR's labels was unsure (1,800 strokes)
    both = near["crash"] & near["ride"] & (kind not in ("egmd", "rendered"))
    for d in ("crash", "ride"):
        weight[OUTPUTS.index(d), both] = 0
    for d, (others, factor) in CONFUSED.items():
        weight[OUTPUTS.index(d)] *= np.where(np.any([near[o] for o in others], axis=0) & ~near[d], factor, 1)
    weight[OUTPUTS.index("crash")] *= np.where((near["hat"] | near["kick"]) & ~near["crash"] & ~near["ride"], 2, 1)
    if kind == "original":  # its labels are not to be trusted on cymbals
        weight[[OUTPUTS.index("crash"), OUTPUTS.index("ride")]] = 0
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
    if rng.random() < 0.4:  # a room: every hit rings on, the highs for less long
        seconds = np.exp(rng.uniform(np.log(0.05), np.log(0.5))) * np.linspace(1, rng.uniform(0.3, 1), MELS)
        tail = np.stack([lfilter([0, 0, 1 - a], [1, -a], band) for a, band in zip(np.exp(-0.01 / seconds), x ** 2)])
        x = np.sqrt(x ** 2 + 10 ** (rng.uniform(-16, 0) / 10) * tail)
    if rng.random() < 0.3:  # a compressor: quiet moments come up
        power = np.convolve((x ** 2).mean(axis=0), np.ones(7) / 7, "same")
        x = x * (power / (power.max() + 1e-9) + 1e-3) ** -rng.uniform(0, 0.25)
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
    parser.add_argument("--average", nargs="+", default=[], help="weights (.npz) to average the result with")
    parser.add_argument("--limit", type=int, help="use only this many files of each kind (a quick check)")
    args = parser.parse_args()

    songs, rest = defaultdict(lambda: defaultdict(list)), []
    star = [f for kind in ("re_synthesized_drum", "original_drum", "non_drum")
            for f in sorted(glob.glob(f"{args.data}/star/*/audio/{kind}/*.flac"))[:args.limit]]
    guitars = sorted(glob.glob(f"{args.data}/guitarset/mic/*.wav"))
    guitars = random.Random(0).sample(guitars, min(60, len(guitars)))[:args.limit]
    with Pool() as pool:
        loaded = pool.map(star_song, star, chunksize=4) + pool.map(guitar, guitars)
        loaded += pool.map(rendered, sorted(glob.glob(f"{args.data}/rendered/*.json"))[:args.limit])
        loaded += pool.map(mix, sorted(glob.glob(f"{args.data}/mixes/*.json"))[:args.limit])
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
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2.5e-3 if args.start else 4e-3, total_steps=args.steps,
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
    others = [np.load(path) for path in args.average]
    average = {k: (v + sum(torch.from_numpy(o[k].astype(np.float32)) for o in others)) / (1 + len(others))
               if v.is_floating_point() else v for k, v in average.items()}
    np.savez_compressed(args.out, **{k: v.numpy().astype(np.float32 if "running_" in k else np.float16)
                                     for k, v in average.items() if "num_batches" not in k})


if __name__ == "__main__":
    main()
