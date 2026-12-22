"""
Trains src/beat_net.npz, the network src/beat_net.py finds beats with. The app does not
need this file; it is here so the network can be trained again, with more music.

    python training/train_beat_net.py DATA_DIR OUT.npz [--steps 2200]

DATA_DIR holds (all free for research; check their terms before other uses):
    ballroom/BallroomData/<dance>/*.wav      mtg.upf.edu/ismir2004/contest/tempoContest
    BallroomAnnotations/*.beats              github.com/CPJKU/BallroomAnnotations
    guitarset/mic/*_mic.wav, ann/*.jams      zenodo.org/records/3371780
    slakh/babyslakh_16k/Track*/              zenodo.org/records/4603870
    gtzan/genres/<genre>/*.wav               huggingface.co/datasets/marsyas/gtzan
    gtzan_tempo_beat/beats/*.beats           github.com/TempoBeatDownbeat/gtzan_tempo_beat

100 steps take about a minute on 4 CPU cores. The network in the app had 2200 steps on the
first three sets, then 2600 more with GTZAN added (--start with the first run's weights).

Kept out of training, for testing: every fifth excerpt of each dance, the even BabySlakh
tracks, GuitarSet's player 05 and third chord progressions, and GTZAN's last 20 excerpts of
each genre (70-79 chose the search settings in src/beat_net.py). MDB-Drums
(github.com/CarlSouthall/MDBDrums) was used for testing only.
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.beat_net import HOP, MELS, SR, BeatNetLayers, load_weights

FRAMES = 1400                 # 28 s per example, at ~50 frames a second
BATCH = 16
MIX = {"ballroom": 0.24, "guitarset": 0.12, "slakh": 0.18, "gtzan": 0.46}  # shares of the examples
REMIXES = 10                  # extra mixes per BabySlakh track, from its stems


def mel(y):
    m = librosa.feature.melspectrogram(y=y / (np.abs(y).max() + 1e-6), sr=SR, n_fft=1024, hop_length=HOP,
                                       n_mels=MELS, fmin=30, fmax=10000, power=1.0)
    return np.log1p(1000 * m / 32).astype(np.float16)


def beats_of(path):
    """(beat times, place of each beat in its bar from 1)."""
    if path.endswith(".jams"):
        with open(path) as f:
            notes = next(a for a in json.load(f)["annotations"] if a["namespace"] == "beat_position")["data"]
        return np.array([n["time"] for n in notes]), np.array([n["value"]["position"] for n in notes])
    if path.endswith(".mid"):
        midi = pretty_midi.PrettyMIDI(path)
        beats, bars = midi.get_beats(), midi.get_downbeats()
        beats, places = beats[beats < midi.get_end_time()], []
        for b in beats:
            places.append(1 if np.abs(bars - b).min() < 0.01 or not places else places[-1] + 1)
        return beats, np.array(places)
    table = np.loadtxt(path, ndmin=2)
    if table.shape[1] < 2:
        return np.zeros(0), np.zeros(0, int)
    return table[:, 0], table[:, 1].astype(int)


def training_songs(data):
    """(data set, group, audio or track folder, annotation) of the songs to train on."""
    for folder in sorted(glob.glob(f"{data}/ballroom/BallroomData/*/")):
        wavs = [w for w in sorted(glob.glob(folder + "*.wav"))
                if os.path.exists(f"{data}/BallroomAnnotations/{os.path.basename(w)[:-4]}.beats")]
        for k, w in enumerate(wavs, 1):
            if k % 5:
                yield "ballroom", folder, w, f"{data}/BallroomAnnotations/{os.path.basename(w)[:-4]}.beats"
    for w in sorted(glob.glob(f"{data}/guitarset/mic/*_mic.wav")):
        name = os.path.basename(w)[:-8]                    # 05_Jazz3-150-C_comp
        piece = name[3:].rsplit("_", 1)[0]
        if not name.startswith("05") and not re.match(r"[A-Za-z]+3-", piece):
            yield "guitarset", piece, w, f"{data}/guitarset/ann/{name}.jams"
    for t in sorted(glob.glob(f"{data}/slakh/babyslakh_16k/Track*")):
        if int(t[-5:]) % 2:
            yield "slakh", t, t, t + "/all_src.mid"
    for w in sorted(glob.glob(f"{data}/gtzan/genres/*/*.wav")):
        genre, number = os.path.basename(w).split(".")[:2]  # rock.00012.wav
        annotation = f"{data}/gtzan_tempo_beat/beats/gtzan_{genre}_{number}.beats"
        # (jazz.00054 is a broken file)
        if int(number) < 70 and os.path.exists(annotation) and (genre, number) != ("jazz", "00054"):
            yield "gtzan", genre, w, annotation


def load(song):
    kind, group, path, annotation = song
    beats, places = beats_of(annotation)
    if len(beats) < 8:
        return kind, group, []
    if kind != "slakh":
        mels = [mel(librosa.load(path, sr=SR)[0])]
    else:
        mels = [mel(librosa.load(path + "/mix.wav", sr=SR)[0])]
        with open(path + "/metadata.yaml") as f:
            about = yaml.safe_load(f)["stems"]
        stems = {k: sf.read(f"{path}/stems/{k}.wav", dtype="float32") for k in about
                 if os.path.exists(f"{path}/stems/{k}.wav")}
        rng = np.random.default_rng(int(path[-5:]))
        for i in range(REMIXES):  # random levels, 40% of the parts left out, every fifth without drums
            y = np.zeros(max(len(a) for a, _ in stems.values()), np.float32)
            for k, (a, rate) in stems.items():
                if (i % 5 == 4) if about[k]["is_drum"] else (rng.random() < 0.4):
                    continue
                y[:len(a)] += 10 ** (rng.uniform(-9, 6) / 20) * a
            if np.abs(y).max() > 1e-3:
                mels.append(mel(librosa.resample(y, orig_sr=rate, target_sr=SR)))
    return kind, group, [(m, beats, places) for m in mels]


def example(songs, rng):
    """A random stretch at 0.75-1.33 times its tempo, shifted in pitch, dulled, with a band masked."""
    shares = np.array([MIX[kind] for kind in songs])
    groups = songs[rng.choice(list(songs), p=shares / shares.sum())]
    group = groups[list(groups)[rng.integers(len(groups))]]
    m, beats, places = group[rng.integers(len(group))]
    speed = float(np.exp(rng.uniform(np.log(0.75), np.log(1.33))))
    want = int(FRAMES * 2 * speed)
    start = rng.integers(0, max(1, m.shape[1] - want))
    x = torch.from_numpy(m[:, start:start + want].astype(np.float32))
    n = min(FRAMES, int(x.shape[1] / 2 / speed))
    at = (beats * SR / HOP - start) * n / x.shape[1]
    x = F.adaptive_avg_pool1d(x[None], n)[0]
    shift = int(rng.integers(-3, 4))
    x = torch.roll(x, shift, 0)
    if shift > 0:
        x[:shift] = x[shift]
    elif shift < 0:
        x[shift:] = x[shift - 1]
    if rng.random() < 0.4:
        x[int(rng.integers(40, 62)):] *= float(rng.uniform(0, 0.3))
    x = x * float(rng.uniform(0.7, 1.2))
    if rng.random() < 0.5:
        band = rng.integers(0, 56)
        x[band:band + rng.integers(2, 9)] = 0
    inside = (at >= 0) & (at < n - 0.5)
    frames = np.round(at[inside]).astype(int)
    target, weight = torch.zeros(2, FRAMES), torch.ones(2, FRAMES)
    weight[:, n:] = 0
    for row, hits in enumerate((frames, frames[places[inside] == 1])):
        for offset, value in ((1, 0.5), (-1, 0.5), (0, 1.0)):
            target[row, np.clip(hits + offset, 0, n - 1)] = value
    return F.pad(x, (0, FRAMES - n)), target, weight


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("data")
    args.add_argument("out")
    args.add_argument("--steps", type=int, default=2200)
    args.add_argument("--start", help="weights (.npz) to train on from")
    args.add_argument("--limit", type=int, help="use only this many songs per data set (a quick check)")
    args = args.parse_args()

    chosen = defaultdict(list)
    for song in training_songs(args.data):
        chosen[song[0]].append(song)
    songs = defaultdict(lambda: defaultdict(list))
    with Pool() as pool:
        for kind, group, examples in pool.imap(load, [s for v in chosen.values() for s in v[:args.limit]]):
            if examples:
                songs[kind][group] += examples
    print({kind: sum(map(len, groups.values())) for kind, groups in songs.items()}, flush=True)

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = BeatNetLayers(dropout=0.1)
    if args.start:
        load_weights(net, args.start)
    average = {k: v.clone() for k, v in net.state_dict().items()}
    optimizer = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=args.steps, pct_start=0.15)
    losses = []
    for step in range(1, args.steps + 1):
        x, target, weight = map(torch.stack, zip(*[example(songs, rng) for _ in range(BATCH)]))
        loss = F.binary_cross_entropy_with_logits(net(x), target, weight, reduction="sum",
                                                  pos_weight=torch.tensor([[5.0], [12.0]])) / weight.sum()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        for k, v in net.state_dict().items():
            average[k] = average[k] * 0.995 + v * 0.005 if v.is_floating_point() else v.clone()
        losses.append(loss.item())
        if step % 100 == 0 or step == args.steps:
            print(step, round(float(np.mean(losses[-100:])), 4), flush=True)
    np.savez_compressed(args.out, **{k: v.numpy().astype(np.float32 if "running_" in k else np.float16)
                                     for k, v in average.items() if "num_batches" not in k})


if __name__ == "__main__":
    main()
