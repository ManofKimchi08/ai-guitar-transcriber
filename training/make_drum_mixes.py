"""
Makes band mixes with known drums for training/train_drum_net.py. The app never hears a clean
drum track, only what Demucs separates from a mix (duller, toms thinned out, other instruments
leaking in), so part of the training is done on just that:

    python training/make_drum_mixes.py DATA_DIR [--count 280]
    python -m demucs.separate -n htdemucs_6s --shifts 0 -o DATA_DIR/separated DATA_DIR/mixes/*.wav

DATA_DIR is described in train_drum_net.py. Each mix is 50 s of a drum performance, the stretch
richest in ride, crash and toms, over real music without drums. It took Demucs 13 s a mix on 4
CPU cores.
"""

import argparse
import glob
import io
import json
import os
import re
import sys
import zlib

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from train_drum_net import MIDI, SR, STAR

SECONDS = 50
WORTH = {"ride": 1.0, "tom": 1.5, "crash": 2.0}


def audio(source):
    y, sr = sf.read(source, dtype="float32")
    y = y.mean(axis=1) if y.ndim > 1 else y
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y  # (STAR is 48 kHz)


def star_performances(data):
    for path in sorted(glob.glob(f"{data}/star/*/audio/re_synthesized_drum/*.flac")):
        folder, name = os.path.split(path)
        source = os.path.basename(os.path.dirname(os.path.dirname(folder)))
        song, kit = re.match(r"(.+)_re_synth_drum_(.+)\.flac", name).groups()
        if zlib.crc32((source + song).encode()) % 100 < 8:
            continue  # held out
        with open(os.path.join(folder, "..", "..", "annotation", f"{song}_mix_{kit}.txt")) as f:
            yield kit, path, [(float(t), STAR.get(drum), int(v)) for t, drum, v in (line.split() for line in f)]


def egmd_performances(data):
    import pyarrow.parquet as pq
    for path in sorted(glob.glob(f"{data}/egmd/*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["split", "kit_name", "audio", "midi"]):
            for row in batch.to_pylist():
                if row["split"] == "train":
                    midi = pretty_midi.PrettyMIDI(io.BytesIO(row["midi"]))
                    yield row["kit_name"], row["audio"]["bytes"], [(n.start, MIDI.get(n.pitch), n.velocity)
                                                                   for i in midi.instruments for n in i.notes]


def rendered_performances(data):
    for path in sorted(glob.glob(f"{data}/rendered/*.json")):
        with open(path) as f:
            yield "rendered", path[:-5] + ".flac", json.load(f)["hits"]


def richest_stretch(hits):
    """(worth, start) of the 50 s with the most ride, crash and tom strokes."""
    def worth(start):
        return sum(WORTH.get(d, 0) for t, drums, v in hits if start <= t < start + SECONDS and drums and v > 20
                   for d in drums)
    return max((worth(start), -start) for start in np.arange(0, max(1, hits[-1][0] - 20), 10.0))


def level(y):
    return np.sqrt(np.mean(y[np.abs(y) > 0.02 * np.abs(y).max()] ** 2) + 1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("--count", type=int, default=280)
    args = parser.parse_args()
    rests = sorted(glob.glob(f"{args.data}/star/*/audio/non_drum/*.flac"))
    os.makedirs(f"{args.data}/mixes", exist_ok=True)
    made = 0
    for performances in (star_performances, egmd_performances, rendered_performances):
        best = []
        for kit, source, hits in performances(args.data):
            if len(hits) > 30:
                worth, start = richest_stretch(hits)
                best.append((worth, len(best), -start, kit, source, hits))
                best = sorted(best, key=lambda b: (-b[0], b[1]))[:args.count // 3]  # (E-GMD's audio is in memory)
        for _, _, start, kit, source, hits in best:
            rng = np.random.default_rng(made)
            drums = audio(io.BytesIO(source) if isinstance(source, bytes) else source)
            drums = drums[int(start * SR):int((start + SECONDS) * SR)]
            rest = np.resize(audio(rests[made % len(rests)]), len(drums))
            y = drums / level(drums) * 10 ** (rng.uniform(-5, 4) / 20) + rest / level(rest)
            y = 0.9 * y / np.abs(y).max()
            name = f"{args.data}/mixes/{made:04d}"
            sf.write(name + ".wav", np.stack([y, y], axis=1), SR)
            with open(name + ".json", "w") as f:
                json.dump({"kit": kit, "hits": [(t - start, drums_, v) for t, drums_, v in hits
                                                if start <= t < start + SECONDS]}, f)
            made += 1
    print(made, "mixes")


if __name__ == "__main__":
    main()
