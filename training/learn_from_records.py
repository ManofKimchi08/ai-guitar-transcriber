"""
Trains src/guitar_net.npz on with real songs whose notes nobody has written down. Mixes made here
(make_guitar_mixes.py, guitar_parts.py) come with their notes, but they are not records; and nobody
gives away records with their notes. So networks trained so far listen to songs the artists gave away
and say which notes are there, and the network learns those it is given: what several networks hear
together, at three transpositions, is surer than what one of them hears.

    python training/learn_from_records.py prepare DATA_DIR
    python training/learn_from_records.py train DATA_DIR OUT.npz --teachers A.npz B.npz [--start A.npz]

`prepare` fetches half a minute each of the songs in training/records.csv, all of them CC BY, from
the copy of the Free Music Archive at huggingface.co/datasets/benjamin-paine/free-music-archive-full
(only the pieces of its files that hold them, about 5 GB), and has Demucs take them apart. A guitar
that is quiet on a record is what the networks hear worst, and Demucs too. So the guitar Demucs found
in a song is turned down in it and the song taken apart once more: the network has to hear in there
what was heard in the song as it is. DATA_DIR/records/*.<a|b>.npz are the spectrograms of both. 170
songs an hour on 4 CPU cores.

`train` needs DATA_DIR/guitar_parts as well: half of every batch are mixes with known notes, so that
the network does not come to believe its own mistakes. Notes the teachers are sure of are learnt,
places where they are in doubt are left out. A teacher needs a second for a song, 100 steps two and a
half minutes.
"""

import argparse
import csv
import glob
import io
import os
import subprocess
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from guitar_parts import Parts
from mixing import SECONDS, SR, heard, separate
from src.beat_net import load_weights
from src.string_net import FINE, GUITAR, LOUD, SILENCE, StringNetLayers, find_notes
from train_string_net import MOVE, moved, save, targets

ARCHIVE = ("https://huggingface.co/datasets/benjamin-paine/free-music-archive-full/resolve/main/data/"
           "train-%05d-of-00972.parquet")
CROP, BATCH = 200, 8      # frames, examples


# ---------------------------------------------------------------- songs
class Remote(io.RawIOBase):
    """A file on a server, of which only the parts that are read are fetched."""

    def __init__(self, url):
        import httpx
        self.client, self.place = httpx.Client(follow_redirects=True, timeout=60), 0
        answer = self.ask(url, "bytes=0-3")
        answer.raise_for_status()
        self.url, self.size = str(answer.url), int(answer.headers["content-range"].split("/")[1])

    def ask(self, url, part):
        for k in range(6):
            answer = self.client.get(url, headers={"Range": part})
            if answer.status_code not in (429, 503):
                break
            time.sleep(min(300, 30 * 2 ** k))  # asked too often
        return answer

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.place

    def seek(self, offset, whence=0):
        self.place = offset + (0, self.place, self.size)[whence]
        return self.place

    def read(self, size=-1):
        left = self.size - self.place
        size = left if size is None or size < 0 else min(size, left)
        if size <= 0:
            return b""
        answer = self.ask(self.url, f"bytes={self.place}-{self.place + size - 1}")
        answer.raise_for_status()
        self.place += size
        return answer.content

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def excerpt(encoded):
    """(2, samples): half a minute from a third into the song, or None if it is too short."""
    y = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "2", "-ar", str(SR), "-f", "s16le", "pipe:1"],
                       input=encoded, capture_output=True).stdout
    y = np.frombuffer(y, np.int16).reshape(-1, 2).T
    size = y.shape[1]
    if size < 45 * SR:
        return None
    a = int(min(0.35 * size, size - (SECONDS + 1) * SR))
    return y[:, a:a + SECONDS * SR].astype(np.float32) / 32768


def fetch(songs):
    """Yields (name, (2, samples)) of songs [{"piece", "row"}], piece by piece."""
    import pyarrow.parquet as pq
    for piece in sorted({int(song["piece"]) for song in songs}):
        rows, first = {int(song["row"]) for song in songs if int(song["piece"]) == piece}, 0
        table = pq.ParquetFile(Remote(ARCHIVE % piece))
        for group in range(table.metadata.num_row_groups):
            last = first + table.metadata.row_group(group).num_rows
            here = sorted(row for row in rows if first <= row < last)
            if here:
                encoded = table.read_row_group(group, columns=["audio.bytes"]).column(0)
                for row in here:
                    y = excerpt(encoded[row - first].as_py()["bytes"])
                    if y is not None and y.std() > 1e-3:
                        yield f"{piece}_{row}", y
            first = last


def prepare(folder):
    os.makedirs(f"{folder}/records", exist_ok=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "records.csv"), encoding="utf-8") as f:
        songs = [s for s in csv.DictReader(f) if not os.path.exists(f"{folder}/records/{s['piece']}_{s['row']}.a.npz")]
    for k, (name, y) in enumerate(fetch(songs)):
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        tracks = separate([y])
        sounds = heard(GUITAR, tracks)
        own, mix = (np.percentile(sounds[i, :GUITAR.tone_rows], LOUD) / 2 for i in (0, 2))
        if own - mix > -15:  # there is a guitar: 10 to 20 dB under the mix, and the singer a little louder
            down = 10 ** (min(-4, rng.uniform(-20, -10) - (own - mix)) / 20)
            up = 10 ** (rng.uniform(0, 4) / 20)
            quiet = y + (down - 1) * tracks["guitar"] + (up - 1) * tracks["vocals"]
            quiet = separate([quiet.astype(np.float32)])
            np.savez_compressed(f"{folder}/records/{name}.b.npz", heard=heard(GUITAR, quiet))
        np.savez_compressed(f"{folder}/records/{name}.a.npz", heard=sounds)
        print(k + 1, "of", len(songs), flush=True)


# ---------------------------------------------------------------- learning from them
def given(sounds, loud):
    """What the network is given of `sounds` in dB."""
    return np.clip((sounds - loud + 70) / 70, 0, 1.4).astype(np.float32)


def shift(sounds, move):
    """`sounds` (as `heard` packs them), `move` semitones away, in dB."""
    rows = moved(GUITAR, move)
    return sounds[:, rows] * (rows >= 0)[:, None] / 2.0 - 100


def listen(teachers, sounds, loud):
    """(2, pitches, frames): how likely the teachers think a string is struck and sounds, all together."""
    total, count = 0, 0
    for move in (-1, 0, 1):
        x = torch.from_numpy(given(shift(sounds, move), loud))[None]
        a, b = max(0, move), GUITAR.pitches + min(0, move)
        for net in teachers:
            with torch.no_grad():
                likely = torch.sigmoid(net(x))[0].numpy()
            back, there = np.zeros_like(likely), np.zeros((1, GUITAR.pitches, 1), np.float32)
            back[:, a:b], there[:, a:b] = likely[:, a - move:b - move], 1
            total, count = total + back, count + there
    return total / count


class Records:
    def __init__(self, folder, teachers, sure, unsure):
        self.songs, self.pairs = [], []  # (sounds, loud, targets, where the teachers are not in doubt)
        for path in sorted(glob.glob(f"{folder}/records/*.a.npz")):
            sounds = [np.load(p)["heard"] for p in (path, path[:-6] + ".b.npz") if os.path.exists(p)]
            loud = [max(SILENCE, np.percentile(x[2, :GUITAR.tone_rows], LOUD) / 2 - 100) for x in sounds]
            struck, sounding = listen(teachers, sounds[0], loud[0])
            notes = find_notes(struck, sounding, GUITAR.first, sure)
            if len(notes) < 5:
                continue
            wanted = targets(notes, struck.shape[1], GUITAR)
            around = np.max([np.roll(struck, k, axis=1) for k in range(-2, 3)], axis=0)
            clear = np.ones(wanted.shape[1:], np.float32)
            clear[MOVE:-MOVE] = (around <= unsure) | (around >= sure)
            clear[wanted[0] > 0] = 1
            views = [(x, level, wanted, clear) for x, level in zip(sounds, loud)]
            self.songs.append(views[0])
            self.pairs += views[1:]

    def example(self, rng, move):
        """(what the network is given, before it is levelled, how loud it is, targets, where they count)"""
        views = self.pairs if self.pairs and rng.random() < 0.6 else self.songs
        sounds, loud, wanted, clear = views[rng.integers(len(views))]
        a, up = int(rng.integers(0, sounds.shape[2] - CROP)), slice(MOVE + move, MOVE + move + GUITAR.pitches)
        x = shift(sounds[:, :, a:a + CROP], move)
        if rng.random() < 0.5:
            x[3:6] += rng.uniform(-6, 3)  # a narrower or a wider record
        return x, loud, wanted[:, up, a:a + CROP], clear[up, a:a + CROP]


def batch(rng, records, parts):
    height = np.append(np.arange(GUITAR.tone_rows) / FINE, np.arange(GUITAR.semitones))
    examples = []
    for k in range(BATCH):
        move = int(rng.integers(-MOVE, MOVE + 1))
        if k % 2:
            x, wanted = parts.example(rng, moved(GUITAR, move), CROP)
            loud = max(SILENCE, np.percentile(x[2, :GUITAR.tone_rows], LOUD))
            wanted = wanted[:, MOVE + move:MOVE + move + GUITAR.pitches]
            clear = np.ones(wanted.shape[1:], np.float32)
        else:
            x, loud, wanted, clear = records.example(rng, move)
        db = np.interp(height, np.linspace(0, GUITAR.semitones, 6), rng.uniform(-4, 4, 6)) + rng.uniform(-8, 6)
        examples.append((given(x + db[:, None], loud), wanted.astype(np.float32) / 255, clear))
    return [torch.from_numpy(np.stack(part)) for part in zip(*examples)]


def train(args):
    teachers = [load_weights(StringNetLayers(GUITAR), path).eval() for path in args.teachers]
    records = Records(args.data, teachers, args.sure, args.unsure)
    parts = Parts(f"{args.data}/guitar_parts", lambda notes, frames: targets(notes, frames, GUITAR))
    print(len(records.songs), "songs with a guitar,", len(records.pairs), "also with a quieter one", flush=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net, average = (load_weights(StringNetLayers(GUITAR, dropout=d), args.start or args.teachers[0]) for d in (0.05, 0))
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=0.02, betas=(0.9, 0.98))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.rate, total_steps=args.steps, pct_start=0.1,
                                                   final_div_factor=50)
    net.train()
    losses = []
    for step in range(1, args.steps + 1):
        sounds, wanted, clear = batch(rng, records, parts)
        likely = net(sounds)
        loss = (F.binary_cross_entropy_with_logits(likely[:, 0], wanted[:, 0], clear, pos_weight=torch.tensor(2.0))
                + 0.4 * F.binary_cross_entropy_with_logits(likely[:, 1], wanted[:, 1]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        schedule.step()
        losses.append(loss.item())
        keep = min(0.99, step / (step + 9))
        with torch.no_grad():
            for a, b in zip(average.state_dict().values(), net.state_dict().values()):
                a.lerp_(b, 1 - keep) if a.dtype.is_floating_point else a.copy_(b)
        if step % 100 == 0 or step == args.steps:
            print(f"{step}: loss {np.mean(losses[-100:]):.4f}", flush=True)
            save(average, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("data")
    command = commands.add_parser("train")
    command.add_argument("data")
    command.add_argument("out")
    command.add_argument("--teachers", nargs="+", required=True,
                         help="weights (.npz) of the networks that say what is there")
    command.add_argument("--start", help="weights to train on from; the first teacher's if not given")
    command.add_argument("--steps", type=int, default=1200)
    command.add_argument("--rate", type=float, default=6e-4)
    command.add_argument("--sure", type=float, default=0.33, help="how likely a note has to be to be learnt")
    command.add_argument("--unsure", type=float, default=0.1, help="from here to --sure nothing is learnt")
    args = parser.parse_args()
    prepare(args.data) if args.command == "prepare" else train(args)


if __name__ == "__main__":
    main()
