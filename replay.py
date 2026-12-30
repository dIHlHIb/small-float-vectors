"""Read stored conversion results. Requires only the Python standard library."""
import argparse
import bisect
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import struct

DEFAULT = Path(__file__).with_name("vectors")


class Corpus:
    def __init__(self, root=DEFAULT):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest["schema"] != "mx-reference-conversions-v1":
            raise ValueError("unknown schema")
        self.formats = self.manifest["formats"]
        self.modes = self.manifest["modes"]
        self.scalar = {(s["src"], s["dst"], s["policy"]): s for s in self.manifest["scalar"]}
        self.scaled = {(s["dst"], s["policy"]): s for s in self.manifest["scaled"]}
        blob = self.read(self.manifest["fp32_inputs"])
        self.fp32 = [w for w, in struct.iter_unpack("<I", blob)]

    @lru_cache(maxsize=8)
    def _blob(self, filename, digest, size):
        with gzip.open(self.root / filename, "rb") as stream:
            data = stream.read()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"size or digest mismatch in {filename}")
        return data

    def read(self, meta):
        return self._blob(meta["file"], meta["sha256"], meta["bytes"])

    def lookup(self, src, word, dst, mode, policy=None, src_scale=127, dst_scale=127):
        sf, df = self.formats[src], self.formats[dst]
        if not 0 <= word < 1 << sf["width"]:
            raise ValueError("input word out of range")
        for fmt, scale in ((sf, src_scale), (df, dst_scale)):
            if not 0 <= scale < 256 or (not fmt["mx"] and scale != 127):
                raise ValueError("invalid scale byte for format")
        if policy is None:
            policy = "SAT" if df["mx"] else "IEEE"
        if src_scale == dst_scale == 127:
            shard = self.scalar[src, dst, policy]
            i = word
            if src == "fp32":
                i = bisect.bisect_left(self.fp32, word)
                if i == len(self.fp32) or self.fp32[i] != word:
                    raise KeyError(f"FP32 {word:#x} outside sampled corpus")
        else:
            if sf["width"] > 16:
                raise KeyError("scaled corpus covers inputs up to 16 bits")
            shard = self.scaled[dst, policy]
            i = scale_index(shard, sf, word, src_scale, dst_scale)
        width = (df["width"] + 7) // 8
        pos = (i * len(self.modes) + self.modes.index(mode)) * (width + 1)
        data = self.read(shard)
        return int.from_bytes(data[pos:pos+width], "little"), data[pos+width]


def scale_index(shard, fmt, word, src_scale, dst_scale):
    if dst_scale == 255:
        return 6
    if src_scale == 255:
        return 4
    high = 1 << (fmt["width"] - 1)
    sign = int(word >= high)
    mag = word & (high - 1)
    if fmt["layout"] == "fixed":
        sig, power = abs(word - (256 if sign else 0)), -6
    else:
        m = fmt["m"]
        ef, frac = divmod(mag, 1 << m)
        if mag > fmt["top"]:
            if fmt["layout"] == "last_nan":
                return 4
            if not frac:
                return 2 + sign
            return 4 if frac & (1 << (m - 1)) else 5
        sig = frac | ((1 << m) if ef else 0)
        power = max(1, ef) - fmt["bias"] - m
    if not sig:
        return sign
    p, lo, hi = shard["precision"], shard["lo"], shard["hi"]
    length = sig.bit_length()
    e = max(lo, min(hi, power + length - 1 + src_scale - dst_scale))
    normalized = sig << (p - length)
    return 7 + ((sign * (hi - lo + 1) + e - lo) << (p - 1)) + normalized - (1 << (p - 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src")
    parser.add_argument("word", help="hex input word, or 'all' for a stream of input/result/flags")
    parser.add_argument("dst")
    parser.add_argument("mode")
    parser.add_argument("--policy")
    parser.add_argument("--src-scale", type=lambda x: int(x, 16), default=127)
    parser.add_argument("--dst-scale", type=lambda x: int(x, 16), default=127)
    parser.add_argument("--corpus", type=Path, default=DEFAULT)
    args = parser.parse_args()
    corpus = Corpus(args.corpus)
    src_width = corpus.formats[args.src]["width"]
    dst_digits = (corpus.formats[args.dst]["width"] + 3)//4
    stream = args.word == "all"
    if stream:
        words = corpus.fp32 if src_width == 32 else range(1 << src_width)
    else:
        words = (int(args.word, 16),)
    for word in words:
        bits, flags = corpus.lookup(args.src, word, args.dst, args.mode, args.policy,
                                    args.src_scale, args.dst_scale)
        prefix = f"{word:0{(src_width+3)//4}x} " if stream else ""
        print(f"{prefix}{bits:0{dst_digits}x} {flags:02x}")
