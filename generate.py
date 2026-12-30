"""Generate the conversion corpus in a new directory. One process, stdlib only."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
import struct
import tempfile

from reference import FORMATS, MODES, Number, Result, _pack, decode

RECORD = {1: struct.Struct("<BB"), 2: struct.Struct("<HB"), 4: struct.Struct("<IB")}


def fp32_words():
    # Neighbours of representative significands in every binade, plus independent
    # seeded fractions. Explicit raw patterns target the FP16/BF16 tiny seams.
    rng = Random(0x060fd5c1)
    words = {0x47700000, 0x40e00000, 0x3f400000, 0x43e80000, 0x3f800000}
    for e in range(256):
        for m in (0, 1, 0xfff, 0x1000, 0x7fff, 0x8000, 0xc000, 0x100000,
                  0x200000, 0x400000, 0x600000, 0x7f0000, 0x7fffff,
                  *(rng.randrange(1 << 23) for _ in range(4))):
            words.add((e << 23) | m)
    words.update((0x387fe000, 0x387ff000, 0x387fc000, 0x007f0000, 0x007f8000,
                  0x007fc000, 0x33000000, 0x477ff000, 0x7f7f8000))
    return sorted({s | (w + d) for w in words for d in (-1, 0, 1)
                   if 0 <= w + d < 1 << 31 for s in (0, 1 << 31)})


def save_blob(root, name, data):
    path = root / name
    with path.open("wb") as out, gzip.GzipFile(filename="", mode="wb", fileobj=out,
                                                compresslevel=6, mtime=0) as zipped:
        zipped.write(data)
    return dict(file=name, bytes=len(data), gzip_bytes=path.stat().st_size,
                sha256=hashlib.sha256(data).hexdigest())


def classes(x, dst):
    if x.kind != "finite":
        return (x.kind,)
    if not x.n:
        return ("negative_zero" if x.negative else "positive_zero",)
    e = x.power + x.n.bit_length() - 1
    step = -6 if dst.layout == "fixed" else max(e, dst.emin) - dst.m
    shift = step - x.power
    if shift <= 0:
        return ()
    whole, rem = divmod(x.n, 1 << shift)
    if not rem:
        return ()
    half = 1 << (shift - 1)
    if rem != half:
        # Conventional guard/round/sticky bits: G=R=0, S=1.
        return ("sticky_only",) if 4 * rem < 1 << shift else ()
    labels = ["tie_odd_lower" if whole & 1 else "tie_even_lower"]
    if dst.layout != "fixed":
        if whole == 0:
            labels.append("zero_minsub_tie")
        if whole == (1 << dst.m) - 1 and e < dst.emin:
            labels.append("subnormal_normal_tie")
        if whole == (2 << dst.m) - 1 and dst.emin <= e < dst.emax:
            labels.append("binade_tie")
        if e == dst.emax and whole == (1 << dst.m) + (dst.top % (1 << dst.m)):
            labels.append("overflow_tie")
    return labels


def scalar_shard(root, src, dst, policy, words):
    codec = RECORD[(dst.width + 7) // 8]
    data = bytearray()
    coverage, flags = Counter(), Counter()
    for word in words:
        x = decode(src, word)
        coverage.update(classes(x, dst))
        for mode in MODES:
            result = _pack(x, dst, mode, policy)
            data.extend(codec.pack(*result))
            flags[result.flags] += 1
            if (dst.layout != "fixed" and result.flags == 3
                    and result.bits & ((1 << (dst.width - 1)) - 1) == 1 << dst.m):
                coverage["UF_at_min_normal_results"] += 1
    meta = save_blob(root, f"scalar-{src.name}-{dst.name}-{policy}.gz", data)
    return dict(meta, src=src.name, dst=dst.name, policy=policy, records=len(words)*len(MODES),
                coverage=dict(coverage), flag_masks=dict(flags))


def scale_shard(root, dst, policy):
    # Every finite small source normalizes exactly to this many bits.
    # Ordinary outputs need only accept scaled MX inputs (INT8 is the widest).
    p = 11 if dst.mx else 8
    lo = -8 if dst.layout == "fixed" else dst.emin - dst.m - 2
    hi = dst.emax + 2
    codec = RECORD[(dst.width + 7) // 8]
    data = bytearray()

    def append(x):
        for mode in MODES:
            data.extend(codec.pack(*_pack(x, dst, mode, policy)))

    for neg, kind in ((False, "finite"), (True, "finite"), (False, "inf"), (True, "inf"),
                      (False, "qnan"), (False, "snan")):
        append(Number(neg, 0, 0, kind))
    data.extend(codec.pack(*Result(0, 0)) * len(MODES))  # poisoned destination scale
    for neg in (False, True):
        for e in range(lo, hi + 1):
            for sig in range(1 << (p - 1), 1 << p):
                append(Number(neg, sig, e - (p - 1)))
    meta = save_blob(root, f"scaled-{dst.name}-{policy}.gz", data)
    return dict(meta, dst=dst.name, policy=policy, precision=p, lo=lo, hi=hi,
                records=len(data)//codec.size)


def generate(root):
    words32 = fp32_words()
    word_data = b"".join(struct.pack("<I", w) for w in words32)
    inputs = save_blob(root, "fp32-inputs.gz", word_data)
    scalar, scaled = [], []
    for dst in FORMATS.values():
        for policy in dst.policies:
            for src in FORMATS.values():
                words = words32 if src.width == 32 else range(1 << src.width)
                scalar.append(scalar_shard(root, src, dst, policy, words))
            scaled.append(scale_shard(root, dst, policy))
        print(f"generated {dst.name}", flush=True)
    manifest = dict(schema="mx-reference-conversions-v1", mx_revision="1.0",
                    modes=MODES, formats={k: vars(v) for k, v in FORMATS.items()},
                    fp32_inputs=dict(inputs, count=len(words32)), scalar=scalar, scaled=scaled)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path(__file__).with_name("vectors"))
    output = parser.parse_args().output.resolve()
    if output.exists():
        parser.error("choose a new directory, or use the existing corpus")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".generate-") as tmp:
        stage = Path(tmp) / "corpus"
        stage.mkdir()
        generate(stage)
        stage.rename(output)
