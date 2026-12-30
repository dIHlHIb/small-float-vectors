"""Count conversions missed by checking tininess only on the delivered bits."""
from collections import defaultdict
from functools import lru_cache
import csv
import io
from pathlib import Path

from replay import Corpus
from reference import FORMATS, MODES, convert, decode

HERE = Path(__file__).parent


@lru_cache(None)
def by_significand(source, precision):
    """Binade and raw word for each (sign, left-aligned significand)."""
    groups = defaultdict(list)
    for word in range(1 << source.width):
        x = decode(source, word)
        if not x.n:
            continue
        length = x.n.bit_length()
        assert length <= precision
        groups[x.negative, x.n << (precision-length)].append((x.power+length-1, word))
    return groups


def scales(src, dst, delta):
    """Count sa - sb = delta, and give the first pair. Exclude poison."""
    a, b = (0,254) if src.mx else (127,127)
    c, d = (0,254) if dst.mx else (127,127)
    lo, hi = max(a, c+delta), min(b, d+delta)
    return max(0, hi-lo+1), lo, lo-delta


def hits(c, shard, dst):
    if dst.layout == "fixed":
        return
    size = (dst.width+7)//8 + 1
    blob = c.read(shard)
    sign = 1 << (dst.width-1)
    for k, flags in enumerate(blob[size-1::size]):
        if flags == 3:
            bits = int.from_bytes(blob[k*size:(k+1)*size-1], "little")
            if bits % sign == 1 << dst.m:
                yield k//6, k%6, bits


def counted(c):
    table = {}
    witnesses = {}
    for dst in FORMATS.values():
        for policy in dst.policies:
            shard = c.scaled[dst.name,policy]
            p, lo, hi = (shard[k] for k in ("precision","lo","hi"))
            base = 1 << (p-1)
            special = list(hits(c,shard,dst))
            for src in FORMATS.values():
                if src.width > 16:
                    continue
                key = src.name, dst.name, policy
                requests = 1 << (src.width + 8*src.mx + 8*dst.mx)
                nums = [0]*6
                if not (src.mx or dst.mx):
                    for word, j, bits in hits(c,c.scalar[key],dst):
                        nums[j] += 1
                        witnesses.setdefault((*key,j),(word,127,127,bits))
                else:
                    groups = by_significand(src,p)
                    for row, j, bits in special:
                        block, tail = divmod(row-7,base)
                        neg, offset = divmod(block,hi-lo+1)
                        # Neither clamped extreme can round to the minimum normal with UF.
                        assert neg in (0,1) and 0 < offset < hi-lo
                        for e, word in groups.get((bool(neg),base+tail),()):
                            n, a, b = scales(src,dst,lo+offset-e)
                            if n:
                                nums[j] += n
                                witnesses.setdefault((*key,j),(word,a,b,bits))
                table[key] = (requests, *nums)
    return table, witnesses


def as_csv(header, rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return out.getvalue()


def run(c, save=False):
    from intervals import independent
    table, witnesses = counted(c)
    other = independent()
    assert table.keys() == other.keys()
    for key in table:
        if table[key] != other[key]:
            raise ValueError((key, table[key], other[key]))
    rows = []
    for (s,d,p,j),(w,a,b,bits) in sorted(witnesses.items()):
        m = MODES[j]
        assert c.lookup(s,w,d,m,p,a,b) == (bits,3)
        assert convert(FORMATS[s],w,FORMATS[d],m,p,a,b) == (bits,3)
        rows.append((s,d,p,m,f"{w:x}",f"{a:02x}",f"{b:02x}",f"{bits:x}","03"))
    header = ["src","dst","policy"]
    files = {
        "counts.csv": as_csv(header+["requests_per_mode",*MODES],
                             [(*k,*v) for k,v in sorted(table.items())]),
        "edge.csv": as_csv(header+["mode","word_hex","sa_hex","sb_hex","result_hex","flags_hex"], rows)
    }
    for name, contents in files.items():
        if save:
            (HERE/name).write_bytes(contents.encode())
        else:
            assert (HERE/name).read_text() == contents, name
    n,*by_mode = map(sum, zip(*table.values()))
    print(f"{6*n:,} conversion requests, {sum(by_mode):,} delivered normal with UF")
    print("misses by mode", dict(zip(MODES,by_mode)), "witnesses",len(rows))
    return (6*n,sum(by_mode),len(rows))


if __name__ == "__main__":
    import argparse
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--write", action="store_true", help="rebuild both CSV files")
    run(Corpus(), args.parse_args().write)
