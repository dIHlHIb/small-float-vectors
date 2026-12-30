"""Offline replay. Compare every stored answer with an independent arithmetic implementation."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
import struct
import time
import unittest

import census
from dot_rational import Q, SPEC, Term, decoded, pow2
import oracle
import reference as ref
from replay import Corpus
from stream import INDEX, INTS, FLOATS, PROFILES, rows


def compare(label, i, stored, expected):
    if stored != expected:
        raise ValueError(f"{label} row {i}: stored {stored}, computed {expected}")


def normalized(p, lo, hi):
    yield Term(Q(0), False)
    yield Term(Q(0), True)
    yield Term(Q(0), False, "inf")
    yield Term(Q(0), True, "inf")
    yield Term(Q(0), False, "qnan")
    yield Term(Q(0), False, "snan")
    yield None
    for neg in (False,True):
        for e in range(lo,hi+1):
            step = pow2(e-p+1)*(-1 if neg else 1)
            for n in range(1 << (p-1), 1 << p):
                yield Term(n*step,neg)


def check_blob(c, meta, terms):
    dst = meta["dst"]
    w = SPEC[dst][0]
    fmt = {4:"B",6:"B",8:"B",16:"H",32:"I"}[w]
    codec = struct.Struct("<"+(fmt+"B")*6)
    blob = c.read(meta)
    assert len(blob) == codec.size*meta["records"]//6
    for i,x in enumerate(terms):
        expected = [(0,0)]*6 if x is None else oracle.encode(x,dst,meta["policy"])
        stored = codec.unpack_from(blob,i*codec.size)
        compare(meta["file"],i,stored[::2],tuple(k for k,_ in expected))
        compare(meta["file"],i,stored[1::2],tuple(f for _,f in expected))
    assert (i+1)*6 == meta["records"]
    return meta["records"]


def conversions(c, full):
    from generate import fp32_words
    assert c.fp32 == fp32_words() and len(c.fp32)==22070
    assert c.modes == list(ref.MODES) == ["RNE","RTZ","RDN","RUP","RMM","ROD"]
    assert c.formats == {k:vars(f) for k,f in ref.FORMATS.items()}
    assert set(c.formats)==set(SPEC)-{"fp64"}
    assert len(c.scalar)==len(c.manifest["scalar"])==143
    assert len(c.scaled)==len(c.manifest["scaled"])==13
    direct = scaled = 0
    for d,p in c.scaled:
        dst = ref.FORMATS[d]
        s = c.scaled[d,p]
        assert p in dst.policies
        prec,lo,hi = s["precision"],s["lo"],s["hi"]
        assert prec == (11 if dst.mx else 8)
        assert lo == (-8 if d=="mx_int8" else dst.emin-dst.m-2)
        assert hi == dst.emax+2
        scaled += check_blob(c,s,normalized(prec,lo,hi))
        for name, f in ref.FORMATS.items():
            words = c.fp32 if name=="fp32" else range(1<<f.width)
            t = c.scalar[name,d,p]
            direct += check_blob(c,t,(decoded(name,w) for w in words))
    print(f"rational conversion check: {direct:,} direct and {scaled:,} scaled results",flush=True)
    assert (direct,scaled)==(12056148,2935842)
    if full:
        import tempfile
        import generate
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as path:
            generate.generate(Path(path))
            other = Corpus(path)
            assert c.fp32==other.fp32
            for old,new in ((c.scalar,other.scalar),(c.scaled,other.scaled)):
                assert old.keys()==new.keys()
                for k in old:
                    assert c.read(old[k])==other.read(new[k]),k
        print("regenerated all conversion bytes",flush=True)


def lookups(c,full):
    rng = Random(0xC0DE)
    n = 0
    for src in ref.FORMATS.values():
        if src.width>16:
            continue
        for dst in ref.FORMATS.values():
            for p in dst.policies:
                def probe(w,a,b,m):
                    key = (src.name, w, dst.name, m, p, a, b)
                    result = ref.convert(src,w,dst,m,p,a,b)
                    compare(key,0,c.lookup(*key),tuple(result))
                for i in range(256):
                    a = i if src.mx else 127
                    b = (73*i+1)%256 if dst.mx else 127
                    probe(rng.getrandbits(src.width),a,b,ref.MODES[i%6])
                    n += 1
                if src.mx and dst.mx:
                    probe(1,255,255,"RNE")
                    n += 1
                if full:
                    for w in range(1<<src.width):
                        probe(w,104 if src.mx else 127,130 if dst.mx else 127,ref.MODES[w%6])
                        n += 1
    print(f"{n:,} lookup probes",flush=True)


def primary(name, r):
    group, spec = name.split("-")
    formats = dict(ref.FORMATS,fp64=ref.BINARY64)
    a = r["a"]
    if group=="dots":
        x,y = formats[r["fa"]],formats[r["fb"]]
        if r["mod"]:
            assert not x.mx and r["mod"]==1
            a = [w^(1<<(x.width-1)) for w in a]
        return [ref.dot(x,a,y,r["b"],formats[r["dst"]],r["acc"],m,
                        scale_a=r["sa"],scale_b=r["sb"]) for m in ref.MODES]
    if group=="integer":
        direction,k = spec.split("_",1)
        if direction=="f2i":
            return [ref.float_to_int(formats[k],a,d,m) for d in INTS for m in ref.MODES]
        return [ref.int_to_float(k,a,formats[d],m) for d in FLOATS for m in ref.MODES]
    f = formats[spec]
    if group=="minmax":
        return [fn(f,a,r["b"],p) for p in PROFILES for fn in (ref.fmin,ref.fmax)]
    op = ref.multiply if group=="multiply" else ref.divide
    return [op(f,a,r["b"],m) for m in ref.MODES]


def arithmetic(full):
    totals = Counter()
    assert len(INDEX)==28
    for name in INDEX:
        group, spec = name.split("-")
        for r in rows(name):
            i = r["i"]
            if spec.startswith("fpnew"):
                assert i == 256*r["a"]+r["b"] and INDEX[name]["inputs"]==65536
            if spec=="exhaustive":
                a,c = r["a"]
                b,d = r["b"]
                assert i//3 == 4096*a+256*b+16*c+d
                assert r["acc"] == [0,32768,15360][i%3]
                assert r["fa"]==r["fb"]=="mx_e2m1" and r["dst"]=="fp16"
                assert (r["sa"],r["sb"],r["mod"])==(127,127,0)
            if spec.startswith("f2i_") and spec[4:] in FLOATS[:4]:
                assert i==r["a"] and INDEX[name]["inputs"]==1<<SPEC[spec[4:]][0]
            stored = list(map(tuple,r["r"]))
            compare(name,i,stored,oracle.answers(name,r))
            if full or i%257==0:
                compare(name,i,stored,primary(name,r))
            totals[group] += len(stored)
    print("independent arithmetic check",dict(totals),f"total {sum(totals.values()):,}",flush=True)
    assert sum(totals.values())==7193938


def main():
    if not __debug__:
        raise SystemExit("Run Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true",help="also regenerate all answers with reference.py")
    opt = parser.parse_args()
    start = time.monotonic()
    tests = unittest.defaultTestLoader.discover(str(Path(__file__).parent),pattern="test_*.py")
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    c = Corpus()
    assert census.run(c)==(4496759808,1131854,268)
    lookups(c,opt.full)
    conversions(c,opt.full)
    arithmetic(opt.full)
    print(f"PASS in {time.monotonic()-start:.2f} seconds")


if __name__=="__main__":
    main()
