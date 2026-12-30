"""Second census. No suite code, stored answers, mode dispatcher or scale index."""
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache

# trailing bits, smallest normal exponent, last positive finite code
FLOATS = {
    "fpnew_e4m3": (3,-6,119), "fpnew_e5m2": (2,-14,123),
    "fp16": (10,-14,31743), "bf16": (7,-126,32639),
    "mx_e4m3": (3,-6,126), "mx_e5m2": (2,-14,123),
    "mx_e3m2": (2,-2,31), "mx_e2m3": (3,0,31), "mx_e2m1": (1,0,7)
}
BINARY = list(FLOATS) + ["mx_int8"]
DEST = dict(FLOATS, fp32=(23,-126,0x7f7fffff))


def magnitudes(src, negative):
    # Return positive integers in units of one input quantum.
    if src == "mx_int8":
        return list(range(1,129 if negative else 128)), -6
    m, emin, top = FLOATS[src]
    p = 2**m
    values = list(range(1,p))
    for block in range(1, top//p+1):
        for i in range(p, min(2*p, top-(block-1)*p+1)):
            values.append(i * 2**(block-1))
    assert len(values) == top and values == sorted(values)
    return values, emin-m


@lru_cache(None)
def histogram(left, right):
    a = range(256) if left else [127]
    b = range(256) if right else [127]
    return len(a)*len(b), Counter(i-j for i in a for j in b if max(i,j)<255)


def independent():
    out = {}
    for src in BINARY:
        plus, unit = magnitudes(src,False)
        minus = magnitudes(src,True)[0] if src=="mx_int8" else plus
        width = 16 if src in ("fp16","bf16") else 4 if src=="mx_e2m1" else (
            6 if src in ("mx_e2m3","mx_e3m2") else 8)
        for dst in list(DEST)+["mx_int8"]:
            count, hist = histogram(src.startswith("mx"),dst.startswith("mx"))
            nearest = down = up = 0
            if dst != "mx_int8":
                m, emin, _ = DEST[dst]
                # Endpoints expressed in quarter-quanta of the destination.
                z = 4 * 2**m
                for delta, weight in hist.items():
                    k = emin-m-2-unit-delta
                    # Integer ceil of each threshold in source quanta. Both
                    # inequalities in [lower,upper) can use bisect_left.
                    def cut(y):
                        return y << k if k >= 0 else -((-y) >> -k)
                    low,mid,high = map(cut,(z-4,z-2,z-1))
                    for vals in (plus,minus):
                        nearest += weight*(bisect_left(vals,high)-bisect_left(vals,mid))
                    # Directed interval is open on the left, closed on the right.
                    def floor(y):
                        return y << k if k >= 0 else y >> -k
                    def directed(vals):
                        return bisect_right(vals,floor(z-2))-bisect_right(vals,floor(z-4))
                    down += weight*directed(minus)
                    up += weight*directed(plus)
            policies = ["IEEE"] if not dst.startswith("mx") else (
                ["SAT","OVF"] if dst in ("mx_e4m3","mx_e5m2") else ["SAT"])
            for p in policies:
                out[src,dst,p] = (2**width*count,nearest,0,down,up,nearest,0)
    return out
