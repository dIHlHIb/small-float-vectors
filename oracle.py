"""Independent exact oracle. Search the ordered codebook in units of the smallest step."""
from bisect import bisect_right
from functools import lru_cache
from dot_rational import SPEC, Q, decoded, pow2, times, terms, evaluate

SPEC["fp64"] = (64,11,52,1023,0x7fefffffffffffff,"ieee")
TYPES = {"W":(32,True),"WU":(32,False),"L":(64,True),"LU":(64,False)}


def coord(m, code):
    # Distance from zero in minimum subnormal units. Includes one virtual successor.
    e, f = divmod(code,1 << m)
    return ((1 << m)+f) << (e-1) if e else f


@lru_cache(None)
def book(m, top):
    return [coord(m,i) for i in range(top+2)]


def bracket(m, top, a):
    """Greatest nonnegative code at or below integral coordinate a."""
    if top < 65536:
        return bisect_right(book(m,top),a)-1
    l, h = 0, top+2
    while l+1 < h:
        k = (l+h)//2
        if coord(m,k) <= a:
            l = k
        else:
            h = k
    return l


def choices(k, left, right, neg):
    """Distances to adjacent codes, in common units. Called only off grid."""
    return (k+int(left>right or (left==right and k%2==1)), k, k+int(neg),
            k+int(not neg), k+int(left>=right), k|1)


def fixed(x, width, signed):
    cap = 1 << (width-int(signed))
    lo, hi = (-cap if signed else 0),cap-1
    if x.kind != "finite":
        y = lo if x.kind=="inf" and x.negative else hi
        return [(y % (1<<width),16)]*6
    a, den = abs(x.value.numerator), x.value.denominator
    k, rem = divmod(a,den)
    values = choices(k,rem,den-rem,x.negative) if rem else [k]*6
    out = []
    for v in values:
        v = -v if x.negative else v
        clipped = min(hi,max(lo,v))
        out.append((clipped % (1<<width),16 if v!=clipped else int(bool(rem))))
    return out


def encode(x, fmt, policy="IEEE"):
    """Six answers from rational x, with independent overflow and tininess cuts."""
    w,_,m,bias,top,layout = SPEC[fmt]
    if layout == "int":
        return fixed(x._replace(value=x.value*64),8,True)
    if x.kind.endswith("nan"):
        if layout == "finite":
            return [(top,16)]*6
        quiet = 0 if layout=="lastnan" else 1 << (m-1)
        return [(top+1+quiet,16 if x.kind=="snan" else 0)]*6
    neg = x.negative
    sign = int(neg) << (w-1)
    def overflow(j):
        if policy=="SAT":
            return sign+top
        if layout=="lastnan":
            return top+1
        inf = policy=="OVF" or x.kind=="inf" or j in (0,4,2 if neg else 3)
        return sign+top+int(inf)
    if x.kind=="inf":
        return [(overflow(j),0) for j in range(6)]
    a = abs(x.value.numerator) << (bias+m-1)
    den = x.value.denominator
    code = bracket(m,top,a//den)
    if code > top:
        return [(overflow(j),5) for j in range(6)]
    left = a - den*coord(m,code)
    if left == 0:
        return [(sign+code,0)]*6
    right = den*coord(m,code+1) - a
    gap = (den << m)-a
    near = 4*gap > den
    away = 2*gap >= den
    tiny = (near, gap>0, away if neg else gap>0, gap>0 if neg else away, near, gap>0)
    return [(sign+k,3 if tiny[j] else 1) if k<=top else (overflow(j),5)
            for j,k in enumerate(choices(code,left,right,neg))]


def pair(group, fmt, a, b):
    x,y = decoded(fmt,a), decoded(fmt,b)
    if group=="multiply":
        return encode(times(x,y,0),fmt)
    kinds = (x.kind,y.kind)
    nan = any(s.endswith("nan") for s in kinds)
    signaling = "snan" in kinds
    if group=="minmax":
        if nan:
            q = encode(x._replace(kind="snan" if signaling else "qnan"),fmt)[0]
            single = (b if x.kind.endswith("nan") else a, q[1])
            v = q if all(s.endswith("nan") for s in kinds) else single
            return [v,v]+([q,q] if signaling else [v,v])
        sign = 1 << (SPEC[fmt][0]-1)
        def order(bits):
            return ~bits if bits & sign else bits
        l,h = sorted([a,b],key=order)
        return [(l,0),(h,0)]*2
    assert group=="division"
    z = x._replace(negative=x.negative != y.negative)
    infx, infy = x.kind=="inf", y.kind=="inf"
    if nan:
        return encode(z._replace(kind="snan" if signaling else "qnan"),fmt)
    if (infx and infy) or (not infx and not infy and not x.value and not y.value):
        return encode(z._replace(kind="snan"),fmt)
    if infx or (not infy and not y.value):
        infinite = encode(z._replace(kind="inf"),fmt)[0][0]
        return [(infinite,0 if infx else 8)]*6
    return encode(z._replace(value=Q(0) if infy else x.value/y.value),fmt)


def answers(name, row):
    group, src = name.split("-")
    if group=="dots":
        return evaluate(terms(row),row["dst"])[1]
    a = row["a"]
    if group!="integer":
        return pair(group,src,a,row["b"])
    direction, kind = src.split("_",1)
    if direction=="f2i":
        return [r for width,signed in TYPES.values() for r in fixed(decoded(kind,a),width,signed)]
    from dot_rational import Term
    w,signed = TYPES[kind]
    val = a - (1<<w) if signed and a >= 1<<(w-1) else a
    x = Term(Q(val),val<0)
    return [r for f in ("fpnew_e5m2","fpnew_e4m3","fp16","bf16","fp32","fp64")
            for r in encode(x,f)]
