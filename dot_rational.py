"""Independent Fraction decoder and adjacent-codebook dot oracle. No generator/reference imports."""
from fractions import Fraction as Q
from functools import lru_cache
from typing import NamedTuple

# width, exponent width, trailing significand bits, bias, finite positive ceiling, kind
SPEC = {
    "fp16":(16,5,10,15,0x7bff,"ieee"), "bf16":(16,8,7,127,0x7f7f,"ieee"),
    "fp32":(32,8,23,127,0x7f7fffff,"ieee"), "fpnew_e5m2":(8,5,2,15,123,"ieee"),
    "fpnew_e4m3":(8,4,3,7,119,"ieee"), "mx_e4m3":(8,4,3,7,126,"lastnan"),
    "mx_e5m2":(8,5,2,15,123,"ieee"), "mx_e3m2":(6,3,2,3,31,"finite"),
    "mx_e2m3":(6,2,3,1,31,"finite"), "mx_e2m1":(4,2,1,1,7,"finite"),
    "mx_int8":(8,0,6,0,127,"int")
}


@lru_cache(maxsize=1024)
def pow2(e):
    return Q(1 << e) if e >= 0 else Q(1,1 << -e)


class Term(NamedTuple):
    value: Q
    negative: bool
    kind: str = "finite"


@lru_cache(maxsize=65536)
def decoded(fmt, word, scale=127):
    w,_,m,bias,top,layout = SPEC[fmt]
    if not (0 <= word < 1<<w and 0 <= scale <= 255):
        raise ValueError("encoding out of range")
    if not fmt.startswith("mx_") and scale != 127:
        raise ValueError("ordinary scale must be unity")
    if scale == 255:
        return Term(Q(0),False,"qnan")
    signbit = 1 << (w-1)
    neg,mag = bool(word & signbit), word % signbit
    if layout == "int":
        return Term((word-256*neg)*pow2(scale-133),neg)
    exp,frac = divmod(mag,1<<m)
    if mag > top:
        if layout == "lastnan":
            kind = "qnan"
        elif frac == 0:
            kind = "inf"
        else:
            kind = "snan" if frac < 1<<(m-1) else "qnan"
        return Term(Q(0),neg,kind)
    val = Q(frac,1<<m) + bool(exp)
    val *= pow2((exp or 1)-bias+scale-127)
    return Term(-val if neg else val,neg)


@lru_cache(maxsize=32768)
def times(x,y,mod):
    kinds = (x.kind,y.kind)
    neg = x.negative ^ y.negative ^ bool(mod)
    if "snan" in kinds or "qnan" in kinds:
        return Term(Q(0),neg,"snan" if "snan" in kinds else "qnan")
    if "inf" in kinds:
        invalid = any(t.kind=="finite" and t.value==0 for t in (x,y))
        return Term(Q(0),neg,"snan" if invalid else "inf")
    val = x.value*y.value
    return Term(-val if mod else val,neg)


def terms(row):
    pairs = zip(row["a"],row["b"],strict=True)
    return [times(decoded(row["fa"],a,row["sa"]),decoded(row["fb"],b,row["sb"]),row["mod"])
            for a,b in pairs] + [decoded(row["dst"],row["acc"])]


def endpoint(fmt,code):
    # Extended last lattice point is the next power of two beyond maximum finite.
    _,_,m,bias,top,_ = SPEC[fmt]
    if code == top+1:
        return pow2(1+(top>>m)-bias)
    return decoded(fmt,code).value


@lru_cache(maxsize=32768)
def bracket(fmt,x):
    """Locate x among monotone positive raw encodings and the virtual overflow point."""
    top = SPEC[fmt][4]
    if x >= endpoint(fmt,top+1):
        return top+1,Q(0),Q(0)
    low,high = 0,top+1
    while high-low > 1:
        mid = (high+low)//2
        if endpoint(fmt,mid) <= x:
            low = mid
        else:
            high = mid
    return low,endpoint(fmt,low),endpoint(fmt,high)


@lru_cache(maxsize=32768)
def rounded(fmt,total,mode):
    w,_,m,bias,top,_ = SPEC[fmt]
    neg = total<0
    sign = int(neg)<<(w-1)
    x = abs(total)
    low,left,right = bracket(fmt,x)
    away = (mode=="RDN" and neg) or (mode=="RUP" and not neg)
    if low <= top and x == left:
        return sign|low,0
    chosen = low
    if low <= top:
        if mode in ("RNE","RMM"):
            midpoint = (left+right)/2
            up = x>midpoint or (x==midpoint and (mode=="RMM" or low%2))
        else:
            up = away or (mode=="ROD" and low%2 == 0)
        chosen += int(bool(up))
    if chosen > top:
        inf = mode in ("RNE","RMM") or away
        return sign|(top+int(inf)),5
    mn,step = pow2(1-bias),pow2(1-bias-m)
    # In the preceding unbounded binade the gap to min-normal is step/2.
    if mode in ("RNE","RMM"):
        tiny = x < mn-step/4
    elif away:
        tiny = x <= mn-step/2
    else:
        tiny = x < mn
    return sign|chosen,3 if tiny else 1


def evaluate(ts,dst):
    """Compute once per input; retain zero sign separately from Fraction."""
    inf = {t.negative for t in ts if t.kind=="inf"}
    invalid = len(inf)>1 or any(t.kind=="snan" for t in ts)
    w,_,m,_,top,_ = SPEC[dst]
    special = None
    if invalid or any(t.kind=="qnan" for t in ts):
        special = (top+1+(1<<(m-1)),16 if invalid else 0)
    elif inf:
        special = ((int(inf.pop())<<(w-1))|top+1,0)
    if special is not None:
        return None,[special]*6
    signed_sum = sum((t.value for t in ts),Q(0))
    modes = ("RNE","RTZ","RDN","RUP","RMM","ROD")
    if signed_sum:
        return signed_sum,[rounded(dst,signed_sum,m) for m in modes]
    signs = {t.negative for t in ts}
    return signed_sum,[(int(signs=={True} or (len(signs)==2 and m=="RDN"))<<(w-1),0) for m in modes]
