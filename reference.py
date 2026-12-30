"""Exact integer and rational arithmetic. Public operations return Result(bits, flags)."""
from dataclasses import dataclass
from typing import NamedTuple

MODES = ("RNE", "RTZ", "RDN", "RUP", "RMM", "ROD")
NV, DZ, OF, UF, NX = 16, 8, 4, 2, 1
UNITY = 127


@dataclass(frozen=True)
class Format:
    name: str
    width: int
    m: int
    bias: int
    top: int                # largest positive finite encoding
    layout: str             # ieee, last_nan, finite, or fixed
    mx: bool

    @property
    def policies(self):
        if not self.mx:
            return ("IEEE",)
        return ("SAT", "OVF") if self.layout in ("ieee", "last_nan") else ("SAT",)

    @property
    def emin(self):
        return 1 - self.bias

    @property
    def emax(self):
        return 0 if self.layout == "fixed" else (self.top >> self.m) - self.bias


FORMATS = {f.name: f for f in (
    Format("fp16", 16, 10, 15, 0x7bff, "ieee", False),
    Format("bf16", 16, 7, 127, 0x7f7f, "ieee", False),
    Format("fpnew_e5m2", 8, 2, 15, 0x7b, "ieee", False),
    Format("fpnew_e4m3", 8, 3, 7, 0x77, "ieee", False),
    Format("mx_e5m2", 8, 2, 15, 0x7b, "ieee", True),
    Format("mx_e4m3", 8, 3, 7, 0x7e, "last_nan", True),
    Format("mx_e3m2", 6, 2, 3, 0x1f, "finite", True),
    Format("mx_e2m3", 6, 3, 1, 0x1f, "finite", True),
    Format("mx_e2m1", 4, 1, 1, 0x07, "finite", True),
    Format("mx_int8", 8, 0, 0, 0x7f, "fixed", True),
    Format("fp32", 32, 23, 127, 0x7f7fffff, "ieee", False),
)}


class Number(NamedTuple):
    """Exact magnitude n * 2**power. Negative zero has negative=True and n=0."""
    negative: bool
    n: int
    power: int
    kind: str = "finite"


class Result(NamedTuple):
    bits: int
    flags: int


def _scale(fmt, byte):
    if not isinstance(byte, int) or not 0 <= byte <= 255 or (not fmt.mx and byte != UNITY):
        raise ValueError(f"invalid scale {byte} for {fmt.name}")


def decode(fmt, bits, scale=UNITY):
    _scale(fmt, scale)
    if not isinstance(bits, int) or not 0 <= bits < 1 << fmt.width:
        raise ValueError(f"invalid {fmt.name} encoding {bits}")
    if scale == 255:
        return Number(False, 0, 0, "qnan")
    signbit = 1 << (fmt.width - 1)
    neg = bool(bits & signbit)
    if fmt.layout == "fixed":
        return Number(neg, (256 - bits) if neg else bits, scale - UNITY - 6)
    mag = bits & (signbit - 1)
    ef = mag >> fmt.m
    frac = mag & ((1 << fmt.m) - 1)
    if mag > fmt.top:
        if fmt.layout == "last_nan":
            kind = "qnan"
        elif not frac:
            kind = "inf"
        else:
            kind = "qnan" if frac >> (fmt.m - 1) else "snan"
        return Number(neg, 0, 0, kind)
    sig = (1 << fmt.m) + frac if ef else frac
    return Number(neg, sig, max(1, ef) - fmt.bias - fmt.m + scale - UNITY)


def _units(n, shift, neg, mode, denominator=1):
    """Round a positive magnitude n / (denominator * 2**shift), using the sign for directed modes."""
    if shift <= 0:
        n <<= -shift
        if denominator == 1:
            return n, False
    else:
        denominator <<= shift
    whole, rem = divmod(n, denominator)
    if not rem:
        return whole, False
    if mode in ("RNE", "RMM"):
        twice = rem * 2
        increment = twice > denominator or (twice == denominator and (mode == "RMM" or whole & 1))
    elif mode == "ROD":
        increment = not (whole & 1)
    else:
        increment = (mode == "RDN" and neg) or (mode == "RUP" and not neg)
    return whole + int(bool(increment)), True


def _nan(fmt, invalid):
    if fmt.layout in ("fixed", "finite"):
        return Result(fmt.top, NV)
    bits = fmt.top + 1
    if fmt.layout == "ieee":
        bits += 1 << (fmt.m - 1)
    return Result(bits, NV if invalid else 0)


def _limit(fmt, policy, neg, mode, infinite):
    sign = int(neg) << (fmt.width - 1)
    if fmt.layout == "fixed":
        return Result(128 if neg else 127, NV)
    flags = 0 if infinite else OF | NX
    if policy == "OVF" and fmt.layout == "last_nan":
        return Result(fmt.top + 1, flags)
    goes_to_inf = (infinite or policy == "OVF" or mode in ("RNE", "RMM")
                   or (mode == "RDN" and neg) or (mode == "RUP" and not neg))
    mag = fmt.top + int(policy != "SAT" and goes_to_inf)
    return Result(sign | mag, flags)


def _pack(x, fmt, mode, policy, denominator=1):
    """Pack x / denominator; a finite caller supplies a positive integer divisor."""
    neg, n, power, kind = x
    if kind in ("snan", "qnan"):
        return _nan(fmt, kind == "snan")
    if kind == "inf":
        return _limit(fmt, policy, neg, mode, True)
    if fmt.layout == "fixed":
        q, lost = _units(n, -6 - power, neg, mode, denominator)
        if q > (128 if neg else 127):
            return _limit(fmt, policy, neg, mode, False)
        return Result((-q if neg else q) & 255, NX if lost else 0)
    sign = int(neg) << (fmt.width - 1)
    if not n:
        return Result(sign, 0)
    exponent = n.bit_length() - denominator.bit_length()
    if denominator != 1:
        # Test n/d against the binary order suggested by the bit lengths.
        exponent -= (n << max(-exponent, 0)) < (denominator << max(exponent, 0))
    exponent += power
    binade = max(exponent, fmt.emin)
    q, lost = _units(n, binade - fmt.m - power, neg, mode, denominator)
    # The addition also packs the carry at a binade or subnormal/normal boundary.
    code = ((binade + fmt.bias - 1) << fmt.m) + q
    if code > fmt.top:
        return _limit(fmt, policy, neg, mode, False)
    flags = NX if lost else 0
    if lost and exponent < fmt.emin:
        unbounded, _ = _units(n, exponent - fmt.m - power, neg, mode, denominator)
        if exponent + int(unbounded == 2 << fmt.m) < fmt.emin:
            flags |= UF
    return Result(sign | code, flags)


def _controls(fmt, mode, policy):
    policy = fmt.policies[0] if policy is None else policy
    if mode not in MODES or policy not in fmt.policies:
        raise ValueError(f"invalid {fmt.name} controls {mode}/{policy}")
    return policy


def convert(src, bits, dst, mode="RNE", policy=None, src_scale=UNITY, dst_scale=UNITY):
    """Convert raw encodings, with optional E8M0 scale bytes on MX operands."""
    policy = _controls(dst, mode, policy)
    _scale(dst, dst_scale)
    x = decode(src, bits, src_scale)
    if dst_scale == 255:
        return Result(0, 0)  # deterministic ignored element for a poisoned output block
    return _pack(Number(x.negative, x.n, x.power + UNITY - dst_scale, x.kind), dst, mode, policy)


def quantize_block(src, words, dst, mode="RNE", policy=None):
    """Choose a v1.0 shared scale and return (scale byte, 32 element Results)."""
    words = tuple(words)
    if len(words) != 32 or src.mx or not dst.mx:
        raise ValueError("expected 32 scalar inputs and an MX destination")
    _controls(dst, mode, policy)
    values = [decode(src, bits) for bits in words]
    if any(x.kind != "finite" for x in values):
        scale = 255
    else:
        exponents = [x.power + x.n.bit_length() - 1 for x in values if x.n]
        scale = max(0, min(254, UNITY + max(exponents) - dst.emax)) if exponents else 0
    return scale, [convert(src, bits, dst, mode, policy, dst_scale=scale) for bits in words]


def dequantize_block(src, scale, words, dst, mode="RNE"):
    """Expand 32 MX elements with one shared scale into ordinary floating results."""
    words = tuple(words)
    if len(words) != 32 or not src.mx or dst.mx:
        raise ValueError("expected a 32-element MX block and ordinary destination")
    return [convert(src, bits, dst, mode, src_scale=scale) for bits in words]


def _product(x, y):
    sign = x.negative ^ y.negative
    kinds = (x.kind, y.kind)
    if "snan" in kinds or "qnan" in kinds:
        return Number(sign, 0, 0, "snan" if "snan" in kinds else "qnan")
    if "inf" in kinds:
        invalid = any(v.kind == "finite" and v.n == 0 for v in (x, y))
        # The signaling token carries the invalid exception into the final pack.
        return Number(sign, 0, 0, "snan" if invalid else "inf")
    return Number(sign, x.n * y.n, x.power + y.power)


def multiply(fmt, a, b, mode="RNE"):
    """Same-format FMUL. Preserve the XOR sign even for an exact zero."""
    if fmt.mx:
        raise ValueError("multiplication requires an ordinary scalar format")
    _controls(fmt, mode, None)
    return _pack(_product(decode(fmt, a), decode(fmt, b)), fmt, mode, "IEEE")


def dot(fmt_a, a, fmt_b, b, dst, acc, mode="RNE", *, scale_a=UNITY, scale_b=UNITY):
    """One final rounding of sum_i(a[i] * b[i]) + acc. acc uses dst's encoding."""
    if dst.mx:
        raise ValueError("expected an ordinary floating accumulator and destination")
    _controls(dst, mode, None)
    a, b = tuple(a), tuple(b)
    if not a or len(a) != len(b):
        raise ValueError("expected two nonempty vectors of equal length")
    terms = [decode(dst, acc)]
    for aw, bw in zip(a, b):
        terms.append(_product(decode(fmt_a, aw, scale_a), decode(fmt_b, bw, scale_b)))
    inf_signs = {t.negative for t in terms if t.kind == "inf"}
    invalid = len(inf_signs) == 2 or any(t.kind == "snan" for t in terms)
    if invalid or any(t.kind == "qnan" for t in terms):
        return _nan(dst, invalid)
    if inf_signs:
        return _pack(Number(inf_signs.pop(), 0, 0, "inf"), dst, mode, "IEEE")
    power = min(t.power for t in terms)
    total = sum((-t.n if t.negative else t.n) << (t.power - power) for t in terms)
    neg = total < 0
    if not total:
        signs = {t.negative for t in terms}
        neg = signs.pop() if len(signs) == 1 else mode == "RDN"
    return _pack(Number(neg, abs(total), power), dst, mode, "IEEE")


def mx_dot(fmt_a, a, scale_a, fmt_b, b, scale_b, dst, acc, mode="RNE"):
    a, b = tuple(a), tuple(b)
    if not fmt_a.mx or not fmt_b.mx or len(a) != 32 or len(b) != 32:
        raise ValueError("expected two 32-element MX blocks")
    return dot(fmt_a, a, fmt_b, b, dst, acc, mode, scale_a=scale_a, scale_b=scale_b)


def expanding_dot(src, a, b, c, d, dst, e, mode="RNE"):
    """ExSdotp: a*b + c*d + e."""
    return dot(src, (a, c), src, (b, d), dst, e, mode)


def divide(fmt, dividend, divisor, mode="RNE"):
    """Same-format scalar division with one exact quotient/remainder rounding."""
    if fmt.mx:
        raise ValueError("division requires an ordinary scalar format")
    _controls(fmt, mode, None)
    a, b = decode(fmt, dividend), decode(fmt, divisor)
    kinds = (a.kind, b.kind)
    if "snan" in kinds or "qnan" in kinds:
        return _nan(fmt, "snan" in kinds)
    sign = a.negative ^ b.negative
    sign_bit = int(sign) << (fmt.width - 1)
    zero_a, zero_b = a.kind == "finite" and a.n == 0, b.kind == "finite" and b.n == 0
    if (zero_a and zero_b) or kinds == ("inf", "inf"):
        return _nan(fmt, True)
    if a.kind == "inf" or zero_b:
        return Result(sign_bit | (fmt.top + 1), DZ if zero_b and a.kind == "finite" else 0)
    if zero_a or b.kind == "inf":
        return Result(sign_bit, 0)
    return _pack(Number(sign, a.n, a.power - b.power), fmt, mode, "IEEE", b.n)


MINMAX_PROFILES = ("riscv_f2p2", "xuantie_pre_f2p2")


def _numeric_key(fmt, x):
    """Order finite dyadics in min-subnormal units, retaining the zero sign."""
    if x.kind == "inf":
        return (-1 if x.negative else 1, 0, 0)
    magnitude = x.n << (x.power - fmt.emin + fmt.m)
    return (0, -magnitude if x.negative else magnitude, -int(x.negative))


def _minmax(fmt, a, b, profile, select):
    if fmt.mx or profile not in MINMAX_PROFILES:
        raise ValueError("expected an ordinary format and a named min/max profile")
    x, y = decode(fmt, a), decode(fmt, b)
    nx, ny = x.kind in ("snan", "qnan"), y.kind in ("snan", "qnan")
    signaling = "snan" in (x.kind, y.kind)
    if (nx and ny) or (profile == "xuantie_pre_f2p2" and signaling):
        return _nan(fmt, signaling)
    if nx or ny:
        return Result(b if nx else a, NV if signaling else 0)
    return Result(select((_numeric_key(fmt, x), a), (_numeric_key(fmt, y), b))[1], 0)


def fmin(fmt, a, b, profile="riscv_f2p2"):
    """Select the smaller number under the named scalar profile."""
    return _minmax(fmt, a, b, profile, min)


def fmax(fmt, a, b, profile="riscv_f2p2"):
    """Select the larger number under the named scalar profile."""
    return _minmax(fmt, a, b, profile, max)


# Binary64 is also the interchange format for directed integer-conversion cases.
BINARY64 = Format("fp64", 64, 52, 1023, 0x7fefffffffffffff, "ieee", False)
INTEGER_TYPES = {"W": (32, True), "WU": (32, False), "L": (64, True), "LU": (64, False)}


def _integer_type(kind):
    if kind not in INTEGER_TYPES:
        raise ValueError(f"invalid integer type {kind}")
    return INTEGER_TYPES[kind]


def integer_writeback(payload, kind, xlen):
    """Return the unsigned XLEN register image for the raw integer result."""
    width, _ = _integer_type(kind)
    if xlen not in (32, 64) or width > xlen:
        raise ValueError(f"{kind} is unavailable for XLEN={xlen}")
    if not isinstance(payload, int) or not 0 <= payload < 1 << width:
        raise ValueError(f"invalid {kind} payload {payload}")
    if width < xlen and payload >> (width-1):
        return payload + (1 << xlen) - (1 << width)
    return payload


def float_to_int(fmt, bits, kind, mode="RNE"):
    """One rounding to an integer, then clipping. Result.bits is the raw payload."""
    width, signed = _integer_type(kind)
    if fmt.mx or mode not in MODES:
        raise ValueError("expected an ordinary float and a deterministic rounding mode")
    x = decode(fmt, bits)
    low = -(1 << (width-1)) if signed else 0
    high = (1 << (width-int(signed))) - 1
    mask = (1 << width)-1
    if x.kind != "finite":
        endpoint = low if x.kind=="inf" and x.negative else high
        return Result(endpoint & mask, NV)
    magnitude, inexact = _units(x.n, -x.power, x.negative, mode)
    rounded = -magnitude if x.negative else magnitude
    if not low <= rounded <= high:
        return Result(min(high,max(low,rounded)) & mask, NV)
    return Result(rounded & mask, NX if inexact else 0)


def int_to_float(kind, payload, fmt, mode="RNE"):
    """Interpret the raw two's-complement or unsigned input, then round once."""
    width, signed = _integer_type(kind)
    if fmt.mx or mode not in MODES or not isinstance(payload,int) or not 0 <= payload < 1<<width:
        raise ValueError("invalid integer payload, floating destination or rounding mode")
    negative = signed and bool(payload >> (width-1))
    magnitude = (1<<width)-payload if negative else payload
    return _pack(Number(negative, magnitude, 0), fmt, mode, "IEEE")
