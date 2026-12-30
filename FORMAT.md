# Vector contract, version 1

All inputs and results are unsigned raw bits. The encodings draw on
[OCP MX 1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/),
[FPnew](https://github.com/pulp-platform/cvfpu/blob/35cb37e0c604b46bf6b62c0c91b05a60ed7c9cd3/src/fpnew_pkg.sv)
and [RISC-V BF16](https://docs.riscv.org/reference/isa/v20250508/unpriv/bfloat16.html).
These are mathematical profiles. An operation name does not imply that a particular core implements it.

| ID | exponent/fraction | largest positive code (hex) | layout | destination policies |
|---|---:|---:|---|---|
| fpnew_e5m2 | 5/2 | 7b | IEEE style | IEEE |
| fpnew_e4m3 | 4/3 | 77 | IEEE style | IEEE |
| fp16 | 5/10 | 7bff | IEEE style | IEEE |
| bf16 | 8/7 | 7f7f | IEEE style | IEEE |
| fp32 | 8/23 | 7f7fffff | IEEE style | IEEE |
| mx_e5m2 | 5/2 | 7b | IEEE style | SAT, OVF |
| mx_e4m3 | 4/3 | 7e | only magnitude 7f is NaN | SAT, OVF |
| mx_e3m2 | 3/2 | 1f | finite | SAT |
| mx_e2m3 | 2/3 | 1f | finite | SAT |
| mx_e2m1 | 2/1 | 7 | finite | SAT |
| mx_int8 | fixed | 7f | signed two's complement divided by 64 | SAT |

For floating codes the high bit gives the sign. With e exponent bits and m
fraction bits, the bias is 2^(e−1)−1. Field E and fraction F give magnitude
([E>0] + F/2^m) × 2^(max(E,1)−bias). IEEE-style all-ones exponents encode
infinity for F=0, otherwise a NaN with the top fraction bit set for quiet.
Floating zero retains its sign. MX E4M3 NaNs are quiet. MX INT8 includes −2.
Ordinary endpoints require scale 127. The MX byte s in 0..254 multiplies
by 2^(s−127). Conversion applies source scale divided by destination scale.
Destination 255 always yields zero bits and flags. Otherwise source 255
replaces the element by quiet NaN, ignoring even a signaling payload.

## Standards and profile choices

* For binary16 and binary32, [IEEE 754-2019](https://doi.org/10.1109/IEEESTD.2019.8766229)
  §7.5 lets implementers select before or after rounding consistently for
  binary operations, including conversions. We choose after rounding.
  RMM is optional for binary in §4.3. ROD is a suite extension.
  UF denotes the default **status flag**. An exact tiny result leaves it clear.
* [RISC-V BF16 §§23.3.2.5 and 23.3.2.6.1](https://docs.riscv.org/reference/isa/v20250508/unpriv/bfloat16.html)
  specifies after rounding and five modes. ROD is an extra mode here.
  The two ordinary FP8 profiles extend the same flag test to smaller
  IEEE-style layouts. Their names describe encodings, without claiming
  instruction support or conformance by any device.
* [OCP OFP8 1.0 §§5.1–5.2](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1)
  specifies RNE support and both overflow policies for the covered
  conversions from wider formats. It does not require exception flags.
  Our MX E5M2 NaN classification and canonical NaN choices are local.
* [OCP MX 1.0 §§5–6](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/)
  describes encoding, scaling and quantization. It supplies no UF test
  for FP8, FP6 or FP4. We use the same after-rounding flag test for all
  of them, including both FP8 policies. MX INT8 has no UF here. We use
  its optional −2 code. We choose the NaN conversions to FP6, FP4 and
  INT8 below. Scaled finite values beyond the binary32 range retain
  their exact mathematical values until conversion. Dot products use
  exact intermediates. MX leaves those range and precision choices open.

## Rounding and status

The order is RNE (nearest, ties even), RTZ (toward zero), RDN (toward
minus infinity), RUP (toward plus infinity), RMM (nearest, ties away),
ROD (truncate magnitude and force the low bit to one if inexact).
ROD follows [SoftFloat's odd mode](https://www.jhauser.us/arithmetic/SoftFloat-3/doc/SoftFloat.html).
For integer results it selects the closest odd integer when inexact.

Fresh flags in hex are invalid 10, division by zero 08, overflow 04,
underflow 02 and inexact 01. Exact subnormals are flag-free. The UF flag
requires inexactness and tininess after precision rounding with an
unbounded exponent. Use the stored grid separately for the result.
Finite floating overflow arises if rounding with no upper exponent limit
exceeds the destination maximum. It sets 05. IEEE returns infinity in
nearest or outward directions, maximum finite otherwise. SAT clamps.
OVF gives infinity for MX E5M2 and positive NaN for MX E4M3. Infinities
as inputs to floating conversions use the same saturation policy or
retain infinity under IEEE, with clear flags.

Canonical NaNs are positive with just the quiet fraction bit set in IEEE
layouts. A signaling input raises invalid. A NaN sent to a format without
NaNs gives positive maximum and invalid. Fixed or integer targets round
first and clip to the appropriate endpoint with invalid alone on overflow
or infinity. In-range discarded bits give 01. Flags and poison behavior
for MX are suite choices.

## Conversion records

[manifest](vectors/manifest.json) lists SHA-256 of the decompressed streams.
The word is little endian in the smallest whole byte width with zero padding,
followed by one flag byte. Each row contains six results in mode order.
143 direct files cover every input through 16 bits at unity scales, plus
22,070 FP32 samples per destination choice. Row number equals raw input
except for FP32, where `fp32-inputs.gz` holds the ordered 32-bit words.
The 13 indexed files store 2,935,842 answers, including unused rows.
Direct files store 12,056,148. Run `python3 -B generate.py rebuilt`
to generate both sets in a new directory.

For non-unity lookups use `replay.scale_index`. Rows 0..6 encode +0, −0,
+infinity, −infinity, quiet NaN, signaling NaN, poisoned output. For a
finite nonzero magnitude t × 2^q before scaling, let L be the bit length
of integer t. The stored precision p is 11 at MX outputs and 8 at ordinary
outputs from MX sources. Set B=2^(p−1), T=t × 2^(p−L) and clamp
q+L−1+sa−sb to [lo,hi] to get E. The index is

```text
7 + (sign*(hi-lo+1) + E-lo)*B + T-B
```

The smallest binade lies strictly below half a quantum, including its
largest significand. All lower positive magnitudes give the same inexact
zero or first step, including the same tininess flag for floating targets.
The largest binade starts above the first overflow point for both signs.
Higher values give the same flags and saturation or overflow words. These
facts justify clamping. Significand alignment discards no bits. FP32
sources with a non-unity destination scale require `reference.convert`.

## Other operations

[case index](cases/index.json) gives input and result counts and SHA-256
of decompressed JSON Lines. These files retain the inputs needed to
recompute every expectation. Each row has index i and array r of pairs
[result, flags]. Integers up to 64 bits require a lossless JSON reader.
`stream.py` expands the result array into separate transactions.

| Family | Stored answers | Input and result order |
|---|---:|---|
| multiply | 898,056 | a × b, six modes |
| division | 897,210 | a / b, six modes |
| minmax | 616,288 | min then max for each of two profiles |
| integer | 3,586,008 | destination first, then mode |
| dots | 1,196,376 | exact dot plus accumulator, six modes |

* For each scalar pair operation both ordinary FP8 layouts cover all
  65,536 ordered pairs at i=256a+b. FP16, BF16 and FP32 use selected
  special values, boundary cases and stratified pairs. Products and
  quotients have the XOR sign including zero. Invalid cases include zero
  times infinity, zero divided by zero and infinity divided by infinity.
  Finite nonzero divided by zero raises 08. A lone quiet NaN propagates
  quietly in these arithmetic operations.
* Min/max treats −0 as smaller than +0. In `riscv_f2p2` a single NaN
  yields the numeric operand. In `xuantie_pre_f2p2` a signaling NaN
  instead gives canonical NaN. Both profiles return canonical NaN for
  two NaNs and set invalid for any signaling NaN. There is no mode.
* Integer conversion has input a. W, WU, L, LU mean signed and unsigned
  32-bit, then signed and unsigned 64-bit. The float order is fpnew_e5m2,
  fpnew_e4m3, fp16, bf16, fp32, fp64 (IEEE binary64). All inputs through
  16 bits are included for float-to-integer. Wider inputs are selected.
  Signed integer results and inputs use two's complement.
* Dot rows compute (−1)^mod times the sum of lane products plus acc.
  Arrays a,b have formats fa,fb and scales sa,sb. The accumulator and
  result have format dst. Round only the final sum. Opposite infinite
  terms or any invalid product raise invalid. Like-signed zero terms
  preserve the sign. Exact cancellation or mixed zero signs give −0
  only in RDN. The exhaustive subset takes two unscaled MX E2M1 products
  a×b+c×d with FP16 accumulator +0, −0 or +1 at index
  3(4096a+256b+16c+d)+j for j=0,1,2. Other lengths and formats are sampled.
* `reference.py` also offers `quantize_block` and `dequantize_block` for
  32 lanes. The chosen scale is 127 plus the largest input magnitude
  exponent minus the destination maximum exponent, clamped to 0..254.
  The fixed-point target uses maximum exponent 0. Zero blocks select 0
  and any nonfinite input selects 255. These helpers have unit tests.
  The census concerns element conversion with supplied scales only.
