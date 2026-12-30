# Small float vectors

**Two inputs, the same result bits, different flags.** Convert BF16 to
IEEE-style E4M3, rounding to nearest with ties to even. A testbench that
checks only the result word cannot distinguish these cases.

| BF16 input | Result | Flags (hex) |
|---|---|---|
| `3c70` | `08` | `03` underflow and inexact |
| `3c78` | `08` | `01` inexact |

## Prior work and scope

The [RISC-V BF16 underflow rule](https://docs.riscv.org/reference/isa/v20250508/unpriv/bfloat16.html)
explains why this happens. [TestFloat](https://www.jhauser.us/arithmetic/TestFloat.html)
generates values and flags for standard binary formats.
[An FP8 SoftFloat extension](https://doi.org/10.3390/electronics14193924)
supports five exception flags. [VeriFloat](https://github.com/yeoshuyi/VeriFloat)
offers custom formats, flags and test-vector tools.
[Golden Ruler](https://arxiv.org/abs/2606.09686v3) provides encoding packs.
[FLoPS](https://arxiv.org/abs/2602.15965) and
[FloatLib](https://arxiv.org/abs/2609.19352) give prior Lean treatments.
[FloatLib's tests](https://github.com/lean-dojo/FloatLib/blob/main/tests/EXTERNAL.md)
include exhaustive widening conversions. We found no matching count of
missed UF flags over the specific cross-product below. We make no priority
claim for the rounding rule, exact arithmetic or vector generation.

This package gives a hardware verification engineer a compact set of
underflow tests and an offline source of expected words and flags.
The [note](paper.pdf) gives the proof and the [format guide](FORMAT.md)
specifies the profiles. The test data include both IEEE-style and
finite-range E4M3. Choose the one your hardware implements.

In this suite UF requires **tininess after rounding** and an inexact stored result.
IEEE 754 permits testing before or after rounding for binary operations. RISC-V
selects after rounding. OCP FP8 does not require exception flags.
The [profile choices](FORMAT.md#standards-and-profile-choices) below
the encoding table explain which settings the count assumes.

## Reproduce

With Python 3.10+ (standard library) and Lean 4.19.0 on PATH, run

```sh
sh check.sh
```

Python alone can run `python3 -B check.py`. It compares **every stored
answer** with an independent rational implementation, checks both censuses,
and tests the integer reference on selected rows. `sh check.sh --full`
also rebuilds the conversion payloads in a temporary directory, recomputes
every arithmetic answer with the integer reference and runs extra lookup
tests. No SoftFloat, network, Mathlib, compiler for C or RTL simulator is
needed. Install the specified Lean version beforehand.

## Exact conversion count

For each of ten input layouts of at most 16 bits, take every raw word,
each of 13 destination and policy choices, six modes and every scale byte
at each MX endpoint. Include both poison and unity scales. Count one
request per setting even when the numeric answers agree. FP32 can be a
destination. Its sampled **inputs** are outside the census.

| Endpoints using MX | Requests | Min-normal results with UF | Cases in edge.csv |
|---|---:|---:|---:|
| Neither | 3,947,520 | 1,216 | 16 |
| One | 1,623,908,352 | 415,244 | 132 |
| Both | 2,868,903,936 | 715,394 | 120 |
| **Total** | **4,496,759,808** | **1,131,854** | **268** |

[edge.csv](edge.csv) has one input for each source, destination, policy and
mode with a miss. A miss means that using a subnormal-or-zero result and
inexactness as the entire underflow test would suppress a flag required by this profile.
[counts.csv](counts.csv) includes every zero cell too. Its six mode columns
are miss counts. RNE and RMM each give 305,346, RDN and RUP each give
260,581, and RTZ and ROD give zero. `python3 -B census.py --write` rebuilds
the CSVs. The count is exhaustive by grouping. It is not a run of 4.5 billion
hardware operations.

## Use the data

```sh
python3 -B replay.py bf16 3c70 fpnew_e4m3 RNE
python3 -B replay.py bf16 3c78 fpnew_e4m3 RNE
python3 -B replay.py fp16 all bf16 RNE
python3 -B replay.py mx_e5m2 3c mx_e4m3 RNE --src-scale 80 --dst-scale 7e --policy OVF
python3 -B stream.py division-fpnew_e4m3 --index 1 --mode RNE
python3 -B stream.py dots-boundaries --index 0 --mode RUP
```

`replay.py` reads stored conversions. Single queries print hexadecimal
result and flags. Streams prepend the input word. `stream.py` emits
arithmetic cases in JSON Lines with decimal raw words. See `--help` for
the available files. For arbitrary inputs, use the integer reference.

```python
from reference import FORMATS, convert, multiply, divide
h, b = FORMATS["fp16"], FORMATS["bf16"]
assert convert(b, 0x3c70, FORMATS["fpnew_e4m3"]) == (0x08, 3)
assert multiply(h, 0x8000, 0x3c00) == (0x8000, 0)
assert divide(b, 0x3f80, 0) == (0x7f80, 8)
```

## Checks and limits

* The integer packer uses quotient and remainder. `oracle.py` and
  `dot_rational.py` compare rational values with adjacent codes.
  `census.py` reverses the indexed table. `intervals.py` counts the raw
  inputs by interval searches without reading any vector or reference code.
* [Seam.lean](Seam.lean) proves the six-mode two-grid criterion, the
  binade inequalities and floor bounds. Lean evaluates the request count
  and both finite miss sums with kernel reduction. The model-to-format
  mapping, the enumeration of encodings, the scale multiplicities, table
  compression, Python and the hardware are outside the formal proof.
  There is no native decision procedure in the file.
* The exceptions, poison behavior, single rounding of dot products and
  extra modes are explicit choices of this suite. Verify compatibility
  before treating differences as defects. Wide binary arithmetic uses
  selected pairs. Lookup indexing is sampled in tests. No device error
  rate, timing claim or certification follows.

## Authorship and reuse

GitHub user dIHlHIb. Proofs, programs and text were produced with heavy use
of AI systems. An independent AI review re-derived the proof and checked
the counts with a separate computation. No human expert or journal has
reviewed this work. Code and data are MIT licensed. Text is CC BY 4.0.
See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
