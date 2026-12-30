"""Replay stored arithmetic inputs as JSON lines. Input and output are unsigned raw words."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

CASES = Path(__file__).parent / "cases"
INDEX = json.loads((CASES / "index.json").read_bytes())
MODES = ("RNE", "RTZ", "RDN", "RUP", "RMM", "ROD")
INTS = ("W", "WU", "L", "LU")
FLOATS = ("fpnew_e5m2", "fpnew_e4m3", "fp16", "bf16", "fp32", "fp64")
PROFILES = ("riscv_f2p2", "xuantie_pre_f2p2")


def labels(name):
    group, spec = name.split("-")
    if group == "minmax":
        return [dict(profile=p,op=op) for p in PROFILES for op in ("min","max")]
    if group == "integer":
        dest = INTS if spec.startswith("f2i_") else FLOATS
        return [dict(dst=d,mode=m) for d in dest for m in MODES]
    return [dict(mode=m) for m in MODES]


def rows(name):
    meta = INDEX[name]
    size = len(labels(name))
    digest = hashlib.sha256()
    n = 0
    with gzip.open(CASES / (name+".jsonl.gz"),"rb") as f:
        for line in f:
            row = json.loads(line)
            if row["i"] != n or len(row["r"]) != size:
                raise ValueError((name,n))
            digest.update(line)
            n += 1
            yield row
    if n != meta["inputs"] or n*size != meta["results"] or digest.hexdigest() != meta["sha256"]:
        raise ValueError("incomplete or corrupt data in "+name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(INDEX))
    parser.add_argument("--index", type=int)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    fields = labels(args.name)
    if args.mode and args.name.startswith("minmax-"):
        parser.error("min/max has no rounding mode")
    if args.index is not None and not 0 <= args.index < INDEX[args.name]["inputs"]:
        parser.error("index outside shard")
    for row in rows(args.name):
        if args.index is not None and row["i"] != args.index:
            continue
        answers = row.pop("r")
        for params,(result,flags) in zip(fields,answers):
            if args.mode is None or args.mode == params["mode"]:
                print(json.dumps(dict(shard=args.name, **row, **params, result=result, flags=flags)))


if __name__ == "__main__":
    main()
