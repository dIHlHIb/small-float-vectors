#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -B check.py "$@"
lean -j1 Seam.lean
