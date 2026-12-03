#!/usr/bin/env bash
# Drive the synth sweep manifest with N parallel workers.
# Usage: bash drive_sweep.sh MANIFEST OUTDIR [PARALLEL]
# Each line of MANIFEST is `python3 runner.py <args> --out $OUT`.
set -u
MANIFEST="${1:?manifest}"
OUT="$(readlink -f "${2:?outdir}")"
PAR="${3:-2}"
mkdir -p "$OUT" "$OUT/_logs"
export OUT OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
i=0
run_one() {
    local line="$1" i="$2"
    local log="$OUT/_logs/run_$i.log"
    eval "$line" >"$log" 2>&1 || echo "[FAIL i=$i] $line" >> "$OUT/_logs/failures.txt"
}
export -f run_one
nl -ba -w6 -nrz "$MANIFEST" | while read -r i cmd; do
    printf '%s\t%s\n' "$i" "$cmd"
done | xargs -P "$PAR" -I{} bash -c '
    i="${1%%$'"'"'\t'"'"'*}"; cmd="${1#*$'"'"'\t'"'"'}"
    run_one "$cmd" "$i"' _ {}
echo "[sweep done] $OUT"
