#!/usr/bin/env bash
# Invoked inside a private git archive. The caller supplies a real timeout.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
: "${WEB_DEMO_ARCHIVE_COMMIT:?archive identity is required}"
UV=/home/jiajie/.local/bin/uv
printf 'commit=%s mode=%s\n' "$WEB_DEMO_ARCHIVE_COMMIT" "$1"
"$UV" sync --frozen
case "$1" in
  pilot)
    "$UV" run python -m tools.web_demo.references --pilot --out output/pilot-reference --workers 8
    printf '[[0.3,300,-6],[0.3,0,-6]]\n' > output/pilot-states.json
    "$UV" run python -m tools.web_demo.generate --states output/pilot-states.json --out output/pilot-base --workers 2 --spectra
    "$UV" run python -m tools.web_demo.generate --states output/pilot-states.json --out output/pilot-dense --workers 2 --spectra --dense
    ;;
  cap)
    mkdir output
    printf '[[0,300,-6],[0.00625,0,-6],[0.3,300,-6],[0.3,0,-6],[0.05,300,0],[0.3,0,0.5],[0.15,300,45],[0.00625,0,90]]\n' > output/states.json
    "$UV" run python -m tools.web_demo.generate --states output/states.json --out output/cap --workers 8 --cap-dense
    ;;
  full)
    "$UV" run python -m tools.web_demo.generate --out output/nodes --workers 8 "${@:2}"
    "$UV" run python -m tools.web_demo.references --out output/references --workers 8
    ;;
  *) printf 'unknown mode\n' >&2; exit 2;;
esac
