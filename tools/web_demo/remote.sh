#!/usr/bin/env bash
# Invoked inside a private git archive. The caller supplies a real timeout.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
: "${WEB_DEMO_ARCHIVE_COMMIT:?archive identity is required}"
UV="${UV:-$HOME/.local/bin/uv}"
printf 'commit=%s mode=%s archive_clean=true\n' "$WEB_DEMO_ARCHIVE_COMMIT" "$1"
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
  param)
    mkdir output
    printf '[[0.1,300,-6],[0.15,300,-6],[0.225,300,-6],[0.3,300,-6],[0.3,300,-5.5],[0,300,-6],[0.00625,0,-6],[0.15,300,45],[0.00625,0,90]]\n' > output/node-states.json
    printf '[[0.2625,300,-6],[0.3,300,-5.75],[0.1,300,-6],[0.15,300,-6],[0.225,300,-6],[0.3,300,-5.5]]\n' > output/reference-states.json
    "$UV" run python -m tools.web_demo.generate --states output/node-states.json --out output/parameter-nodes --workers 8 --cap-dense --compact
    "$UV" run python -m tools.web_demo.references --states output/reference-states.json --out output/parameter-references --workers 6 --pilot
    ;;
  nodes)
    "$UV" run python -m tools.web_demo.generate --out output/nodes --workers 8 --cap-dense --compact
    ;;
  references)
    "$UV" run python -m tools.web_demo.references --out output/references --workers 8
    ;;
  full)
    "$UV" run python -m tools.web_demo.generate --out output/nodes --workers 8 "${@:2}"
    "$UV" run python -m tools.web_demo.references --out output/references --workers 8
    ;;
  *) printf 'unknown mode\n' >&2; exit 2;;
esac
