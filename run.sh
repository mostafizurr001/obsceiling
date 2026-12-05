#!/usr/bin/env bash
# One entry point for everything in this repo.
#
#   ./run.sh setup        create .venv (Python 3.10-3.13) and install the package
#   ./run.sh fetch        download Who&When (pinned revision, checksum-verified)
#   ./run.sh test         fast test suite (< 1 min)
#   ./run.sh profile      exploratory error-position profile of Who&When
#   ./run.sh pipeline     E3->E1->E2->E4->E5 + gates on Who&When (expect INCONCLUSIVE)
#   ./run.sh runs FILE    pipeline on your own paired-run JSONL (schema: src/obsceiling/runio.py)
#   ./run.sh validate     the 17 pre-registered checks (~1-2 min)
#   ./run.sh slow         slow test (full validation as a pytest test)
#   ./run.sh mutation     do the tests catch known bugs? (~1 min)
#   ./run.sh all          setup, fetch-if-missing, test, profile, pipeline, validate
#
# Run from anywhere; it cds to the repo root.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"
DATA="data/raw/who_and_when"

say() { printf '\n==> %s\n' "$*"; }

pick_python() {
  # numpy/scipy/scikit-learn wheels are reliably available for 3.10-3.13.
  local c v
  for c in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1; then
      v="$("$c" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || true)"
      case "$v" in 3.10|3.11|3.12|3.13) echo "$c"; return 0;; esac
    fi
  done
  echo "ERROR: need Python 3.10-3.13 (found: $(python3 --version 2>&1))." >&2
  echo "Install one, e.g.  brew install python@3.12  or  uv python install 3.12" >&2
  return 1
}

setup() {
  if [ ! -x "$PY" ]; then
    local base; base="$(pick_python)"
    say "Creating .venv with $base ($("$base" --version))"
    "$base" -m venv "$VENV"
  fi
  say "Installing dependencies into .venv"
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q -e ".[dev]"
  "$PY" -c "import numpy, scipy, sklearn, pytest, obsceiling; print('OK: obsceiling', obsceiling.__version__)"
}

need_venv() { [ -x "$PY" ] || setup; }

fetch() { say "Fetching Who&When"; bash scripts/fetch_data.sh "$DATA"; }

need_data() {
  if [ ! -d "$DATA/Algorithm-Generated" ] || [ ! -d "$DATA/Hand-Crafted" ]; then fetch; fi
}

cmd="${1:-help}"
case "$cmd" in
  setup)    setup ;;
  fetch)    fetch ;;
  test)     need_venv; say "Fast test suite"; "$PY" -m pytest ;;
  profile)  need_venv; need_data; say "Error-position profile"
            "$PY" -m obsceiling profile-who-and-when --data "$DATA" \
              --out results/who_and_when_profile.json ;;
  pipeline) need_venv; need_data; say "Pipeline on Who&When (expected: INCONCLUSIVE)"
            "$PY" -m obsceiling run --who-and-when "$DATA" \
              --out results/who_and_when_pipeline_report.json ;;
  runs)     need_venv
            [ $# -ge 2 ] || { echo "usage: ./run.sh runs FILE.jsonl [--out PATH]" >&2; exit 2; }
            f="$2"; shift 2
            say "Pipeline on $f"
            "$PY" -m obsceiling run --runs "$f" --out results/pipeline_report.json "$@" ;;
  validate) need_venv; say "17 validation checks"; "$PY" -m obsceiling validate ;;
  slow)     need_venv; say "Slow test"; "$PY" -m pytest -m slow ;;
  mutation) need_venv; say "Mutation check"; "$PY" scripts/mutation_check.py ;;
  all)      setup; need_data
            "$0" test; "$0" profile; "$0" pipeline; "$0" validate
            say "All steps finished. Reports are in results/." ;;
  help|-h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown command: $cmd (try ./run.sh help)" >&2; exit 2 ;;
esac
