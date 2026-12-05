#!/usr/bin/env bash
# Fetch Who&When (Hugging Face: Kevin355/Who_and_When) pinned to an exact upstream
# revision, then verify every file against data/MANIFEST.who_and_when.sha256.
#
# Usage: scripts/fetch_data.sh [dest_dir]        (default data/raw/who_and_when)
#
# Not fetched, and why:
#   * microsoft/AgentRx  - GATED: needs a Hugging Face login and accepting terms.
#                          Requests without credentials return HTTP 401. Fetch it
#                          yourself with your own account if you want it.
#   * CLI coding-agent trajectories (arXiv 2607.09510) - the repository URL printed
#     in the paper (github.com/xz-Sean/cli trajectory analysis) did not resolve on
#     2026-10-23 under the names tried; see DEVIATIONS.md D4.
set -euo pipefail

REPO="Kevin355/Who_and_When"
REV="59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c"
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-$HERE/../data/raw/who_and_when}"
MANIFEST="$HERE/../data/MANIFEST.who_and_when.sha256"

mkdir -p "$DEST/Algorithm-Generated" "$DEST/Hand-Crafted"
LIST="$(mktemp)"; trap 'rm -f "$LIST"' EXIT

curl -fsS -m 60 --retry 6 --retry-delay 5 --retry-all-errors "https://huggingface.co/api/datasets/$REPO/revision/$REV" \
  | python3 -c '
import sys, json
for s in json.load(sys.stdin)["siblings"]:
    f = s["rfilename"]
    if f.startswith("Who&When/") and f.endswith(".json"):
        print(f)' > "$LIST"
echo "files listed at revision ${REV:0:12}: $(wc -l < "$LIST")"

fetch_one() {
  local f="$1" sub enc
  sub="${f#Who&When/}"
  enc="$(python3 -c 'import sys,urllib.parse as u;print(u.quote(sys.argv[1]))' "$f")"
  # Hugging Face rate-limits bursts (HTTP 429); retry with backoff.
  curl -fsSL -m 90 --retry 8 --retry-delay 5 --retry-all-errors -o "$2/$sub" "https://huggingface.co/datasets/$REPO/resolve/$REV/$enc"
}
# xargs runs fetch_one in a child bash: it only sees EXPORTED variables.
export -f fetch_one
export REPO REV
xargs -P 4 -I{} bash -c 'fetch_one "$1" "$2"' _ {} "$DEST" < "$LIST"

# sha256sum is missing on older macOS; shasum -a 256 accepts the same format.
if command -v sha256sum >/dev/null 2>&1; then SHA=(sha256sum); else SHA=(shasum -a 256); fi

if [ -f "$MANIFEST" ]; then
  MANIFEST="$(cd "$(dirname "$MANIFEST")" && pwd)/$(basename "$MANIFEST")"
  ( cd "$DEST" && "${SHA[@]}" -c --quiet "$MANIFEST" ) \
    && echo "OK: all files match $(basename "$MANIFEST")"
else
  echo "No manifest at $MANIFEST; to create one:"
  echo "  (cd $DEST && find Algorithm-Generated Hand-Crafted -name '*.json' | sort | xargs ${SHA[*]})"
fi
