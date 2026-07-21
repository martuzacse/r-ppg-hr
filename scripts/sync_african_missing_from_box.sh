#!/usr/bin/env bash
# Copy zero-byte videos from Box (via rclone) into African_Dataset.
#
# Prereq (once, on login node; use UW VPN if the share only works on campus):
#   rclone config    # new remote "box", type box, complete OAuth
#   rclone lsf box:  # find folder name; set BOX_REMOTE e.g. box:African_Dataset
#
# Shared folder: https://ubicomplab.box.com/s/cbvne1ubob3z1xcny00mykebb1sqfd4e
#
# Usage:
#   bash scripts/sync_african_missing_from_box.sh
#   bash scripts/sync_african_missing_from_box.sh --dry-run

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST="${AFRICAN_DATASET:-${DATA_ROOT}/African_Dataset}"
# Box UI: Files / African_Dataset  →  rclone path: box:African_Dataset
BOX_REMOTE="${BOX_REMOTE:-box:African_Dataset}"
MISSING_CSV="${MISSING_CSV:-$REPO_ROOT/preprocessed/African_MOV/missing_videos_from_box.csv}"
RCLONE="${RCLONE:-${HOME}/bin/rclone}"
export RCLONE_CONFIG="${RCLONE_CONFIG:-$HOME/.config/rclone/rclone.conf}"

DRY=()
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY=(--dry-run)
fi

cd "$REPO_ROOT"
~/miniconda3/envs/rppg/bin/python scripts/list_african_empty_videos.py --root "$DST" --out "$MISSING_CSV"

if ! "$RCLONE" listremotes 2>/dev/null | grep -q '^box:'; then
  echo "ERROR: No rclone remote named 'box'. Run: rclone config" >&2
  echo "  Shared link: https://ubicomplab.box.com/s/cbvne1ubob3z1xcny00mykebb1sqfd4e" >&2
  exit 1
fi

echo "Remote sample:"
"$RCLONE" lsf "$BOX_REMOTE" --max-depth 2 2>&1 | head -20 || true

TMP_LIST="$(mktemp)"
trap 'rm -f "$TMP_LIST"' EXIT
tail -n +2 "$MISSING_CSV" | cut -d, -f1 > "$TMP_LIST"
N=$(wc -l < "$TMP_LIST")
echo "Copying $N files: $BOX_REMOTE -> $DST"

# --files-from cannot be combined with --min-size on rclone >= 1.72
"$RCLONE" copy "$BOX_REMOTE" "$DST" \
  "${DRY[@]}" \
  --files-from "$TMP_LIST" \
  --ignore-checksum \
  --stats 30s \
  --stats-one-line \
  --transfers 4 \
  --checkers 8 \
  --log-level INFO

echo "Re-scanning..."
~/miniconda3/envs/rppg/bin/python scripts/list_african_empty_videos.py --root "$DST" --out "$MISSING_CSV"
LEFT=$(($(wc -l < "$MISSING_CSV") - 1))
echo "Remaining empty files: $LEFT"
if [[ "$LEFT" -gt 0 ]]; then
  echo "Tip: rclone lsf box: -R --max-depth 2 | head   # fix BOX_REMOTE if needed"
  exit 2
fi

echo "Done. Rebuild manifest: python scripts/build_african_mov_manifest.py"
