#!/usr/bin/env bash
set -euo pipefail

STORY="${1:?Usage: $0 <story> [bids_dir]}"
BIDS_DIR="${2:-/home/NEU480/datasets/narratives}"
PRAAT_DIR="PyToBI/praatScripts/"
OUT_DIR="inputs/"

echo "==> [1/3] Generating TextGrid for: $STORY"
python make_textgrid.py "$STORY" --bids-dir "$BIDS_DIR" --out-dir "$OUT_DIR"

echo "==> [2/3] Copying audio to $OUT_DIR/$STORY.wav"
install -m 644 "$BIDS_DIR/stimuli/${STORY}_audio.wav" "$OUT_DIR/${STORY}.wav"

echo "==> [3/3] Running runpytobi.sh"
bash runpytobi.sh "${OUT_DIR}"

echo "==> Done."