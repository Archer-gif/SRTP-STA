#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${1:-$ROOT/midterm_prompts_20261122.tsv}"
OUT_ROOT="${2:-$ROOT/results/midterm_20261122}"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Prompt manifest not found: $MANIFEST" >&2
  exit 2
fi
mkdir -p "$OUT_ROOT"

tail -n +2 "$MANIFEST" | while IFS=$'\t' read -r prompt_id category prompt seed; do
  [[ -z "$prompt_id" ]] && continue
  out_dir="$OUT_ROOT/$prompt_id"
  mkdir -p "$out_dir"
  if [[ -f "$out_dir/comparison_metrics.json" &&
        -f "$out_dir/full.mp4" && -f "$out_dir/adaptive.mp4" ]]; then
    echo "===== skip completed $prompt_id ====="
    continue
  fi
  printf '%s\n' \
    "prompt_id=$prompt_id" \
    "category=$category" \
    "prompt=$prompt" \
    "seed=$seed" \
    "out_dir=$out_dir" > "$out_dir/prompt_config.txt"
  echo "===== running $prompt_id [$category] ====="
  bash "$ROOT/scripts/run_blackwell_comparison.sh" "$prompt" "$seed" "$out_dir"
done

echo "All first-round prompt comparisons completed: $OUT_ROOT"
