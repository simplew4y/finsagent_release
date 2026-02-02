#!/usr/bin/env bash
set -euo pipefail

export ANTHROPIC_API_KEY=""
export TENCENT_API_KEY=""

# ========= user config =========
BASE_DIR=""    # <-- change to your target dir
PY_FILE=""    # <-- change to where you saved the .py above
OUT_JSON=""    # optional: set path, or leave empty to use default
CLAUDE_MODEL="claude-sonnet-4-20250514"
TENCENT_MODEL="deepseek-v3.1-terminus"
WORKERS="3"
RPM="50"
CONTEXT_WINDOW="3"
SAVE_INTERVAL="1"
TENCENT_BASE_URL="https://api.lkeap.cloud.tencent.com/v1"

# ========== secrets ==========
: "${TENCENT_API_KEY:?Please export TENCENT_API_KEY first}"
# optional, otherwise Anthropic SDK reads ANTHROPIC_API_KEY from env
# : "${ANTHROPIC_API_KEY:?Please export ANTHROPIC_API_KEY first}"
OUT_ROOT=""
# only mkdir when OUT_ROOT is set
if [[ -n "$OUT_ROOT" ]]; then
  mkdir -p "$OUT_ROOT"
fi

# ========== run over all 6K_* dirs ==========
shopt -s nullglob

for input_dir in "$BASE_DIR"/6K_*; do
  [[ -d "$input_dir" ]] || continue

  dir_name="$(basename "$input_dir")"
  echo "=============================="
  echo "Processing: $dir_name"
  echo "Input dir : $input_dir"
  echo "=============================="

  # choose output path (either centralized OUT_ROOT or per-dir default)
  out_json=""
  if [[ -n "$OUT_ROOT" ]]; then
    out_json="$OUT_ROOT/${dir_name}_table_reconstructed.json"
  fi

  cmd=(python3 "$PY_FILE" "$input_dir"
    --tencent-api-key "$TENCENT_API_KEY"
    --tencent-base-url "$TENCENT_BASE_URL"
    --claude-model "$CLAUDE_MODEL"
    --tencent-model "$TENCENT_MODEL"
    -w "$WORKERS"
    --rpm "$RPM"
    --context-window "$CONTEXT_WINDOW"
    --save-interval "$SAVE_INTERVAL"
  )

  if [[ -n "$out_json" ]]; then
    cmd+=(-o "$out_json")
  fi

  if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
    cmd+=(--anthropic-api-key "$ANTHROPIC_API_KEY")
  fi

  echo "Running:"
  printf '  %q' "${cmd[@]}"
  echo

  "${cmd[@]}"

  echo "Done: $dir_name"
done

echo "All 6K_* directories processed."
