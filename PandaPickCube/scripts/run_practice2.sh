#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${PHYSICAL_AI_SKIP_PREFLIGHT:-0}" != "1" ]]; then
  python3 -m pytest -q tests/test_env.py tests/test_train.py
fi

run_inference() {
  local name="$1"
  local dir="logs/$name"
  if [[ -e "$dir/inference_output.txt" ]]; then
    echo "Результат проверки $dir/inference_output.txt уже существует." >&2
    exit 1
  fi
  local checkpoint
  checkpoint=$(python3 - "$dir" <<'PY'
from pathlib import Path
import re
import sys

files = []
for path in Path(sys.argv[1]).glob('model_*.pt'):
    match = re.fullmatch(r'model_(\d+)\.pt', path.name)
    if match:
        files.append((int(match.group(1)), path))
if not files:
    raise SystemExit('Чекпоинты после обучения не найдены')
print(max(files)[1])
PY
  )
  python3 -u inference.py --checkpoint "$checkpoint" --episodes 10 --headless 2>&1 | tee "$dir/inference_output.txt"
}

run_experiment() {
  local name="$1"
  shift
  local dir="logs/$name"
  if [[ -e "$dir" ]]; then
    echo "Каталог $dir уже существует. Сохраните результаты перед повторным запуском." >&2
    exit 1
  fi
  mkdir -p "$dir"
  python3 -u train.py --exp_name "$name" "$@" 2>&1 | tee "$dir/train_output.txt"
  run_inference "$name"
}

if [[ "${1:-}" == "--continue" ]]; then
  run_inference baseline
elif [[ $# -eq 0 ]]; then
  run_experiment baseline
else
  echo "Неизвестный параметр: $1" >&2
  exit 1
fi
run_experiment max_iters_500 --max_iters 500
run_experiment box_target_strong --box_target 40.0
run_experiment qpos_strong --robot_target_qpos 30.0
run_experiment no_floor_collision_2_5 --no_floor_collision 2.5
