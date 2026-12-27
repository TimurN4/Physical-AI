#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

dir="logs/no_floor_collision_2_5_resume950"
checkpoint="logs/no_floor_collision_2_5/model_950.pt"
if [[ -e "$dir" ]]; then
  echo "Каталог $dir уже существует." >&2
  exit 1
fi
if [[ ! -s "$checkpoint" ]]; then
  echo "Чекпоинт $checkpoint не найден или пуст." >&2
  exit 1
fi
mkdir -p "$dir"
python3 -u train.py --exp_name no_floor_collision_2_5_resume950 \
  --num_envs 4096 --max_iters 51 --no_floor_collision 2.5 \
  --resume "$checkpoint" 2>&1 | tee "$dir/train_output.txt"
test -s "$dir/model_1000.pt"
python3 -u inference.py --checkpoint "$dir/model_1000.pt" \
  --episodes 10 --headless 2>&1 | tee "$dir/inference_output.txt"
