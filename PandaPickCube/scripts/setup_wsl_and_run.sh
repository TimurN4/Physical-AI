#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/setup_wsl.txt) 2>&1
VENV_DIR="${PHYSICAL_AI_VENV:-$PWD/.venv-wsl}"
if [[ $# -gt 0 ]]; then
  echo "Ожидаю завершения ранее начатой установки (PID $1)."
  while kill -0 "$1" 2>/dev/null; do sleep 15; done
fi
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
if ! python3 -c 'import torch; assert torch.cuda.is_available()'; then
  python3 -m pip install torch==2.6.0
fi
python3 -m pip install 'playground[learning]==0.1.0' 'torch==2.6.0' \
  'rsl-rl-lib==3.3.0' 'jax==0.6.2' 'jaxlib==0.6.2' \
  'mujoco==3.5.0' 'mujoco-mjx==3.5.0' 'numpy==2.2.6'
python3 -m pip install --upgrade 'jax[cuda12]==0.6.2'
python3 -m pip install 'mujoco==3.5.0' 'mujoco-mjx==3.5.0' \
  'gymnasium[mujoco]==1.3.0' 'numpy==2.2.6' 'imageio[ffmpeg]==2.37.3' \
  'pytest==9.1.1' 'tensorboard==2.21.0'

python3 -c 'import torch, jax; assert torch.cuda.is_available(), "PyTorch не видит GPU"; print("JAX GPU:", jax.devices("gpu"))'
bash scripts/run_practice2.sh
