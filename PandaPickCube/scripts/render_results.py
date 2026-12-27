import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax
import torch
from mujoco_playground import registry

from config import ENV_NAME
from device_utils import apply_mjx_overrides_to_playground_cfg, default_torch_device
from inference import build_runner, run_record


NAMES = (
    "baseline",
    "max_iters_500",
    "box_target_strong",
    "qpos_strong",
    "no_floor_collision_2_5",
)


def main():
    device = default_torch_device()
    args = SimpleNamespace(episodes=1, seed=42, cube_x=None, cube_y=None, obs_noise=0.0)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory(prefix="panda_render_") as temporary:
        initial = Path(temporary) / "baseline.pt"
        shutil.copyfile(ROOT / "results/checkpoints/baseline.pt", initial)
        runner = build_runner(str(initial), device)
        env_cfg = registry.get_default_config(ENV_NAME)
        apply_mjx_overrides_to_playground_cfg(env_cfg)
        env = registry.load(ENV_NAME, config=env_cfg)
        is_dict_obs = isinstance(env.observation_size, dict)
        directory = ROOT / "results/videos"
        directory.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            destination = directory / f"{name}.mp4"
            if destination.exists():
                print(f"Уже записано: {destination}", flush=True)
                continue
            checkpoint = ROOT / "results/checkpoints" / f"{name}.pt"
            print(f"Запись: {name}", flush=True)
            runner.load(str(checkpoint), map_location=device)
            policy = runner.get_inference_policy(device=device)
            run_record(env, policy, args, env_cfg, is_dict_obs, str(destination))


if __name__ == "__main__":
    main()
