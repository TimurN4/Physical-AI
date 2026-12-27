

from mujoco_playground.config import manipulation_params

ENV_NAME = "PandaPickCube"


ACTOR_HIDDEN_DIMS  = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION         = "elu"
INIT_NOISE_STD     = 1.0


def build_runner_cfg(obs_size) -> dict:

    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()



    print(f"{cfg=}")
    cfg["policy"] = {
        "class_name": "ActorCritic",
        "actor_hidden_dims": ACTOR_HIDDEN_DIMS,
        "critic_hidden_dims": CRITIC_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "init_noise_std": INIT_NOISE_STD,
    }

    if isinstance(obs_size, dict):
        cfg["obs_groups"] = {"policy": ["state"], "critic": ["privileged_state"]}
    else:
        cfg["obs_groups"] = {"policy": ["state"], "critic": ["state"]}
    print(f"{cfg=}")
    return cfg
