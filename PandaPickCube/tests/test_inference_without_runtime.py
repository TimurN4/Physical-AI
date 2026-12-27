import ast
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest


class FakeAction:
    def flatten(self):
        return self


class State:
    def __init__(self, step):
        self.step = step
        self.obs = {'state': step}
        self.reward = 1.0
        self.done = step >= 3


class InferenceBehaviorTest(unittest.TestCase):
    def setUp(self):
        source = (Path(__file__).resolve().parents[1] / 'inference.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        selected = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name in ('rollout_single_episode', 'run_headless')]
        self.namespace = {
            'torch': SimpleNamespace(no_grad=contextlib.nullcontext, clip=lambda value, *_: value),
            'wrapper_torch': SimpleNamespace(_jax_to_torch=lambda value: value,
                                             _torch_to_jax=lambda value: value),
            '_maybe_add_obs_noise': lambda obs, noise: obs,
            '_cube_z': lambda state: 0.25 if state.step >= 2 else 0.1,
            '_pos_err': lambda state: 0.04 if state.done else 0.2,
            'GRASP_Z_THRESHOLD': 0.2,
            'SUCCESS_THRESHOLD': 0.05,
            'jax': SimpleNamespace(jit=lambda fn: fn,
                                   random=SimpleNamespace(PRNGKey=lambda seed: seed)),
        }
        exec(compile(ast.Module(body=selected, type_ignores=[]), 'inference.py', 'exec'), self.namespace)
        self.reset = lambda seed: State(0)
        self.step = lambda state, action: State(state.step + 1)
        self.policy = lambda observation: FakeAction()

    def test_headless_rollout_keeps_metrics_without_saving_trajectory(self):
        rollout = self.namespace['rollout_single_episode']
        values = (None, self.policy, 42, 5, True, self.reset, self.step)
        saved = rollout(*values)
        headless = rollout(*values, keep_trajectory=False)
        self.assertEqual(len(saved[0]), 4)
        self.assertEqual(headless[0], [])
        self.assertEqual(saved[1:], headless[1:])
        self.assertEqual(headless[1:], (3.0, True, True, 0.04))

    def test_headless_reports_success_rate_across_ten_episodes(self):
        env = SimpleNamespace(reset=self.reset, step=self.step)
        args = SimpleNamespace(episodes=10, seed=42, cube_x=None, cube_y=None, obs_noise=0.0)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.namespace['run_headless'](env, self.policy, args,
                                           SimpleNamespace(episode_length=5), True)
        self.assertIn('success rate = 10/10', output.getvalue())
        self.assertIn('захватов 10/10', output.getvalue())


if __name__ == '__main__':
    unittest.main()
