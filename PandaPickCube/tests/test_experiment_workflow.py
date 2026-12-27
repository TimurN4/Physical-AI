import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[1]
FAKE_PYTHON = '''#!/bin/sh
if [ "$1" = "-" ]; then exec "$REAL_PYTHON" "$@"; fi
if [ "$1" = "-u" ]; then shift; fi
if [ "$1" = "-m" ] && [ "$2" = "pytest" ]; then
  if [ "${FAIL_SMOKE:-}" = "1" ]; then exit 4; fi
  exit 0
fi
printf '%s\\n' "$*" >> calls.txt
case "$1" in
  train.py)
    shift
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "--exp_name" ]; then name="$2"; shift 2; else shift; fi
    done
    if [ "$name" = "${FAIL_EXPERIMENT:-}" ]; then exit 3; fi
    touch "logs/$name/model_9.pt" "logs/$name/model_100.pt"
    echo 'training finished'
    ;;
  inference.py) echo 'success rate = 7/10' ;;
  *) exit 2 ;;
esac
'''


@unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'Requires bash')
class ExperimentWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'scripts').mkdir()
        (self.root / 'bin').mkdir()
        shutil.copy(PROJECT / 'scripts' / 'run_practice2.sh', self.root / 'scripts')
        fake = self.root / 'bin' / 'python3'
        fake.write_text(FAKE_PYTHON, encoding='utf-8')
        fake.chmod(0o755)
        self.env = os.environ.copy()
        self.env['PATH'] = str(fake.parent) + os.pathsep + self.env['PATH']
        self.env['REAL_PYTHON'] = sys.executable

    def tearDown(self):
        self.temp.cleanup()

    def run_workflow(self, *args):
        return subprocess.run(['bash', 'scripts/run_practice2.sh', *args], cwd=self.root,
                              env=self.env, capture_output=True, text=True)

    def test_all_experiments_use_the_last_checkpoint_and_ten_episodes(self):
        result = self.run_workflow()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / 'calls.txt').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(calls), 10)
        self.assertIn('train.py --exp_name max_iters_500 --max_iters 500', calls)
        self.assertIn('train.py --exp_name box_target_strong --box_target 40.0', calls)
        self.assertIn('train.py --exp_name qpos_strong --robot_target_qpos 30.0', calls)
        self.assertIn('train.py --exp_name no_floor_collision_2_5 --no_floor_collision 2.5', calls)
        for call in calls[1::2]:
            self.assertIn('/model_100.pt --episodes 10 --headless', call)
        self.assertIn('success rate = 7/10', (self.root / 'logs/baseline/inference_output.txt').read_text())

    def test_existing_experiment_is_not_overwritten(self):
        existing = self.root / 'logs/baseline'
        existing.mkdir(parents=True)
        (existing / 'keep.txt').write_text('existing', encoding='utf-8')
        result = self.run_workflow()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((existing / 'keep.txt').read_text(), 'existing')
        self.assertFalse((self.root / 'calls.txt').exists())

    def test_training_failure_stops_later_experiments(self):
        self.env['FAIL_EXPERIMENT'] = 'max_iters_500'
        result = self.run_workflow()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.root / 'logs/baseline/inference_output.txt').exists())
        self.assertFalse((self.root / 'logs/box_target_strong').exists())

    def test_failed_smoke_check_stops_training(self):
        self.env['FAIL_SMOKE'] = '1'
        result = self.run_workflow()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / 'logs').exists())

    def test_continue_checks_existing_baseline_then_runs_four_experiments(self):
        baseline = self.root / 'logs/baseline'
        baseline.mkdir(parents=True)
        (baseline / 'model_100.pt').touch()
        result = self.run_workflow('--continue')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / 'calls.txt').read_text().splitlines()
        self.assertEqual(len(calls), 9)
        self.assertTrue(calls[0].startswith('inference.py --checkpoint logs/baseline/model_100.pt'))
        self.assertTrue(calls[1].startswith('train.py --exp_name max_iters_500'))


if __name__ == '__main__':
    unittest.main()
