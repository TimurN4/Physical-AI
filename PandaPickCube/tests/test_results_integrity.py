import csv
import json
from pathlib import Path
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "results"
NAMES = {
    "baseline",
    "max_iters_500",
    "box_target_strong",
    "qpos_strong",
    "no_floor_collision_2_5",
}


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class ResultsIntegrityTest(unittest.TestCase):
    def test_episode_counts_match_summary(self):
        metrics = read_csv("metrics.csv")
        episodes = read_csv("episodes.csv")
        self.assertEqual({row["experiment"] for row in metrics}, NAMES)
        self.assertEqual(len(metrics), 5)
        self.assertEqual(len(episodes), 50)
        for row in metrics:
            selected = [episode for episode in episodes if episode["experiment"] == row["experiment"]]
            self.assertEqual([int(episode["episode"]) for episode in selected], list(range(1, 11)))
            self.assertEqual(sum(int(episode["success"]) for episode in selected), int(row["successes"]))
            self.assertEqual(sum(int(episode["grasp"]) for episode in selected), int(row["grasps"]))

    def test_configurations_change_only_the_declared_parameter(self):
        configs = {}
        for name in NAMES:
            path = RESULTS / "evidence" / name / "experiment.json"
            configs[name] = json.loads(path.read_text(encoding="utf-8"))
            self.assertGreater((RESULTS / "checkpoints" / f"{name}.pt").stat().st_size, 0)
            self.assertGreater((RESULTS / "videos" / f"{name}.mp4").stat().st_size, 0)
        baseline = configs["baseline"]
        expected = {
            "max_iters_500": ("max_iters", 500),
            "box_target_strong": ("box_target", 40.0),
            "qpos_strong": ("robot_target_qpos", 30.0),
            "no_floor_collision_2_5": ("no_floor_collision", 2.5),
        }
        for name, (parameter, value) in expected.items():
            config = configs[name]
            self.assertEqual(config["num_envs"], baseline["num_envs"])
            self.assertEqual(config["seed"], baseline["seed"])
            self.assertEqual(config["max_iters"], value if parameter == "max_iters" else baseline["max_iters"])
            for component, base_value in baseline["reward_scales"].items():
                self.assertEqual(config["reward_scales"][component], value if component == parameter else base_value)


if __name__ == "__main__":
    unittest.main()
