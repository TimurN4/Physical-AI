import csv
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
OUT = ROOT / "results"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RUNS = [
    ("baseline", "Исходная конфигурация", "baseline", "baseline", "model_1000.pt"),
    ("max_iters_500", "500 итераций", "max_iters_500", "max_iters_500", "model_499.pt"),
    ("box_target_strong", "box_target = 40", "box_target_strong", "box_target_strong", "model_1000.pt"),
    ("qpos_strong", "robot_target_qpos = 30", "qpos_strong", "qpos_strong", "model_1000.pt"),
    ("no_floor_collision_2_5", "no_floor_collision = 2,5", "no_floor_collision_2_5", "no_floor_collision_2_5_resume950", "model_1000.pt"),
]
EPISODE = re.compile(
    r"Эпизод\s+(\d+)/10:\s*reward\s*=\s*([-+\d.]+),\s*"
    r"захват:\s*(True|False),\s*успех:\s*(True|False)\s*"
    r"\(расстояние\s*=\s*([-+\d.]+)\s*м\)"
)
SUMMARY = re.compile(r"Итого:\s*захватов\s+(\d+)/10,\s*success rate\s*=\s*(\d+)/10")
ITERATION = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
REWARD = re.compile(r"Mean reward:\s*([-+\d.eE]+)")
TRAIN_TIME = re.compile(r"Обучение завершено за\s+(\d+)\s*с\s*\(([\d.]+)\s*мин\)")
TIME_ELAPSED = re.compile(r"Time elapsed:\s*(\d+):(\d+):(\d+)")


def read(path):
    return ANSI.sub("", path.read_text(encoding="utf-8", errors="replace"))


def curves(text):
    matches = list(ITERATION.finditer(text))
    points = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        reward = REWARD.search(text, match.end(), end)
        if reward:
            points.append((int(match.group(1)), float(reward.group(1))))
    return points


def sanitized(text):
    return text.replace("/mnt/c/Users/nogae/Main/Physical_AI/practice2", "<PROJECT>")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    metrics = []
    episode_rows = []
    curve_rows = []
    series = []
    checkpoint_dir = OUT / "checkpoints"
    evidence_dir = OUT / "evidence"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    for name, title, first_name, final_name, checkpoint_name in RUNS:
        first = LOGS / first_name
        final = LOGS / final_name
        initial_text = read(first / "train_output.txt")
        final_text = read(final / "train_output.txt")
        inference_text = read(final / "inference_output.txt")
        first_points = curves(initial_text)
        final_points = curves(final_text)
        matches = list(EPISODE.finditer(inference_text))
        summary = SUMMARY.search(inference_text)
        assert summary and len(matches) == 10, f"Неполная проверка: {name}"
        assert [int(match.group(1)) for match in matches] == list(range(1, 11)), name
        assert final_points and final_points[-1][0] in (499, 1000), name
        grasps = sum(match.group(3) == "True" for match in matches)
        successes = sum(match.group(4) == "True" for match in matches)
        assert (grasps, successes) == (int(summary.group(1)), int(summary.group(2))), name
        configuration = json.loads((first / "experiment.json").read_text(encoding="utf-8"))
        assert configuration["num_envs"] == 4096 and configuration["seed"] == 1, name
        seconds_text, minutes_text = TRAIN_TIME.findall(final_text)[-1]
        seconds = int(seconds_text)
        duration = minutes_text
        if first != final:
            hours, minutes, initial_seconds = map(int, TIME_ELAPSED.findall(initial_text)[-1])
            seconds += hours * 3600 + minutes * 60 + initial_seconds
            duration = f"{seconds / 60:.1f}"

        metrics.append({
            "experiment": name,
            "training_iterations_planned": configuration["max_iters"],
            "mean_reward": f"{final_points[-1][1]:.2f}",
            "grasps": grasps,
            "successes": successes,
            "episodes": len(matches),
            "success_rate": f"{successes / len(matches):.2f}",
            "training_minutes": duration,
            "seed_training_environment": 1,
            "seed_evaluation": 42,
        })
        for match in matches:
            episode_rows.append({
                "experiment": name,
                "episode": int(match.group(1)),
                "reward": match.group(2),
                "grasp": int(match.group(3) == "True"),
                "success": int(match.group(4) == "True"),
                "final_distance_m": match.group(5),
            })
        segments = [("initial", first_points)]
        if first != final:
            segments.append(("resumed_from_950", final_points))
        for segment, points in segments:
            for iteration, reward in points:
                curve_rows.append({"experiment": name, "segment": segment,
                                   "iteration": iteration, "mean_reward": f"{reward:.2f}"})
        series.append((title, segments))

        destination = evidence_dir / name
        destination.mkdir(exist_ok=True)
        (destination / "train_output.txt").write_text(sanitized(initial_text), encoding="utf-8")
        (destination / "inference_output.txt").write_text(sanitized(inference_text), encoding="utf-8")
        shutil.copy2(first / "experiment.json", destination / "experiment.json")
        shutil.copy2(first / "config.json", destination / "config.json")
        if first != final:
            (destination / "train_resume_output.txt").write_text(sanitized(final_text), encoding="utf-8")
            shutil.copy2(final / "experiment.json", destination / "resume_experiment.json")
            shutil.copy2(final / "config.json", destination / "resume_config.json")
        shutil.copy2(final / checkpoint_name, checkpoint_dir / f"{name}.pt")

    write_csv(OUT / "metrics.csv", list(metrics[0]), metrics)
    write_csv(OUT / "episodes.csv", list(episode_rows[0]), episode_rows)
    write_csv(OUT / "learning_curves.csv", list(curve_rows[0]), curve_rows)

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
    for ax, (title, segments) in zip(axes.flat, series):
        for segment, points in segments:
            label = "Продолжение с итерации 950" if segment.startswith("resumed") else "Обучение"
            ax.plot([p[0] for p in points], [p[1] for p in points], linewidth=1.1, label=label)
        ax.set_title(title)
        ax.set_xlabel("Итерация")
        ax.set_ylabel("Средняя награда при обучении")
        ax.grid(alpha=0.25)
        if len(segments) > 1:
            ax.legend()
    axes.flat[-1].axis("off")
    fig.suptitle("Динамика награды при обучении PandaPickCube", fontsize=15)
    fig.savefig(OUT / "learning_curves.png", dpi=160)
    plt.close(fig)
    print(f"Готово: {len(metrics)} экспериментов, {len(episode_rows)} эпизодов, {len(curve_rows)} точек кривых.")


if __name__ == "__main__":
    main()
