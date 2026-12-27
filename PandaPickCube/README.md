# Исследование параметров обучения PandaPickCube

Практическая работа посвящена настройке обучения манипулятора Franka Panda в симуляции MuJoCo Playground. Рассмотрены продолжительность обучения и компоненты функции награды; модели обучены методом PPO и проверены на десяти эпизодах каждая.

Основа проекта — учебный репозиторий [ap-physicalai-1](https://git.sourcecraft.dev/practicum/ap-physicalai-1), версия `70ea0fe0e039846126bd0f87f38738b710a0d515`.

## Результаты

| Эксперимент | Изменение | `mean_reward` обучения | Успешных эпизодов |
|---|---|---:|---:|
| baseline | Исходные настройки | 1251,71 | 10/10 |
| max_iters_500 | 500 вместо 1001 итерации | 704,64 | 0/10 |
| box_target_strong | `box_target = 40` | 1064,77 | 0/10 |
| qpos_strong | `robot_target_qpos = 30` | 4509,20 | 0/10 |
| no_floor_collision_2_5 | `no_floor_collision = 2,5` | 1674,77 | 10/10 |

Эпизод считается успешным, если итоговое расстояние от куба до цели меньше 0,05 м. При изменении весов награды абсолютные значения `mean_reward` относятся к разным функциям награды и не показывают качество решения сами по себе.

Подробные условия, анализ, гипотеза самостоятельного эксперимента и ограничения приведены в [отчёте](REPORT.md). Кривые обучения доступны в [виде графика](results/learning_curves.png) и [таблицы](results/learning_curves.csv).

## Состав проекта

- `train.py` — обучение и настройка параметров экспериментов;
- `inference.py` — проверка сохранённых моделей и запись видео;
- `config.py`, `device_utils.py` — конфигурация сети и вычислительного устройства;
- `environment/`, `scripts/` — конфигурация среды и сценарии запуска;
- `tests/` — проверки среды, цикла обучения и сценариев экспериментов;
- `results/metrics.csv`, `results/episodes.csv` — сводные и поэпизодные показатели;
- `results/evidence/` — конфигурации и журналы обучения и проверки;
- `results/checkpoints/` — итоговые файлы пяти моделей;
- `results/videos/` — записи отдельных эпизодов проверки.

## Условия запуска

Эксперименты выполнены в Ubuntu 22.04 через WSL на NVIDIA GeForce RTX 2070, с 4096 параллельными средами и `seed = 1` для генератора среды. Глобальный seed PyTorch при обучении явно не устанавливался. Основные версии: PyTorch 2.6.0, JAX 0.6.2, MuJoCo и MuJoCo MJX 3.5.0, MuJoCo Playground 0.1.0, RSL-RL 3.3.0. Оценка проводилась с `seed = 42` на десяти эпизодах. Полный снимок установленных пакетов находится в [results/environment-freeze.txt](results/environment-freeze.txt).

Доступны Docker-окружение в `environment/` и сценарий `scripts/setup_wsl_and_run.sh` для Ubuntu в WSL. Для GPU необходимы совместимые драйверы NVIDIA и доступ к пакетам Python. Совместимость зависимостей использованного окружения и особенности прерванного самостоятельного эксперимента описаны в [отчёте](REPORT.md).

## Воспроизведение

Из корня проекта в подготовленном окружении:

```bash
python3 train.py --exp_name baseline
python3 train.py --exp_name max_iters_500 --max_iters 500
python3 train.py --exp_name box_target_strong --box_target 40.0
python3 train.py --exp_name qpos_strong --robot_target_qpos 30.0
python3 train.py --exp_name no_floor_collision_2_5 --no_floor_collision 2.5
```

Параметры награды переопределяются до создания среды. Для каждого опыта сохраняются конфигурация PPO и фактические веса компонентов награды. Последний эксперимент был продолжен из чекпоинта после прерывания; команды и журналы продолжения приведены в `results/evidence/no_floor_collision_2_5/`.

Проверка готовой модели без графического окна:

```bash
python3 inference.py --checkpoint results/checkpoints/baseline.pt --episodes 10 --headless
```

Запись одного эпизода:

```bash
python3 inference.py --checkpoint results/checkpoints/baseline.pt --episodes 1 --record results/videos/baseline.mp4
```

Сценарий `scripts/run_practice2.sh` последовательно выполняет обучение и проверку, предварительно запуская тесты среды. Он останавливается при ошибке или при обнаружении существующей папки эксперимента. После новых запусков `scripts/export_results.py` формирует таблицы, график и проверочные материалы из журналов.

Проверка проекта:

```bash
python3 -m pytest -q tests
```
