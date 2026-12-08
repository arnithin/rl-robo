# RL Robo: DQN Navigation

This project trains a DQN agent to navigate a static 2D maze. The curriculum
varies the robot's start and goal, then gradually adds obstacles. Evaluation
uses held-out routes from the same basic maze task family.

## Windows setup

Python 3.12 is suitable for this project. These commands use the virtual
environment's Python directly, so PowerShell script activation does not need
to be enabled:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install PyTorch for the computer you are using. In the official
[PyTorch install selector](https://pytorch.org/get-started/locally/), select
**Windows**, **Pip**, **Python**, and **CPU** for a laptop without an NVIDIA
GPU, then run the command it gives with the virtual environment's Python. On
an NVIDIA PC, select the supported CUDA build for that PC and run its command
instead. Then install the project dependencies:

```powershell
# Paste the PyTorch install command from the selector here, using:
# .\.venv\Scripts\python.exe -m pip ...
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check whether PyTorch sees CUDA:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The DQN code automatically uses CUDA when available and otherwise runs on the
CPU. Training on a CPU can take much longer.

## Train

```powershell
.\.venv\Scripts\python.exe train_dqn.py
```

The curriculum run uses 600 episodes:

| Episodes | Training tasks |
| --- | --- |
| 1–200 | Different start and goal positions in the base maze |
| 201–400 | Base maze with up to 2 added obstacles |
| 401–600 | Base maze with up to 4 added obstacles |

Training writes checkpoints under `checkpoints/dqn_path_v5_curriculum/` and a
training log to `results/dqn_path_v5_curriculum_training.csv`.

## Evaluate a saved model

Evaluation does not train the agent. It loads a `.pth` checkpoint and runs
greedy routes, then writes route-level results to a CSV:

```powershell
.\.venv\Scripts\python.exe evaluate_dqn.py --checkpoint "checkpoints\dqn_path_v5_curriculum\dqn_best.pth"
```

You can choose the number of routes, seed, and output CSV:

```powershell
.\.venv\Scripts\python.exe evaluate_dqn.py --checkpoint "C:\path\to\dqn_best.pth" --episodes 30 --seed 900000 --output "results\my_evaluation.csv"
```

The repository's training CSV contains episode metrics, not the model's learned
weights. It cannot be used for evaluation by itself. The checkpoint file
`dqn_best.pth` must also be copied from the training computer. If the
checkpoint is not available, evaluation cannot determine how well that trained
model performs; train a model first or retrieve the checkpoint.

The varied evaluation layouts add obstacles to the same basic maze design.
They test generalization within this task family, not navigation in every
completely new environment.

## Diagnose failed routes

After an evaluation, replay three representative failed routes from its CSV:
the closest miss, the route with the most collisions, and a failed route at
the highest difficulty. The replay verifies that each start, goal, and obstacle
layout matches the original route before writing any diagnostics.

```powershell
.\.venv\Scripts\python.exe diagnose_dqn_failures.py
```

This writes per-step actions, all nine action Q-values, the gap between the best
and second-best Q-values, positions, distances, path progress, collisions, and
stuck-step counts to `results/dqn_path_v5_curriculum_failure_q_steps.csv`. A
route summary is written to
`results/dqn_path_v5_curriculum_failure_q_summary.csv`. Both files are separate
from the original evaluation results. To replay chosen failed episode numbers,
pass them explicitly, for example `--routes 1,20,21`.

## Output files

- Checkpoints: `checkpoints/dqn_path_v5_curriculum/`
- Training log: `results/dqn_path_v5_curriculum_training.csv`
- Evaluation results: `results/dqn_path_v5_curriculum_evaluation.csv`

Generated checkpoints, CSV results, Python bytecode, and virtual environments
are ignored by Git.
