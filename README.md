# RL Robo: DQN Navigation

This project trains a DQN agent to navigate a static 2D maze. The curriculum
experiment varies the robot's start and goal, then gradually adds obstacles.
The final evaluator tests 30 held-out routes across three difficulty levels.

## Windows setup with an NVIDIA GPU

Use a 64-bit Python installation. Python 3.11 is a practical choice for this
project. Create and activate a virtual environment from the repository folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the CUDA-enabled PyTorch build that matches the PC's driver using the
official [PyTorch install selector](https://pytorch.org/get-started/locally/):
choose **Windows**, **Pip**, **Python**, and a supported **CUDA** build. Then
install the remaining project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Confirm that PyTorch can see the GPU:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available')"
```

The DQN agent selects CUDA automatically when available and otherwise falls
back to CPU. Training prints the selected device at startup.

## Train and evaluate

```powershell
python train_dqn.py
python evaluate_dqn.py
```

Wait for training to finish before starting evaluation. The curriculum run
uses 600 episodes:

| Episodes | Training tasks |
| --- | --- |
| 1–200 | Different start and goal positions in the base maze |
| 201–400 | Base maze with up to 2 added obstacles |
| 401–600 | Base maze with up to 4 added obstacles |

Greedy checkpoint evaluations happen every 50 episodes on separate task seeds.
The final evaluation reports success by difficulty and writes its route-level
results to `results/dqn_path_v5_curriculum_evaluation.csv`.

The varied layouts are obstacle variations of the same basic maze design; they
are not completely new maze designs. A successful result therefore measures
performance on this task family, not every possible environment.

## Outputs

- Checkpoints: `checkpoints/dqn_path_v5_curriculum/`
- Training log: `results/dqn_path_v5_curriculum_training.csv`
- Final evaluation: `results/dqn_path_v5_curriculum_evaluation.csv`

Generated checkpoints, CSV results, Python bytecode, and virtual environments
are ignored by Git so they are not accidentally pushed with source changes.
