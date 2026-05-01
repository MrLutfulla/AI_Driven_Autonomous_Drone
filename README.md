[README_drone.md](https://github.com/user-attachments/files/27288434/README_drone.md)
# AI-DRTB: AI-Driven Autonomous Drone with Deep Reinforcement Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Google%20Colab-orange.svg)](https://colab.research.google.com/)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-red.svg)](https://pytorch.org/)
[![Task](https://img.shields.io/badge/Task-Autonomous%20Navigation%20%7C%20Deep%20RL-green.svg)]()

## Overview

**AI-DRTB** (AI-Driven Return-To-Base) is a deep reinforcement learning project for autonomous drone navigation in a simulated grid environment. The drone must navigate from a start position to a goal while managing battery life, avoiding obstacles, handling adverse weather conditions, and deciding when to return to base (RTB) or divert.

Four navigation strategies are implemented and compared side by side:

| Algorithm   | Description                                                                             |
| ----------- | --------------------------------------------------------------------------------------- |
| **A\***     | Classical heuristic pathfinding baseline                                                |
| **DQN**     | Deep Q-Network                                                                          |
| **DDQN**    | Double Deep Q-Network                                                                   |
| **AI-DRTB** | D3QN (Dueling Double DQN) with Prioritised Experience Replay (PER) — the proposed model |

---

## Environment

The simulation runs on a **20x20 grid** (each cell representing 50 m) with the following features:

- **Obstacles** randomly placed at 6% density, with protected diagonal corridors to guarantee solvability.
- **Hazard zones**: hot zones, cold zones, signal shadow zones, and wind zones with configurable radius.
- **Base stations** at fixed positions for communication signal computation.
- **Weather model**: stochastic temperature sampling across 5 regimes, Weibull-distributed wind speed, and random rainfall events.
- **Battery management**: the drone starts at full charge and consumes energy per step, with extra cost for ascent and loiter actions.
- **Curriculum training**: map difficulty increases progressively as the agent improves.

### Action Space (7 discrete actions)

| ID  | Action     | Description                                      |
| --- | ---------- | ------------------------------------------------ |
| 0   | N          | Move North                                       |
| 1   | E          | Move East                                        |
| 2   | S          | Move South                                       |
| 3   | W          | Move West                                        |
| 4   | Ascend     | Gain altitude (extra battery cost)               |
| 5   | Loiter     | Hold position (extra battery cost)               |
| 6   | RTB/Divert | Return to base or divert to nearest base station |

### Reward Structure

| Event                        | Value  |
| ---------------------------- | ------ |
| Goal reached                 | +220.0 |
| Goal reached (low viability) | +25.0  |
| Per step                     | -0.06  |
| Collision                    | -10.0  |
| Battery abort                | -45.0  |
| Timeout                      | -28.0  |
| RTB penalty                  | -16.0  |
| Progress reward scale        | +5.5   |
| Weather penalty scale        | -0.50  |
| Communication penalty scale  | -0.65  |

---

## Model: AI-DRTB (D3QN + PER)

The proposed AI-DRTB agent combines:

- **Dueling Double DQN (D3QN)**: separates value and advantage streams for more stable Q-value estimation, with double Q-learning to reduce overestimation bias.
- **Prioritised Experience Replay (PER)**: samples transitions proportionally to their TD error, focusing learning on the most informative experiences.
- **Safer RTB gating**: dedicated logic to trigger return-to-base decisions before battery critically depletes.
- **Best-checkpoint restoration**: training automatically restores the best-performing model checkpoint.

---

## Hyperparameters

| Parameter                   | Value            |
| --------------------------- | ---------------- |
| Grid size                   | 20 x 20          |
| Max steps per episode       | 150              |
| Training episodes           | 1400             |
| Evaluation episodes         | 200              |
| Discount factor (gamma)     | 0.99             |
| Learning rate               | 4e-4             |
| Batch size                  | 64               |
| Replay buffer capacity      | 50,000           |
| Target network update       | every 250 steps  |
| Obstacle density            | 6%               |
| Battery initial charge      | 1.0 (normalised) |
| Viability minimum threshold | 0.72             |

---

## Repository Structure

```
.
└── AI_DRTB_Colab_Patched (3).ipynb    # Full pipeline: environment, models, training, evaluation, plots
```

The notebook is organised into the following cells:

1. **Imports and seed** — reproducibility setup, device detection.
2. **Config** — all hyperparameters and reward weights in a single `EnvConfig` dataclass.
3. **Helpers** — distance normalisation, weather sampling, A\* pathfinding, obstacle proximity.
4. **Environment** — `AIDRTBEnv` class with world generation, step logic, and observation builder.
5. **Replay buffer** — standard and prioritised experience replay implementations.
6. **Neural network** — DQN, DDQN, and D3QN (dueling) architectures.
7. **Agents** — training loops for each algorithm with curriculum scheduling and checkpoint management.
8. **Experiment runner** — launches all four algorithms under identical conditions.
9. **Evaluation** — success rate, average reward, and episode length metrics.
10. **Plots** — reward curves and rolling success rate (window = 50) for all agents.

---

## Getting Started

### Run on Google Colab (recommended)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](<https://colab.research.google.com/github/MrLutfulla/AI_Driven_Autonomous_Drone/blob/main/AI_DRTB_Colab_Patched%20(3).ipynb>)

1. Open the notebook in Colab.
2. Go to **Runtime > Change runtime type** and select **GPU (T4 recommended)**.
3. Run all cells with **Runtime > Run all**.

### Quick smoke test

For a faster first run, set before launching the experiment cell:

```python
cfg.train_episodes = 700
cfg.eval_episodes  = 100
```

Restore for the full run:

```python
cfg.train_episodes = 1400
cfg.eval_episodes  = 200
```

### Run locally

```bash
git clone https://github.com/MrLutfulla/AI_Driven_Autonomous_Drone.git
cd AI_Driven_Autonomous_Drone
pip install torch numpy pandas matplotlib tqdm
jupyter notebook "AI_DRTB_Colab_Patched (3).ipynb"
```

---

## Dependencies

- Python 3.8+
- PyTorch
- NumPy
- Pandas
- Matplotlib
- tqdm

All dependencies are standard and available via pip. No external dataset is required: the environment is procedurally generated at runtime.

---

## Citation

If you use this work, please cite this repository:

```bibtex

@misc{murodjonov_aidrtb_2026,
  author       = {Lutfulla Murodjonov, Renat Abdirayimov, Mannon Ochilov, Musabek Musaev, Mirafzal Mirholikov, Gulkhayo Urinova, Kyandoghere Kyamakya, Selain Kasereka},
  title        = {AI-DRTB: AI-Driven Autonomous Drone with Deep Reinforcement Learning},
  year         = {2026},
  howpublished = {\url{https://github.com/MrLutfulla/AI_Driven_Autonomous_Drone}}
}
```

---

## License

This project is released for research and educational purposes.
