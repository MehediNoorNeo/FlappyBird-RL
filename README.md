# Flappy Bird – Deep Q-Network (DQN)

A reinforcement learning project that trains an agent to play **Flappy Bird** using a Deep Q-Network (DQN), PyTorch, and the Gymnasium Flappy Bird environment.

The agent learns from numerical environment observations and chooses between two actions:

- `0` – Do not flap
- `1` – Flap

## Project structure

```text
FlappyBird_RL/
├── agent.py                  # DQN training and evaluation loop
├── dqn.py                    # Neural network architecture
├── experience_replay.py      # Experience replay buffer
├── game_flappy_bird.py       # Play manually using the keyboard
├── parameters.yaml           # Hyperparameter configuration
├── assets/
│   ├── architecture.png      # DQN architecture illustration
│   ├── gameplay.gif          # Gameplay demonstration
│   └── training_rewards.png  # Training reward plot
└── runs/
    ├── flappybirdv0.log      # Best-reward training log
    └── flappybirdv0.pt       # Saved best policy network
```

## How it works

The project uses the standard DQN approach:

1. The environment provides the current state as a numerical observation vector.
2. The policy network estimates a Q-value for each available action.
3. During training, the agent uses an **epsilon-greedy policy** to balance exploration and exploitation.
4. Each transition is stored in a replay memory.
5. Once the replay memory has enough samples, a random mini-batch is used to train the policy network.
6. A separate target network provides the target Q-values and is periodically synchronized with the policy network.
7. Whenever the agent achieves a new best episode reward, its policy network weights are saved to `runs/flappybirdv0.pt`.

### Network architecture

The DQN is a fully connected neural network with one hidden layer:

```text
Input layer (state features)
          |
      Linear
          |
        ReLU
          |
      Linear
          |
Output layer (Q-values for each action)
```

See [`assets/architecture.png`](assets/architecture.png) for the architecture illustration.

## Requirements

- Python
- PyTorch
- Gymnasium
- `flappy-bird-gymnasium`
- PyYAML
- Pygame (for manual keyboard gameplay)

Install the dependencies:

```bash
pip install torch gymnasium flappy-bird-gymnasium pyyaml pygame
```

> Install a PyTorch build suitable for your system from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) if you need a specific CPU or CUDA configuration.

## Run the project

Open a terminal in the `FlappyBird_RL` project directory.

### 1. Train the agent

```bash
python agent.py flappybirdv0 --train
```

Training runs until it is interrupted with `Ctrl+C`. The agent saves its best policy network to:

```text
runs/flappybirdv0.pt
```

The best episode rewards are appended to:

```text
runs/flappybirdv0.log
```

### 2. Evaluate the trained agent

After training, run:

```bash
python agent.py flappybirdv0
```

This loads the saved policy and renders one evaluation episode. To evaluate over more episodes, for example five:

```bash
python agent.py flappybirdv0 --episodes 5
```

The evaluation mode uses the trained policy greedily (without epsilon exploration).

### 3. Play manually

To control the bird yourself using the keyboard:

```bash
python game_flappy_bird.py
```

Press **Space** to flap. Close the game window to exit.

## Hyperparameters

The configuration is stored in `parameters.yaml` under the `flappybirdv0` key.

| Parameter | Value | Description |
|---|---:|---|
| `env_id` | `FlappyBird-v0` | Environment identifier recorded in the configuration |
| `epsilon_init` | `1.0` | Initial exploration probability |
| `epsilon_min` | `0.05` | Minimum exploration probability |
| `epsilon_decay` | `0.9999` | Epsilon multiplier applied per training step |
| `replay_memory_size` | `50000` | Maximum replay memory capacity |
| `min_replay_size` | `1000` | Minimum stored experiences before learning begins |
| `mini_batch_size` | `32` | Number of experiences sampled per update |
| `network_sync_rate` | `300` | Gradient updates between target-network synchronizations |
| `explore_flap_prob` | `0.1` | Probability of choosing flap when taking a random exploratory action |
| `alpha` | `0.001` | Adam optimizer learning rate |
| `gamma` | `0.99` | Discount factor |
| `reward_threshold` | `1000` | Episode reward limit used by the training/evaluation loop |

## Training results

The included training log records a best reward of approximately **157.9** at episode **1,967**. This is the best result recorded in the supplied log, not a guarantee of the same result on every training run.

See [`assets/training_rewards.png`](assets/training_rewards.png) for the training reward visualization.

## Gameplay demonstration

![Flappy Bird agent gameplay](assets/gameplay.gif)

## Implementation notes

- The implementation uses a **DQN**, not Double DQN (DDQN).
- The policy and target networks use the same neural network architecture.
- The target network is updated periodically from the policy network.
- The replay buffer uses a bounded FIFO queue and samples transitions randomly.
- The training loop distinguishes `terminated` and `truncated` environment signals. The stored terminal mask uses `terminated`.
- The current agent configuration explicitly uses the CPU.

## Acknowledgements

- [Gymnasium](https://gymnasium.farama.org/)
- [flappy-bird-gymnasium](https://github.com/)

---
