import flappy_bird_gymnasium
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import random
import os
import argparse

# Device configuration
device = "cpu"
torch.set_num_threads(4)

HIDDEN_DIM = 64

# Project directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(BASE_DIR, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)


class Agent:

    def __init__(self, param_set):
        self.param_set = param_set

        # Load hyperparameters
        PARAM_FILE = os.path.join(BASE_DIR, "parameters.yaml")
        with open(PARAM_FILE, "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

            self.alpha = params["alpha"]
            self.gamma = params["gamma"]
            self.epsilon_init = params["epsilon_init"]
            self.epsilon_min = params["epsilon_min"]
            self.epsilon_decay = params["epsilon_decay"]
            self.replay_memory_size = params["replay_memory_size"]
            self.mini_batch_size = params["mini_batch_size"]
            self.min_replay_size = params["min_replay_size"]
            self.network_sync_rate = params["network_sync_rate"]
            self.reward_threshold = params["reward_threshold"]
            self.explore_flap_prob = params["explore_flap_prob"]

        # Loss function and optimizer
        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        # Model and log paths
        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")

    def run(self, is_training=True, render=False, eval_episodes=1):
        # Create environment
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=False)

        try:
            num_state = env.observation_space.shape[0]
            num_action = env.action_space.n

            # Initialize policy network
            policy_dqn = DQN(num_state, num_action, hidden_dim=HIDDEN_DIM).to(device)

            if is_training:
                # Experience replay
                memory = ReplayMemory(self.replay_memory_size)
                epsilon = self.epsilon_init

                # Initialize target network
                target_dqn = DQN(num_state, num_action, hidden_dim=HIDDEN_DIM).to(device)
                target_dqn.load_state_dict(policy_dqn.state_dict())
                target_dqn.eval()

                # Optimizer
                self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)

                steps = 0
                best_reward = float("-inf")
                print("Training started...")

            else:
                # Check if best model exists in runs/
                if not os.path.exists(self.MODEL_FILE):
                    raise FileNotFoundError(
                        f"\nNo trained model found: {self.MODEL_FILE}\n"
                        "Please train the agent first using --train."
                    )

                # Load best saved model
                checkpoint = torch.load(self.MODEL_FILE, map_location=device, weights_only=True)
                policy_dqn.load_state_dict(checkpoint)
                policy_dqn.eval()
                print(f"\nSuccessfully loaded best model:\n{self.MODEL_FILE}\n")

            # Infinite loop for training; fixed episodes for evaluation
            episode_iter = itertools.count() if is_training else range(eval_episodes)

            for episode in episode_iter:
                state, _ = env.reset()
                state = torch.tensor(state, dtype=torch.float, device=device)

                terminated = False
                truncated = False
                episode_reward = 0

                while not terminated and not truncated and episode_reward < self.reward_threshold:
                    # Epsilon-greedy in training; greedy best-model policy in eval
                    if is_training and random.random() < epsilon:
                        action = 1 if random.random() < self.explore_flap_prob else 0
                        action = torch.tensor(action, dtype=torch.long, device=device)
                    else:
                        with torch.no_grad():
                            action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()

                    # Environment step
                    next_state, reward, terminated, truncated, _ = env.step(action.item())
                    episode_reward += reward

                    # Convert next state and reward to tensors
                    next_state = torch.tensor(next_state, dtype=torch.float, device=device)
                    reward = torch.tensor(reward, dtype=torch.float, device=device)

                    if is_training:
                        # Store experience
                        memory.append((state, action, next_state, reward, terminated))

                        # Start learning after replay warm-up
                        if len(memory) > self.min_replay_size:
                            mini_batch = memory.sample(self.mini_batch_size)
                            self.optimize(mini_batch, policy_dqn, target_dqn)
                            steps += 1

                            # Synchronize target network
                            if steps >= self.network_sync_rate:
                                target_dqn.load_state_dict(policy_dqn.state_dict())
                                steps = 0

                        # Epsilon decay
                        epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                    state = next_state

                # Print episode results
                if not is_training:
                    print(f"Eval Episode: {episode + 1}/{eval_episodes} | Reward: {episode_reward:.1f}")
                elif (episode + 1) % 10 == 0:
                    print(f"Episode: {episode + 1} | Reward: {episode_reward:.1f} | Epsilon: {epsilon:.3f}")

                if is_training and episode_reward > best_reward:
                    # Save best-performing model
                    log_msg = f"Best reward = {episode_reward} for episode {episode + 1}"
                    print(log_msg)

                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")

                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward

        except KeyboardInterrupt:
            print("\nExecution stopped by user.")

        finally:
            # Close environment
            env.close()

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # Extract experiences
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations, dtype=torch.float, device=device)

        # Calculate target Q-values
        with torch.no_grad():
            target_q = rewards + (1 - terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]

        # Calculate predicted Q-values
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze(dim=1)

        # Calculate loss
        loss = self.loss_fn(current_q, target_q)

        # Optimize policy network
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), 10.0)
        self.optimizer.step()


if __name__ == "__main__":
    # Command-line arguments
    parser = argparse.ArgumentParser(description="Train or evaluate DQN agent.")
    parser.add_argument("hyperparameters", help="Hyperparameter configuration name")
    parser.add_argument("--train", action="store_true", help="Run training mode")
    parser.add_argument("--episodes", type=int, default=1, help="Number of evaluation episodes (default: 1)")
    args = parser.parse_args()

    # Initialize agent
    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True, render=False)
    else:
        dql.run(is_training=False, render=True, eval_episodes=args.episodes)