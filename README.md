# GUZW: Deep Reinforcement Learning Labs

My implementations of deep reinforcement learning algorithms in PyTorch, trained on Gym and Atari environments.

<p align="center"><img src="docs/cartpole_comparison.png" width="720" alt="CartPole learning curves"><br>
<sub>Mean episode reward per training epoch, taken from each lab's training log. Every agent reached its lab's goal.
Epoch length and goals (195 or 300) differ between labs, so this shows each run's progress rather than a strict head-to-head.</sub></p>

## Labs

| Lab | Algorithm | Environment | Result (from the logs) |
|---|---|---|---|
| `lab4.ipynb` | Deep Q-Network (experience replay, ε-greedy) | Simple MDPs, then CartPole-v1 | Mean reward 201 after 18 epochs (goal 195) |
| `lab5.ipynb` | Double DQN (separate target network) | CartPole-v1 | Mean reward 231 after 13 epochs (goal 195) |
| `lab6.ipynb` | REINFORCE (policy gradient) | CartPole-v1 | Mean reward 1,000 after 11 epochs (goal 300) |
| `lab7.ipynb` | Actor-Critic | CartPole-v1 | Mean reward 356 after 6 epochs (goal 300) |
| `lab8.ipynb` | DQN with frame buffer and target network | Atari (Gymnasium) | 100k steps of training; average evaluation score 11 |

## Atari DQN: `lab8.ipynb`

<table><tr>
<td align="center" width="50%"><img src="docs/atari_observation.png" width="380"><br><sub>Agent observation: 4 stacked, preprocessed frames</sub></td>
<td align="center" width="50%"><img src="docs/atari_dqn_score.png" width="380"><br><sub>Average score rises as ε decays during training</sub></td>
</tr></table>

`env/` contains the MDP environments used in the early labs (FrozenLake variants, CliffWorld, and simple MDPs for DQN).
Related: [dqn-self-driving-car](https://github.com/dragssvd/dqn-self-driving-car) applies the same ideas to a car learning to drive from pixels.
