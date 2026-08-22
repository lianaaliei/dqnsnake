# 🐍 DQN Snake — Reinforcement Learning From Scratch

A Deep Q-Network agent that learns to play Snake through nothing but trial, error, and reward. No PyTorch. No TensorFlow. No OpenAI Gym. The neural network (forward *and* backward pass), the Bellman update, the experience replay buffer, and the target network are all hand-implemented with just `numpy`.

This is the same core algorithm family — DQN, DeepMind 2015 — that first learned to play Atari games directly from trial and error, well above human level, with no one telling it the rules.

## What's implemented from scratch

- **A Q-network**: given the game state, predicts the expected future reward of each possible action — built on the same hand-written Dense + ReLU + Adam layers as `NeuralForge`
- **Epsilon-greedy exploration**: mostly takes its best-known action, but keeps a decaying chance of trying something random — without this the agent never discovers good strategies in the first place
- **Experience replay**: instead of learning from moves in the order they happened (highly correlated, unstable), it stores thousands of past `(state, action, reward, next_state)` transitions and trains on random batches. This is a large part of *why* DQN actually converges instead of oscillating
- **A target network**: a slow-moving copy of the Q-network used to compute TD-targets, synced only periodically — without this the network is chasing a constantly-moving target
- **The Bellman equation** as the literal training signal:
  `target = reward + γ · max Q_target(next_state, a')`
  and the network is trained to minimize `(Q(state,action) − target)²`

No part of "how to play Snake" is coded anywhere. The agent starts by driving straight into walls; every bit of skill it ends up with came from ~500 games and the equation above.

## Run it

```bash
pip install numpy matplotlib pillow

python dqn_snake.py --episodes 500 --out dqn_snake
```

Produces:
- `dqn_snake_progress.png` — score per episode across training (the proof it's actually learning, not scripted)
- `dqn_snake_demo.gif` — the trained agent playing a full game, greedy (no exploration)

## Why it's cool
Watch the progress chart: dead flat at zero for the first ~50 episodes (pure random flailing), then a steady, unmistakable climb as the Bellman equation slowly reshapes the network's weights into something that can see two moves ahead. The demo game is not cherry-picked scripted behavior — it's the literal greedy policy of whatever the network learned.
