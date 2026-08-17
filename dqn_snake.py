"""
DQN Snake — Reinforcement Learning From Scratch
==================================================
A Deep Q-Network agent that learns to play Snake through nothing but trial,
error, and reward — no supervised labels, no PyTorch, no TensorFlow, no
OpenAI Gym. The neural network (forward + backward pass), the Bellman
update, the experience replay buffer, and the target network are all
hand-implemented with just numpy.

This is the same core algorithm family (DQN, DeepMind 2015) that first
learned to play Atari games directly from trial and error. The essential
ideas, all implemented here:

  - A Q-network: given the current game state, predicts the expected future
    reward of each possible action
  - Epsilon-greedy exploration: mostly exploit the best known action, but
    keep a decaying chance of trying something random, so the agent
    actually discovers good strategies instead of getting stuck
  - Experience replay: instead of learning from moves in the order they
    happened (highly correlated, unstable), store thousands of past
    (state, action, reward, next_state) transitions and train on random
    batches — this alone is a large part of why DQN actually converges
  - A target network: a slow-moving copy of the Q-network used to compute
    TD-targets, updated only periodically. Without this, the network is
    chasing a constantly-moving target and tends to diverge
  - The Bellman equation as the literal training signal:
        target = reward + gamma * max_a' Q_target(next_state, a')
    and the network is trained to minimize (Q(state,action) - target)^2

No part of "how to play Snake" is programmed anywhere. The agent starts by
moving randomly into walls; every ounce of skill it ends up with came from
thousands of trial-and-error games and the Bellman equation above.

Usage:
    python dqn_snake.py --episodes 400 --out dqn_snake
"""

import argparse
import math
import random
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
