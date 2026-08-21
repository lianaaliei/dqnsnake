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

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Snake environment
# ---------------------------------------------------------------------------
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
DIR_VECS = {UP:(0,-1), DOWN:(0,1), LEFT:(-1,0), RIGHT:(1,0)}

class SnakeEnv:
    def __init__(self, grid=12):
        self.grid = grid
        self.reset()

    def reset(self):
        c = self.grid // 2
        self.snake = [(c,c), (c-1,c), (c-2,c)]
        self.direction = RIGHT
        self.food = self._place_food()
        self.steps_since_food = 0
        self.score = 0
        self.done = False
        return self.get_state()

    def _place_food(self):
        while True:
            p = (int(rng.integers(0,self.grid)), int(rng.integers(0,self.grid)))
            if p not in self.snake:
                return p

    def _danger_at(self, pos):
        x,y = pos
        if x<0 or x>=self.grid or y<0 or y>=self.grid: return True
        if pos in self.snake[:-1]: return True
        return False

    def get_state(self):
        head = self.snake[0]
        dx,dy = DIR_VECS[self.direction]
        # relative directions: straight, right-turn, left-turn
        straight = (head[0]+dx, head[1]+dy)
        right_dir = self._turn(self.direction, +1)
        left_dir = self._turn(self.direction, -1)
        rdx,rdy = DIR_VECS[right_dir]; ldx,ldy = DIR_VECS[left_dir]
        right_cell = (head[0]+rdx, head[1]+rdy)
        left_cell = (head[0]+ldx, head[1]+ldy)

        state = [
            float(self._danger_at(straight)),
            float(self._danger_at(right_cell)),
            float(self._danger_at(left_cell)),
            float(self.direction==UP), float(self.direction==DOWN),
            float(self.direction==LEFT), float(self.direction==RIGHT),
            float(self.food[1] < head[1]),  # food up
            float(self.food[1] > head[1]),  # food down
            float(self.food[0] < head[0]),  # food left
            float(self.food[0] > head[0]),  # food right
        ]
        return np.array(state, dtype=float)

    @staticmethod
    def _turn(direction, delta):
        order = [UP,RIGHT,DOWN,LEFT]
        i = order.index(direction)
        return order[(i+delta) % 4]

    def step(self, action):
        # action: 0=straight, 1=right turn, 2=left turn
        if action==1: self.direction = self._turn(self.direction,+1)
        elif action==2: self.direction = self._turn(self.direction,-1)

        dx,dy = DIR_VECS[self.direction]
        head = self.snake[0]
        new_head = (head[0]+dx, head[1]+dy)

        self.steps_since_food += 1
        reward = -0.01
        self.done = False

        if self._danger_at(new_head) or self.steps_since_food > 100 + 8*len(self.snake):
            self.done = True
            reward = -10
            return self.get_state(), reward, self.done

        self.snake.insert(0, new_head)
        if new_head == self.food:
            self.score += 1
            reward = 10
            self.steps_since_food = 0
            self.food = self._place_food()
        else:
            self.snake.pop()

        return self.get_state(), reward, self.done


# ---------------------------------------------------------------------------
# From-scratch neural network (Dense + Adam), used as the Q-function
# ---------------------------------------------------------------------------
class Dense:
    def __init__(self, n_in, n_out):
        self.W = rng.normal(0, math.sqrt(2.0/n_in), (n_in,n_out))
        self.b = np.zeros(n_out)
        self.mW=np.zeros_like(self.W); self.vW=np.zeros_like(self.W)
        self.mb=np.zeros_like(self.b); self.vb=np.zeros_like(self.b)
        self.x = None

    def forward(self,x):
        self.x = x
        return x@self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T

    def step(self, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
        for p,g,m_attr,v_attr in (("W",self.dW,"mW","vW"),("b",self.db,"mb","vb")):
            m=getattr(self,m_attr); v=getattr(self,v_attr)
            m[:] = beta1*m+(1-beta1)*g
            v[:] = beta2*v+(1-beta2)*(g**2)
            mh = m/(1-beta1**t); vh = v/(1-beta2**t)
            setattr(self,p, getattr(self,p) - lr*mh/(np.sqrt(vh)+eps))

    def clone(self):
        d = Dense.__new__(Dense)
        d.W = self.W.copy(); d.b = self.b.copy()
        return d

    def forward_frozen(self,x):
        return x@self.W + self.b


class ReLU:
    def forward(self,x):
        self.mask = x>0
        return x*self.mask
    def backward(self,dout):
        return dout*self.mask
    def step(self,*a,**k): pass


class QNetwork:
    def __init__(self, n_in, n_hidden, n_out):
        self.l1 = Dense(n_in,n_hidden)
        self.r1 = ReLU()
        self.l2 = Dense(n_hidden,n_hidden)
        self.r2 = ReLU()
        self.l3 = Dense(n_hidden,n_out)
        self.t = 0

    def forward(self,x):
        h = self.r1.forward(self.l1.forward(x))
        h = self.r2.forward(self.l2.forward(h))
        return self.l3.forward(h)

    def backward(self, dout):
        d = self.l3.backward(dout)
        d = self.l2.backward(self.r2.backward(d))
        d = self.l1.backward(self.r1.backward(d))

    def update(self, lr):
        self.t += 1
        for layer in (self.l1,self.l2,self.l3):
            layer.step(lr,self.t)

    def clone_frozen(self):
        clone = QNetwork.__new__(QNetwork)
        clone.l1 = self.l1.clone(); clone.l2 = self.l2.clone(); clone.l3 = self.l3.clone()
        return clone

    def forward_frozen(self,x):
        h = np.maximum(0, x@self.l1.W + self.l1.b)
        h = np.maximum(0, h@self.l2.W + self.l2.b)
        return h@self.l3.W + self.l3.b


# ---------------------------------------------------------------------------
# DQN agent: epsilon-greedy + experience replay + target network
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(self, state_dim=11, n_actions=3, hidden=64, gamma=0.92,
                 lr=0.0008, buffer_size=20000, batch_size=256):
        self.q = QNetwork(state_dim, hidden, n_actions)
        self.target = self.q.clone_frozen()
        self.gamma = gamma
        self.lr = lr
        self.buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.n_actions = n_actions
        self.epsilon = 1.0
        self.eps_min = 0.02
        self.eps_decay = 0.996

    def act(self, state):
        if rng.random() < self.epsilon:
            return int(rng.integers(0, self.n_actions))
        q = self.q.forward(state[None,:])
        return int(np.argmax(q[0]))

    def remember(self, s,a,r,s2,done):
        self.buffer.append((s,a,r,s2,done))

    def sync_target(self):
        self.target = self.q.clone_frozen()

    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return None
        batch = random.sample(self.buffer, self.batch_size)
        states = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch])
        next_states = np.array([b[3] for b in batch])
        dones = np.array([b[4] for b in batch])

        q_next = self.target.forward_frozen(next_states)
        max_q_next = q_next.max(axis=1)
        targets = rewards + self.gamma * max_q_next * (~dones)

        q_pred = self.q.forward(states)
        loss = np.mean((q_pred[np.arange(len(batch)),actions] - targets)**2)

        grad = np.zeros_like(q_pred)
        grad[np.arange(len(batch)), actions] = 2*(q_pred[np.arange(len(batch)),actions] - targets)/len(batch)
        self.q.backward(grad)
        self.q.update(self.lr)
        return loss

    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon*self.eps_decay)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train(episodes, grid=12, out_prefix="dqn_snake"):
    env = SnakeEnv(grid=grid)
    agent = DQNAgent()

    scores, avg_losses = [], []
    target_sync_every = 8

    for ep in range(episodes):
        state = env.reset()
        done = False
        ep_losses = []
        while not done:
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None: ep_losses.append(loss)
            state = next_state
        agent.decay_epsilon()
        if ep % target_sync_every == 0:
            agent.sync_target()

        scores.append(env.score)
        avg_losses.append(np.mean(ep_losses) if ep_losses else 0)
        if ep % 20 == 0 or ep == episodes-1:
            recent = np.mean(scores[-20:])
            print(f"  episode {ep+1}/{episodes}  score={env.score}  avg(last20)={recent:.2f}  eps={agent.epsilon:.3f}")

    return agent, scores, avg_losses


def plot_progress(scores, out_path):
    window = 20
    smooth = np.convolve(scores, np.ones(window)/window, mode='valid')
    fig, ax = plt.subplots(figsize=(9,5))
    fig.patch.set_facecolor('#0B0F19'); ax.set_facecolor('#131a2b')
    ax.plot(scores, color='#3d4460', linewidth=0.8, label='score per episode')
    ax.plot(range(window-1,len(scores)), smooth, color='#22D3EE', linewidth=2.2, label=f'{window}-episode moving average')
    ax.set_xlabel('Episode', color='white'); ax.set_ylabel('Score (food eaten)', color='white')
    ax.set_title('DQN Snake — Learning Progress', color='white', fontsize=14)
    ax.tick_params(colors='white')
    for s in ax.spines.values(): s.set_color('#333a4d')
    leg = ax.legend(facecolor='#131a2b', labelcolor='white')
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, facecolor='#0B0F19')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Render a demo game played by the trained agent
# ---------------------------------------------------------------------------
def render_demo(agent, grid, out_prefix, cell=28, max_steps=400):
    env = SnakeEnv(grid=grid)
    state = env.reset()
    frames = []
    old_eps = agent.epsilon
    agent.epsilon = 0.0  # fully greedy for the demo

    for _ in range(max_steps):
        img = Image.new('RGB', (grid*cell, grid*cell+34), (10,12,20))
        draw = ImageDraw.Draw(img)
        for i in range(grid+1):
            draw.line([(i*cell,34),(i*cell,34+grid*cell)], fill=(22,26,38))
            draw.line([(0,34+i*cell),(grid*cell,34+i*cell)], fill=(22,26,38))
        fx,fy = env.food
        draw.ellipse([fx*cell+4,34+fy*cell+4,fx*cell+cell-4,34+fy*cell+cell-4], fill=(255,110,130))
        for i,(sx,sy) in enumerate(env.snake):
            c = (126,249,255) if i==0 else (60,180,200)
            draw.rectangle([sx*cell+2,34+sy*cell+2,sx*cell+cell-2,34+sy*cell+cell-2], fill=c)
        draw.text((8,8), f"score {env.score}", fill=(255,226,126))
        frames.append(img)

        action = agent.act(state)
        state, reward, done = env.step(action)
        if done:
            frames.extend([frames[-1]]*6)
            break

    agent.epsilon = old_eps
    gif_path = f"{out_prefix}_demo.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=90, loop=0)
    return gif_path, env.score


def main():
    parser = argparse.ArgumentParser(description="DQN Snake — from-scratch reinforcement learning")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--grid", type=int, default=12)
    parser.add_argument("--out", default="dqn_snake")
    args = parser.parse_args()

    print(f"Training DQN agent on {args.grid}x{args.grid} Snake for {args.episodes} episodes...")
    agent, scores, losses = train(args.episodes, grid=args.grid, out_prefix=args.out)

    progress_path = f"{args.out}_progress.png"
    plot_progress(scores, progress_path)
    print(f"Saved {progress_path}")
    print(f"Best score: {max(scores)}, last-20 average: {np.mean(scores[-20:]):.2f}")

    # play a few demo games, keep the best one
    best_gif, best_score = None, -1
    for trial in range(5):
        gif_path, score = render_demo(agent, args.grid, f"{args.out}_trial{trial}")
        print(f"  demo trial {trial}: score {score}")
        if score > best_score:
            best_score = score
            best_gif = gif_path
    import shutil
    shutil.copy(best_gif, f"{args.out}_demo.gif")
    print(f"Best demo score: {best_score} -> saved as {args.out}_demo.gif")


if __name__ == "__main__":
    main()
