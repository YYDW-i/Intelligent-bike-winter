# -*- coding: utf-8 -*-
"""
无人驾驶自行车 DQN 残差控制模块
------------------------------------------------
定位：不是替代原始视觉循迹，而是在原始规则控制量 x_error1 的基础上学习一个小幅修正量。
建议流程：
1) 先在仿真/离线记录数据中训练；
2) 实车仅加载训练好的模型做推理；
3) 默认不允许在实车上随机探索，避免安全风险。
"""

import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class FeatureQNetwork(nn.Module):
    """基于低维视觉状态向量的 Q 网络。输入不是原始图像，而是由视觉模块提取的结构化状态。"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DQNConfig:
    state_dim: int
    action_deltas: Tuple[int, ...] = (-8, -4, 0, 4, 8)  # 对规则控制量 x_error1 的残差修正
    gamma: float = 0.98
    lr: float = 1e-3
    batch_size: int = 64
    replay_size: int = 20000
    learn_start: int = 500
    target_update_interval: int = 300
    epsilon_start: float = 0.30
    epsilon_final: float = 0.02
    epsilon_decay_steps: int = 20000
    max_grad_norm: float = 5.0
    model_path: str = "pretrained_model/bike_feature_dqn.pth"


class BikeDQNAgent:
    """DQN Agent：经验回放 + Target Network + ε-greedy。"""

    def __init__(self, config: DQNConfig):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_deltas = list(config.action_deltas)
        self.action_dim = len(self.action_deltas)
        self.online_net = FeatureQNetwork(config.state_dim, self.action_dim).to(self.device)
        self.target_net = FeatureQNetwork(config.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=config.lr)
        self.replay = deque(maxlen=config.replay_size)
        self.total_steps = 0
        self.last_loss: Optional[float] = None

    @property
    def epsilon(self) -> float:
        progress = min(1.0, self.total_steps / max(1, self.cfg.epsilon_decay_steps))
        return self.cfg.epsilon_start + progress * (self.cfg.epsilon_final - self.cfg.epsilon_start)

    def act(self, state: np.ndarray, explore: bool = False) -> Tuple[int, int, np.ndarray]:
        """
        返回：action_index, action_delta, q_values
        explore=False 时完全贪心，适合实车推理。
        """
        self.total_steps += 1
        state = np.asarray(state, dtype=np.float32)
        if explore and random.random() < self.epsilon:
            action_index = random.randrange(self.action_dim)
            q_values = np.zeros(self.action_dim, dtype=np.float32)
            return action_index, self.action_deltas[action_index], q_values

        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.online_net(s).squeeze(0)
            action_index = int(torch.argmax(q).item())
            q_values = q.detach().cpu().numpy()
        return action_index, self.action_deltas[action_index], q_values

    def remember(self, state, action_index: int, reward: float, next_state, done: bool):
        self.replay.append((
            np.asarray(state, dtype=np.float32),
            int(action_index),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done),
        ))

    def train_step(self) -> Optional[float]:
        if len(self.replay) < max(self.cfg.learn_start, self.cfg.batch_size):
            return None

        batch = random.sample(self.replay, self.cfg.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(np.asarray(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_sa = self.online_net(states).gather(1, actions)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + self.cfg.gamma * (1.0 - dones) * max_next_q

        loss = F.smooth_l1_loss(q_sa, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        if self.total_steps % self.cfg.target_update_interval == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        self.last_loss = float(loss.item())
        return self.last_loss

    def save(self, path: Optional[str] = None):
        path = path or self.cfg.model_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "state_dim": self.cfg.state_dim,
            "action_deltas": self.action_deltas,
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_steps": self.total_steps,
        }, path)
        print(f"[BikeDQN] saved: {path}")

    def load(self, path: Optional[str] = None, strict: bool = False) -> bool:
        path = path or self.cfg.model_path
        if not os.path.exists(path):
            if strict:
                raise FileNotFoundError(path)
            print(f"[BikeDQN] no model found: {path}")
            return False
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt.get("target_net", ckpt["online_net"]))
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.total_steps = int(ckpt.get("total_steps", 0))
        print(f"[BikeDQN] loaded: {path}")
        return True
