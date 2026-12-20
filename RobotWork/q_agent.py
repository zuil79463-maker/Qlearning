"""固定地图的 Dyna-Q；planning_steps=0 时为普通 Q-learning。"""

import json
from pathlib import Path

import numpy as np

from task import ACTION_KEYS


class QAgent:
    def __init__(self, seed=42, learning_rate=.25, gamma=1.0, planning_steps=10):
        if planning_steps < 0:
            raise ValueError("planning_steps 不能为负数")
        self.rng = np.random.default_rng(seed)
        # 规划使用独立随机流，避免额外采样直接消耗探索动作的随机数。
        self.planning_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.planning_steps = planning_steps
        self.table = {}
        self.model = {}
        self.model_keys = []
        self.real_updates = 0
        self.planning_updates = 0

    @staticmethod
    def key(obs):
        return (round(float(obs[0]) * 15), round(float(obs[1]) * 15),
                int(np.argmax(obs[2:6])), int(np.argmax(obs[11:14])),
                int(np.argmax(obs[16:19])))

    def values(self, obs):
        return self._values(self.key(obs))

    def _values(self, key):
        if key not in self.table:
            self.table[key] = np.zeros(len(ACTION_KEYS), dtype=np.float64)
        return self.table[key]

    def select(self, obs, epsilon):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(len(ACTION_KEYS)))
        values = self.values(obs)
        return int(self.rng.choice(np.flatnonzero(values == values.max())))

    def predict(self, obs, deterministic=True):
        values = self.table.get(self.key(obs))
        return (int(np.argmax(values)) if values is not None else 0), None

    def update(self, obs, action, reward, next_obs, terminated):
        state, next_state = self.key(obs), self.key(next_obs)
        action, reward, terminated = int(action), float(reward), bool(terminated)
        if action not in range(len(ACTION_KEYS)):
            raise ValueError("仅支持前进、左转90°、右转90°三个动作")
        self._update(state, action, reward, next_state, terminated)
        self.real_updates += 1
        if self.planning_steps == 0:
            return
        key = (state, action)
        if key not in self.model:
            self.model_keys.append(key)
        # 环境是确定性的，只存真实观测到的转移；不调用 BFS 生成经验。
        self.model[key] = (reward, next_state, terminated)
        for index in self.planning_rng.integers(len(self.model_keys), size=self.planning_steps):
            planned_state, planned_action = self.model_keys[index]
            self._update(planned_state, planned_action,
                         *self.model[planned_state, planned_action])
            self.planning_updates += 1

    def _update(self, state, action, reward, next_state, terminated):
        values = self._values(state)
        target = reward if terminated else reward + self.gamma * self._values(next_state).max()
        values[action] += self.learning_rate * (target - values[action])

    def save(self, path):
        data = {"action_names": list(ACTION_KEYS), "gamma": self.gamma, "learning_rate": self.learning_rate,
                "planning_steps": self.planning_steps,
                "real_updates": self.real_updates, "planning_updates": self.planning_updates,
                "rng_state": self.rng.bit_generator.state,
                "planning_rng_state": self.planning_rng.bit_generator.state,
                "model": [[list(s), a, r, list(ns), done]
                          for (s, a), (r, ns, done) in self.model.items()],
                "table": [[list(key), values.tolist()] for key, values in self.table.items()]}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (data.get("action_names", list(ACTION_KEYS)) != list(ACTION_KEYS) or
                any(len(values) != len(ACTION_KEYS) for _, values in data["table"]) or
                any(action not in range(len(ACTION_KEYS)) for _, action, *_ in data.get("model", []))):
            raise ValueError("旧四动作模型含单次180°转身，当前仅支持三动作，请重新训练")
        agent = cls(gamma=data["gamma"], learning_rate=data["learning_rate"],
                    planning_steps=data.get("planning_steps", 0))
        agent.table = {tuple(key): np.asarray(values, dtype=np.float64)
                       for key, values in data["table"]}
        agent.model = {(tuple(s), a): (r, tuple(ns), done)
                       for s, a, r, ns, done in data.get("model", [])}
        agent.model_keys = list(agent.model)
        agent.real_updates = data.get("real_updates", 0)
        agent.planning_updates = data.get("planning_updates", 0)
        if "rng_state" in data:
            agent.rng.bit_generator.state = data["rng_state"]
            agent.planning_rng.bit_generator.state = data["planning_rng_state"]
        return agent
