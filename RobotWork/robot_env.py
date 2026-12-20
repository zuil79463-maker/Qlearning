"""用于 Q-learning / DQN 的环境；坐标、朝向和搬运状态全部可观察。"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from task import ACTION_NAMES, CARRIED, DELIVERED, Episode, TransportTask


class RobotEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task=None, max_actions=1000, gamma=1.0,
                 shaping=0.5, observer=None, recorder=None):
        super().__init__()
        self.task = task or TransportTask()
        self.max_actions = max_actions
        self.gamma = gamma
        self.shaping = shaping
        self.observer = observer
        self.recorder = recorder
        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        # 角色 xy、方向 one-hot、携带 one-hot、两球 xy 和状态 one-hot。
        self.observation_space = spaces.Box(0.0, 1.0, shape=(31,), dtype=np.float32)
        self.episode_number = 0
        self.session = None
        self.training_steps = 0
        self.epsilon = 1.0

    def _observation(self):
        state = self.session.state
        carrying = (state.statuses.index(CARRIED) + 1
                    if CARRIED in state.statuses else 0)
        values = [state.x / 15, state.y / 15]
        values.extend(float(state.direction == i) for i in range(4))
        values.extend(float(carrying == i) for i in range(3))
        for position, status in zip(self.task.balls, state.statuses):
            values.extend(v / 15 for v in position)
            values.extend(float(status == i) for i in range(3))
        # 固定圈坐标也显式输入，便于理解观测。
        values.extend(v / 15 for target in self.task.targets for v in target)
        # 四向通行情况和到球/圈的迷宫距离，帮助小网络理解固定地图。
        values.extend(float(self.task.moves[state.x, state.y, d] != state.position)
                      for d in range(4))
        values.extend(self.task.distances[p][state.position] / 256
                      for p in self.task.balls + self.task.targets)
        return np.asarray(values, dtype=np.float32)

    def _info(self):
        session = self.session
        return dict(task_steps=session.steps, moves=session.moves, turns=session.turns,
                    collisions=session.collisions, action_count=len(session.actions),
                    delivered=sum(s == DELIVERED for s in session.state.statuses),
                    is_success=session.state.complete)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.session = Episode(self.task, self.max_actions,
                               gamma=self.gamma, shaping=self.shaping)
        self.episode_number += 1
        if self.observer:
            self.observer(self)
        return self._observation(), self._info()

    def step(self, action):
        action = int(action)
        self.session.advance(action)
        reward = self.session.reward
        self.training_steps += 1
        terminated = self.session.state.complete
        truncated = len(self.session.actions) >= self.max_actions and not terminated
        info = self._info()
        if (terminated or truncated) and self.recorder:
            self.recorder(self)
        if self.observer:
            self.observer(self)
        return self._observation(), reward, terminated, truncated, info
