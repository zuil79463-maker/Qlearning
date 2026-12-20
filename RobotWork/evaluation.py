"""Repeated live evaluation; reset the task and ask the model again every round."""

import json

from robot_env import RobotEnv


class TestRecorder:
    def __init__(self, task, optimal_steps, directory, viewer):
        self.task = task
        self.optimal_steps = optimal_steps
        self.directory = directory
        self.viewer = viewer
        self.rounds = self.successes = self.optimal_rounds = self.success_steps = 0
        self.best_steps = None
        self.latest = None

    def summary(self, total_actions):
        return dict(completed_rounds=self.rounds, successes=self.successes,
                    failures=self.rounds-self.successes, optimal_rounds=self.optimal_rounds,
                    success_rate=self.successes/self.rounds if self.rounds else 0.0,
                    optimal_rate=self.optimal_rounds/self.rounds if self.rounds else 0.0,
                    mean_success_steps=self.success_steps/self.successes if self.successes else None,
                    best_success_steps=self.best_steps, total_actions=total_actions,
                    deterministic=True, fixed_initial_state=True, learning=False)

    def __call__(self, env):
        session = env.session
        self.rounds += 1
        if session.state.complete:
            self.successes += 1
            self.success_steps += session.steps
            self.optimal_rounds += int(session.steps == self.optimal_steps)
            self.best_steps = min(self.best_steps, session.steps) if self.best_steps is not None else session.steps
        self.latest = self.task.describe_path(session.actions, 'RL deterministic policy')
        self.latest['optimal_steps'] = self.optimal_steps
        self.latest['gap'] = session.steps-self.optimal_steps if session.state.complete else None
        self.latest['test_episode'] = self.rounds
        self.viewer.test_summary = self.summary(env.training_steps)
        self.viewer.history.append((self.rounds, session.state.complete, session.steps))
        self.viewer.history = self.viewer.history[-4:]
        self.save(env.training_steps)
        print(f"test_round={self.rounds} success={session.state.complete} step={session.steps} "
              f"gap={self.latest['gap']} success_rate={self.successes/self.rounds:.1%}", flush=True)

    def save(self, total_actions, interrupted=False):
        result = dict(self.latest) if self.latest is not None else dict(
            source='RL deterministic policy', success=None, actions=[], path=[],
            steps=0, gap=None, optimal_steps=self.optimal_steps)
        result['test_summary'] = self.summary(total_actions)
        result['test_summary']['interrupted'] = interrupted
        (self.directory/'policy_path.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        return result


def run_model_tests(model, task, max_actions, viewer, directory, test_episodes=0):
    """0 repeats until the window closes; positive values run that many rounds."""
    if test_episodes < 0:
        raise ValueError('test_episodes must be non-negative')
    optimal_steps = len(task.solve()[0])
    recorder = TestRecorder(task, optimal_steps, directory, viewer)
    env = RobotEnv(task, max_actions, observer=viewer.show_test, recorder=recorder)
    viewer.testing = True
    viewer.replaying = False
    viewer.history = []
    viewer.mode = '模型循环测试（不更新参数）'
    viewer.test_summary = recorder.summary(0)
    finished = False
    print('固定初始状态与确定性策略重复测试，结果通常相同；不代表对新球位的泛化验证。', flush=True)
    try:
        while test_episodes == 0 or recorder.rounds < test_episodes:
            obs, _ = env.reset()
            while not env.session.ended:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, _, _, _ = env.step(action)
        finished = True
    finally:
        # Esc/关窗时也保留最近完成轮次及统计，不把中断的半轮计入失败率。
        result = recorder.save(env.training_steps, interrupted=not finished)
        env.close()
    return result
