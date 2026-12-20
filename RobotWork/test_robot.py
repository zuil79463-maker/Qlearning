"""运行：python -m unittest discover -s RobotWork -p test_robot.py -v"""

import heapq
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
from draw_map import Player
from task import CARRIED, DELIVERED, DIRECTIONS, Episode, State, TransportTask


class RulesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = TransportTask()

    def test_all_edges_match_original_map_and_are_symmetric(self):
        for x in range(16):
            for y in range(16):
                for d, direction in enumerate(DIRECTIONS):
                    player = Player()
                    player.position = (x, y)
                    player.move(direction)
                    neighbor = self.task.moves[x, y, d]
                    self.assertEqual(player.position, neighbor)
                    if neighbor != (x, y):
                        self.assertEqual(self.task.moves[neighbor[0], neighbor[1], (d + 2) % 4], (x, y))

    def test_turns_and_collision_count(self):
        episode = Episode(self.task)
        with self.assertRaises(ValueError):
            episode.advance(3)
        self.assertEqual(episode.steps, 0)
        episode.advance(1)
        self.assertEqual(episode.steps, 1)
        self.assertEqual(episode.state.direction, 3)
        episode.advance(1)
        self.assertEqual(episode.state.direction, 2)
        episode.advance(0)  # 起点往下越界
        self.assertEqual(episode.steps, 2)
        self.assertEqual(episode.collisions, 1)
        self.assertEqual(episode.state.position, (0, 0))
        episode.advance(1)
        episode.advance(1)
        episode.advance(0)
        self.assertEqual(episode.steps, 5)
        self.assertEqual(episode.moves, 1)
        self.assertEqual(episode.turns, 4)
        self.assertEqual(episode.state.position, (0, 1))

    def test_capacity_and_overlapping_balls(self):
        task = TransportTask((0, 0), (0, 0))
        self.assertEqual(task.initial.statuses, (CARRIED, 0))
        state, events = task._settle(State(7, 7, 0, CARRIED, 0))
        self.assertEqual(state.statuses, (DELIVERED, 0))
        self.assertEqual(events, ["deliver_blue"])
        state, _ = task._settle(State(0, 0, 0, DELIVERED, 0))
        self.assertEqual(state.statuses, (DELIVERED, CARRIED))

    def test_ball_already_on_target(self):
        task = TransportTask((7, 7), (8, 8))
        state, events = task._settle(State(7, 7))
        self.assertEqual(state.blue, DELIVERED)
        self.assertEqual(events, ["pickup_blue", "deliver_blue"])
        _, events = task._settle(state)
        self.assertEqual(events, [])

    def test_unreachable_and_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "不可达"):
            TransportTask((3, 4), (12, 12))
        with self.assertRaises(ValueError):
            TransportTask((-1, 0), (10, 10))

    def test_search_replay_and_event_counts(self):
        actions, _ = self.task.solve()
        episode = Episode(self.task)
        events = []
        for action in actions:
            episode.advance(action)
            events.extend(episode.events)
        self.assertTrue(episode.state.complete)
        self.assertEqual(episode.steps, len(actions))
        self.assertEqual(episode.collisions, 0)
        for event in ("pickup_blue", "pickup_red", "deliver_blue", "deliver_red"):
            self.assertEqual(events.count(event), 1)
        self.assertEqual(self.task.describe_path(actions, "test")["steps"], episode.steps)

    def test_bfs_matches_independent_macro_dijkstra(self):
        # 用“转向任意方向后移动”的加权边独立核对 BFS。
        # 独立按最少90°转向次数加一次移动计成本，不复用 BFS 动作展开。
        for blue, red in [((3, 4), (10, 10)), ((0, 0), (0, 0)),
                          ((7, 7), (8, 8)), ((8, 8), (7, 7))]:
            task = TransportTask(blue, red)
            tie = itertools.count()
            queue = [(0, next(tie), task.initial)]
            costs = {task.initial: 0}
            while queue:
                cost, _, state = heapq.heappop(queue)
                if cost != costs[state]:
                    continue
                if state.complete:
                    break
                for direction in range(4):
                    position = task.moves[state.x, state.y, direction]
                    if position == state.position:
                        continue
                    result, _ = task._settle(State(*position, direction, *state.statuses))
                    quarter_turns = min((direction-state.direction) % 4, (state.direction-direction) % 4)
                    next_cost = cost + 1 + quarter_turns
                    if next_cost < costs.get(result, float("inf")):
                        costs[result] = next_cost
                        heapq.heappush(queue, (next_cost, next(tie), result))
            actions, _ = task.solve()
            self.assertEqual(len(actions), cost)


class EnvironmentTests(unittest.TestCase):
    def test_gym_and_sb3_contract(self):
        from gymnasium.utils.env_checker import check_env
        from robot_env import RobotEnv
        from stable_baselines3.common.env_checker import check_env as sb3_check
        check_env(RobotEnv(), skip_render_check=True)
        sb3_check(RobotEnv())

    def test_timeout_seed_and_terminal_rewards(self):
        from robot_env import RobotEnv
        env = RobotEnv(max_actions=1, shaping=0)
        self.assertEqual(env.action_space.n, 3)
        obs, _ = env.reset(seed=12)
        other, _ = env.reset(seed=12)
        self.assertTrue((obs == other).all())
        _, reward, terminated, truncated, info = env.step(1)
        self.assertEqual(reward, -1)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["task_steps"], 1)
        with self.assertRaises(RuntimeError):
            env.step(0)
        env = RobotEnv(shaping=0)
        env.reset()
        for action in env.task.solve()[0]:
            obs, reward, terminated, truncated, info = env.step(action)
            self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertGreaterEqual(reward, 149)
        self.assertTrue(info["is_success"])

    def test_shaping_preserves_undiscounted_step_objective(self):
        from robot_env import RobotEnv
        env = RobotEnv()
        env.reset()
        actions, _ = env.task.solve()
        for action in actions:
            env.step(action)
        expected = -len(actions) + 210 + .5 * env.task.remaining_distance(env.task.initial)
        self.assertEqual(env.session.total_reward, expected)
        # 四次左转回到同一状态，整形奖励不能凭空产生额外收益。
        env.reset()
        state = env.session.state
        for _ in range(4):
            env.step(1)
        self.assertEqual(env.session.state, state)
        self.assertEqual(env.session.total_reward, -4)

    def test_q_learning_state_encoding_and_save_load(self):
        from robot_env import RobotEnv
        from q_agent import QAgent
        env = RobotEnv()
        obs, _ = env.reset()
        agent = QAgent(planning_steps=0)
        self.assertEqual(agent.key(obs), (0, 0, 0, 0, 0))
        next_obs, reward, terminated, _, _ = env.step(1)
        self.assertEqual(agent.key(next_obs), (0, 0, 3, 0, 0))
        agent.update(obs, 1, reward, next_obs, terminated)
        self.assertEqual(agent.values(obs)[1], -.25)
        self.assertEqual(len(agent.values(obs)), 3)
        self.assertLess(max(agent.select(obs, 1.) for _ in range(100)), 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'q_table.json'
            agent.save(path)
            loaded = QAgent.load(path)
            self.assertTrue((loaded.values(obs) == agent.values(obs)).all())
            self.assertEqual(loaded.predict(obs), agent.predict(obs))

    @patch('viewer.PathViewer', autospec=True)
    def test_run_modes_do_not_export_removed_files(self, viewer_class):
        from train import main
        removed = {"optimal_path.json", "partial_path.json", "exploration.jsonl"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for algorithm in ("qlearning", "dqn"):
                trained = root / algorithm
                with patch('builtins.print'):
                    main(['--algorithm', algorithm, '--timesteps', '20',
                          '--output', str(trained)])
                names = {p.name for p in trained.iterdir()}
                self.assertFalse(names & removed)
                self.assertTrue({"config.json", "episodes.csv", "policy_path.json",
                                 "metrics.json"}.issubset(names))
                model = trained / ('q_table.json' if algorithm == 'qlearning' else 'model.zip')
                self.assertTrue(model.is_file())
                played = root / (algorithm + '_play')
                with patch('builtins.print'):
                    main(['--mode', 'play', '--model', str(model), '--test-episodes', '1',
                          '--output', str(played)])
                self.assertEqual({p.name for p in played.iterdir()},
                                 {"config.json", "policy_path.json"})
            solved = root / 'solve'
            with patch('builtins.print'):
                main(['--mode', 'solve', '--output', str(solved)])
            self.assertEqual({p.name for p in solved.iterdir()}, {"config.json"})
            self.assertEqual(viewer_class.call_count, 5)
            self.assertEqual(viewer_class.return_value.close.call_count, 5)

    def test_manual_mode_is_rejected_and_headless_training_is_explicit(self):
        import draw_map
        from train import parser
        self.assertFalse(hasattr(draw_map, 'manual_main'))
        self.assertTrue(parser().parse_args(['--headless']).headless)
        with patch('sys.stderr'):
            with self.assertRaises(SystemExit) as raised:
                parser().parse_args(['--manual'])
            self.assertEqual(raised.exception.code, 2)

    @patch('viewer.PathViewer', autospec=True)
    def test_headless_resume_preserves_source_and_counts_total_budget(self, viewer_class):
        from train import main
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            original = Path(directory) / 'original'
            main(['--headless', '--timesteps', '5', '--planning-steps', '0', '--output', str(original)])
            snapshot = (original / 'q_table.json').read_bytes()
            resumed = Path(directory) / 'resumed'
            result = main(['--headless', '--resume', str(original / 'q_table.json'),
                           '--timesteps', '12', '--planning-steps', '0', '--output', str(resumed)])
            self.assertEqual((original / 'q_table.json').read_bytes(), snapshot)
            self.assertEqual(result['training_actions'], 12)
            self.assertEqual(result['training_actions_this_run'], 7)
            self.assertEqual(result['resumed_training_actions'], 5)
            saved = json.loads((resumed / 'q_table.json').read_text())
            self.assertEqual(saved['real_updates'], 12)
            status = json.loads((resumed / 'training_status.json').read_text())
            self.assertEqual(status['status'], 'completed')
            self.assertTrue(status['budget_complete'])
            self.assertEqual(status['training_actions'], 12)
            bad_output = Path(directory) / 'wrong_balls'
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                main(['--headless', '--resume', str(original / 'q_table.json'), '--planning-steps', '0',
                      '--blue', '1', '1', '--output', str(bad_output)])
            self.assertFalse(bad_output.exists())
            viewer_class.assert_not_called()

    @patch('viewer.PathViewer', autospec=True)
    def test_invalid_play_model_is_reported_before_creating_window_or_output(self, viewer_class):
        import io
        from train import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'config.json'
            config.write_text(json.dumps(dict(algorithm='qlearning', blue=[3, 4], red=[10, 10],
                                             action_names=['forward', 'left_90', 'right_90'])))
            wrong = root / 'best_path.json'
            wrong.write_text(json.dumps(dict(actions=[0, 1], success=True)))
            damaged = root / 'damaged.json'
            damaged.write_text('{')
            for model, message in [(config, '配置文件'), (wrong, '不是有效的 Q 表'),
                                   (damaged, '无法读取'), (root / 'missing.json', '指定已保存')]:
                output = root / 'output'
                error = io.StringIO()
                with patch('sys.stderr', error), self.assertRaises(SystemExit) as raised:
                    main(['--mode', 'play', '--model', str(model), '--output', str(output)])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, error.getvalue())
                self.assertFalse(output.exists())
            viewer_class.assert_not_called()

    def test_recorder_saves_best_path_and_episode_statistics(self):
        from robot_env import RobotEnv
        from train import RunRecorder
        task = TransportTask()
        actions, _ = task.solve()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            recorder = RunRecorder(directory, task, len(actions))
            env = RobotEnv(task, recorder=recorder)
            env.reset()
            for action in actions:
                env.step(action)
            recorder.close()
            best = json.loads((directory / "best_path.json").read_text(encoding="utf-8"))
            self.assertEqual(best["actions"], actions)
            self.assertEqual(best["gap"], 0)
            self.assertEqual({p.name for p in directory.iterdir()},
                             {"best_path.json", "episodes.csv"})


class RepeatedEvaluationTests(unittest.TestCase):
    def test_each_successful_round_resets_and_calls_model_again(self):
        from evaluation import run_model_tests
        from unittest.mock import MagicMock
        task = TransportTask()
        actions, _ = task.solve()
        calls = []
        class Model:
            def predict(self, obs, deterministic=True):
                self.assert_deterministic = deterministic
                action = actions[len(calls) % len(actions)]
                calls.append(tuple(obs))
                return action, None
            def update(self, *args):
                raise AssertionError('Test mode must not learn')
        model = Model()
        viewer = MagicMock()
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            result = run_model_tests(model, task, 1000, viewer, Path(directory), test_episodes=3)
            summary = result['test_summary']
            self.assertEqual(summary['completed_rounds'], 3)
            self.assertEqual(summary['success_rate'], 1)
            self.assertEqual(summary['optimal_rate'], 1)
            self.assertEqual(summary['mean_success_steps'], len(actions))
            self.assertEqual(len(calls), 3*len(actions))
            self.assertEqual(calls[0], calls[len(actions)])
            self.assertTrue(model.assert_deterministic)
            self.assertEqual(json.loads((Path(directory)/'policy_path.json').read_text(encoding='utf-8')),
                             json.loads(json.dumps(result)))
            self.assertEqual(len(list(Path(directory).iterdir())), 1)

    def test_failed_rounds_repeat_without_mutating_q_model(self):
        from evaluation import run_model_tests
        from q_agent import QAgent
        from unittest.mock import MagicMock
        model = QAgent(seed=42)
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            root = Path(directory)
            model.save(root/'before.json')
            result = run_model_tests(model, TransportTask(), 3, MagicMock(), root, test_episodes=4)
            model.save(root/'after.json')
            self.assertEqual(json.loads((root/'before.json').read_text()),
                             json.loads((root/'after.json').read_text()))
            summary = result['test_summary']
            self.assertEqual(summary['completed_rounds'], 4)
            self.assertEqual(summary['failures'], 4)
            self.assertEqual(summary['total_actions'], 12)
            self.assertIsNone(summary['mean_success_steps'])

    def test_default_loop_stops_on_window_close_and_keeps_completed_statistics(self):
        from evaluation import run_model_tests
        from q_agent import QAgent
        from task import ViewerClosed
        from unittest.mock import MagicMock
        viewer = MagicMock()
        def close_in_fourth_round(env):
            if env.episode_number == 4 and len(env.session.actions) == 1:
                raise ViewerClosed()
        viewer.show_test.side_effect = close_in_fourth_round
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            root = Path(directory)
            with self.assertRaises(ViewerClosed):
                run_model_tests(QAgent(), TransportTask(), 3, viewer, root)
            summary = json.loads((root/'policy_path.json').read_text(encoding='utf-8'))['test_summary']
            self.assertTrue(summary['interrupted'])
            self.assertEqual(summary['completed_rounds'], 3)
            self.assertEqual(summary['failures'], 3)
            self.assertEqual(summary['total_actions'], 10)


class DynaTests(unittest.TestCase):
    @patch('viewer.PathViewer', autospec=True)
    def test_training_continues_updating_after_optimal_episode(self, viewer_class):
        import numpy as np
        from q_agent import QAgent
        from stable_baselines3 import DQN
        from train import main
        actions, _ = TransportTask().solve()
        budget = 600
        with tempfile.TemporaryDirectory() as directory:
            for algorithm in ('qlearning', 'dqn'):
                viewer_class.return_value.history = []
                counter = [0]
                def next_action(*args, **kwargs):
                    action = actions[counter[0] % len(actions)]
                    counter[0] += 1
                    if algorithm == 'dqn':
                        return np.array([action]), np.array([action])
                    return action
                target = 'q_agent.QAgent.select' if algorithm == 'qlearning' else 'stable_baselines3.DQN._sample_action'
                output = Path(directory)/algorithm
                with patch(target, next_action), patch('builtins.print'):
                    metrics = main(['--algorithm', algorithm, '--timesteps', str(budget),
                                    '--planning-steps', '2', '--output', str(output)])
                self.assertEqual(metrics['training_actions'], budget)
                self.assertEqual(metrics['first_optimal_exploration_action'], len(actions))
                self.assertEqual(metrics['training_actions_after_first_optimal'], budget-len(actions))
                self.assertEqual(metrics['optimal_episodes'], budget//len(actions))
                if algorithm == 'qlearning':
                    saved = QAgent.load(output/'q_table.json')
                    self.assertEqual(saved.real_updates, budget)
                    self.assertEqual(saved.planning_updates, budget*2)
                else:
                    saved = DQN.load(output/'model.zip', device='cpu')
                    self.assertEqual(saved.num_timesteps, budget)
                    self.assertGreater(saved._n_updates, 0)
                best = json.loads((output/'best_path.json').read_text(encoding='utf-8'))
                self.assertEqual(best['steps'], len(actions))
                viewer_class.return_value.replay.assert_called()

    def test_planning_propagates_observed_reward_and_respects_terminal(self):
        from q_agent import QAgent
        from robot_env import RobotEnv
        env = RobotEnv()
        start, _ = env.reset()
        middle, *_ = env.step(1)
        terminal, *_ = env.step(1)
        agent = QAgent(seed=42, learning_rate=.5, planning_steps=100)
        agent.values(terminal)[:] = 100  # 终止转移不能 bootstrap 到这个值。
        agent.update(start, 1, 0, middle, False)
        agent.update(middle, 1, 4, terminal, True)
        self.assertGreater(agent.values(start)[1], 0)
        self.assertLessEqual(agent.values(middle)[1], 4)
        self.assertEqual(agent.real_updates, 2)
        self.assertEqual(agent.planning_updates, 200)
        self.assertEqual(set(agent.model), {(agent.key(start), 1), (agent.key(middle), 1)})

    def test_serialization_preserves_planning_and_random_streams(self):
        from q_agent import QAgent
        from robot_env import RobotEnv
        env = RobotEnv()
        obs, _ = env.reset()
        agent = QAgent(seed=9, planning_steps=3)
        for _ in range(25):
            action = agent.select(obs, .5)
            next_obs, reward, done, _, _ = env.step(action)
            agent.update(obs, action, reward, next_obs, done)
            obs = next_obs
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'q_table.json'
            agent.save(path)
            restored = QAgent.load(path)
            for _ in range(25):
                action = agent.select(obs, .5)
                self.assertEqual(restored.select(obs, .5), action)
                next_obs, reward, done, _, _ = env.step(action)
                for learner in (agent, restored):
                    learner.update(obs, action, reward, next_obs, done)
                obs = next_obs
            agent.save(path)
            other = Path(directory) / 'restored.json'
            restored.save(other)
            self.assertEqual(json.loads(path.read_text()), json.loads(other.read_text()))
            legacy = dict(gamma=1, learning_rate=.25,
                          table=[[[0, 0, 0, 0, 0], [1, 2, 3, 4]]])
            path.write_text(json.dumps(legacy))
            with self.assertRaisesRegex(ValueError, '重新训练'):
                QAgent.load(path)
            legacy['table'][0][1] = [1, 2, 3]
            path.write_text(json.dumps(legacy))
            old = QAgent.load(path)
            self.assertEqual(old.planning_steps, 0)
            self.assertEqual(old.values(env.reset()[0]).tolist(), [1, 2, 3])

    @patch('viewer.PathViewer', autospec=True)
    def test_multi_seed_comparison_and_failed_run_statistics(self, viewer_class):
        from train import main
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'comparison'
            with patch('builtins.print'):
                summary = main(['--timesteps', '100', '--seeds', '11', '22',
                                '--compare-planning', '0', '2', '--output', str(output)])
            self.assertTrue(summary['complete'])
            self.assertEqual(summary['completed_runs'], 4)
            for row in summary['runs']:
                self.assertEqual(row['real_updates'], 100)
                self.assertEqual(row['planning_updates'], row['planning_steps'] * 100)
                self.assertFalse(row['policy_success'])
                self.assertIsNone(row['policy_steps'])
                self.assertIsNone(row['policy_gap'])
                self.assertTrue((Path(row['output']) / 'q_table.json').is_file())
            self.assertTrue((output / 'seed_results.csv').is_file())
            self.assertTrue((output / 'group_results.csv').is_file())
            for group in summary['groups']:
                self.assertEqual(group['policy_success_rate'], 0)
                self.assertIsNone(group['successful_policy_steps_mean'])
            # 相同种子的单次训练必须与批量实验完全一致。
            single = Path(directory) / 'single'
            with patch('builtins.print'):
                main(['--timesteps', '100', '--seed', '11',
                      '--planning-steps', '2', '--output', str(single)])
            batch_model = json.loads((output / 'planning_2/seed_11/q_table.json').read_text())
            self.assertEqual(batch_model, json.loads((single / 'q_table.json').read_text()))

    def test_aggregation_reports_success_and_failures_separately(self):
        from experiments import aggregate_results
        rows = [dict(planning_steps=10, policy_success=True, policy_steps=78,
                     policy_gap=0, training_seconds=2),
                dict(planning_steps=10, policy_success=False, policy_steps=None,
                     policy_gap=None, training_seconds=4)]
        group, = aggregate_results(rows)
        self.assertEqual(group['policy_success_rate'], .5)
        self.assertEqual(group['policy_optimal_rate'], .5)
        self.assertEqual(group['successful_policy_steps_mean'], 78)
        self.assertEqual(group['training_seconds_mean'], 3)


class ViewerTests(unittest.TestCase):
    def test_live_test_panel_displays_aggregate_results(self):
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
        from viewer import PathViewer
        from robot_env import RobotEnv
        task = TransportTask()
        viewer = PathViewer(task, len(task.solve()[0]), speed=240)
        env = RobotEnv(task)
        env.reset()
        try:
            viewer.test_summary = dict(completed_rounds=4, successes=3, success_rate=.75,
                                       optimal_rate=.5, mean_success_steps=70, best_success_steps=69)
            viewer.show_test(env)
            rows = viewer._panel_rows(env.session, episode=5, total=300)
            self.assertIn('模型循环测试中', rows)
            self.assertIn('完成：4 成功：3 失败：1', rows)
            self.assertIn('成功率：75.0%', rows)
            self.assertLessEqual(len(rows), 10)
        finally:
            viewer.close()

    def test_optimal_training_status_continues_until_budget_is_exhausted(self):
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
        from viewer import PathViewer
        task = TransportTask()
        actions, _ = task.solve()
        viewer = PathViewer(task, len(actions))
        try:
            viewer.best_steps = len(actions)
            viewer.training_budget = 600
            viewer.training_actions = len(actions)
            session = Episode(task)
            for action in actions:
                session.advance(action)
            self.assertIn('已找到最优，继续学习', viewer._panel_rows(session))
            self.assertIn('已找到最优，继续学习', viewer._panel_rows(Episode(task)))
            viewer.paused = True
            self.assertIn('已找到最优，已暂停', viewer._panel_rows(session))
            viewer.training_actions = 600
            self.assertIn('训练预算已完成', viewer._panel_rows(session))
            replay = viewer._begin_replay(('最优回放', actions))
            for action in actions:
                replay.advance(action)
            self.assertIn('已完成：达到最优', viewer._panel_rows(replay))
        finally:
            viewer.close()

    def test_compact_replay_panel_updates_results_and_resets_on_switch(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from viewer import PathViewer
        from robot_env import RobotEnv
        task = TransportTask((13, 4), (4, 10))
        actions, _ = task.solve()
        viewer = PathViewer(task, len(actions))
        viewer.best_steps = 157
        viewer.training_episode = 131
        viewer.training_actions = 100000
        chosen = ("BFS 精确最优（非学习路径）", actions)
        try:
            session = viewer._begin_replay(chosen)
            env = RobotEnv(task)
            env.reset()
            for action in actions:
                session.advance(action)
                env.step(action)
                self.assertEqual(session.reward, env.session.reward)
                self.assertEqual(session.total_reward, env.session.total_reward)
            rows = viewer._panel_rows(session)
            self.assertEqual(session.steps, 80)
            self.assertIn("已完成：达到最优", rows)
            self.assertIn("回放进度：80/80 动作", rows)
            self.assertIn("Step：80  动作：前进", rows)
            self.assertIn("最优 Step：80  最佳：157", rows)
            self.assertLessEqual(len(rows), 10)
            self.assertGreater(session.total_reward, 0)
            viewer.draw(session)
            # 切换到较长的成功路径，不能沿用上一条路径的零差距和奖励。
            session = viewer._begin_replay(("学习路径", [1, 2] + actions))
            self.assertEqual(session.total_reward, 0)
            self.assertIn("Step：0  动作：路径开始", viewer._panel_rows(session))
            for action in [1, 2] + actions:
                session.advance(action)
            self.assertIn("Step：82  动作：前进", viewer._panel_rows(session))
            self.assertIn("已完成：成功投放", viewer._panel_rows(session))
            session = viewer._begin_replay(chosen)
            self.assertEqual(session.steps, 0)
            self.assertEqual(session.reward, 0)
            self.assertEqual(session.total_reward, 0)
            self.assertEqual(viewer.best_steps, 157)
        finally:
            viewer.close()

    def test_closing_training_window_saves_model_without_trajectory_exports(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        import pygame
        from viewer import PathViewer
        from train import main
        original_show = PathViewer.show

        def close_after_five_actions(viewer, env):
            if len(env.session.actions) == 5:
                pygame.event.post(pygame.event.Event(pygame.QUIT))
            original_show(viewer, env)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with patch.object(PathViewer, "show", close_after_five_actions):
                main(["--timesteps", "100", "--speed", "240", "--output", str(output)])
            self.assertTrue((output / "q_table.json").is_file())
            self.assertEqual({p.name for p in output.iterdir()},
                             {"q_table.json", "config.json", "episodes.csv", "training_status.json"})
            status = json.loads((output / 'training_status.json').read_text())
            self.assertEqual(status['status'], 'interrupted')
            self.assertFalse(status['budget_complete'])
            self.assertLess(status['training_actions'], status['requested_actions'])

    def test_drawing_and_controls_with_dummy_display(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        import pygame
        from viewer import PathViewer, ViewerClosed
        from robot_env import RobotEnv
        task = TransportTask()
        actions, _ = task.solve()
        viewer = PathViewer(task, len(actions), speed=240)
        env = RobotEnv(task)
        env.reset()
        try:
            viewer.draw(env.session)
            for action in actions:
                env.step(action)
                viewer.draw(env.session)
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
            viewer._events()
            self.assertTrue(viewer.paused)
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
            viewer._events()
            self.assertTrue(viewer.single_step)
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_o))
            self.assertIn(pygame.K_o, viewer._events())
            with tempfile.TemporaryDirectory() as directory:
                pygame.image.save(viewer.screen, str(Path(directory) / "frame.png"))
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            with self.assertRaises(ViewerClosed):
                viewer._events()
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main()
