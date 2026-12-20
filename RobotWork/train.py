"""强化学习动态训练、精确求解、模型评估和逐动作路径回放的入口。"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

from task import ACTION_KEYS, DEFAULT_BLUE, DEFAULT_RED, TransportTask, ViewerClosed

ROOT = Path(__file__).resolve().parent


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class RunRecorder:
    def __init__(self, directory, task, optimal_steps, viewer=None):
        self.directory = directory
        self.task = task
        self.optimal_steps = optimal_steps
        self.viewer = viewer
        self.best = None
        self.successes = 0
        self.episodes = 0
        self.first_success_action = None
        self.first_optimal_action = None
        self.optimal_episodes = 0
        self.csv_file = (directory / "episodes.csv").open("w", newline="", encoding="utf-8-sig")
        self.writer = csv.DictWriter(self.csv_file, fieldnames=[
            "episode", "success", "steps", "moves", "turns", "collisions",
            "actions", "reward", "optimal_steps", "gap"])
        self.writer.writeheader()

    def __call__(self, env):
        session = env.session
        success = session.state.complete
        gap = session.steps - self.optimal_steps if success else None
        self.successes += int(success)
        self.episodes += 1
        if success and self.first_success_action is None:
            self.first_success_action = env.training_steps
        if success and gap == 0:
            self.optimal_episodes += 1
            if self.first_optimal_action is None:
                self.first_optimal_action = env.training_steps
                print("首次探索到最优路线，将继续探索和更新模型，直到训练动作预算用完或主动退出。", flush=True)
        self.writer.writerow(dict(episode=env.episode_number, success=success,
                                  steps=session.steps, moves=session.moves, turns=session.turns,
                                  collisions=session.collisions, actions=len(session.actions),
                                  reward=round(session.total_reward, 3),
                                  optimal_steps=self.optimal_steps, gap=gap))
        self.csv_file.flush()
        improved = success and (self.best is None or session.steps < self.best["steps"])
        if improved:
            self.best = self.task.describe_path(session.actions, "RL exploration")
            self.best["optimal_steps"] = self.optimal_steps
            self.best["gap"] = gap
            write_json(self.directory / "best_path.json", self.best)
        if self.viewer:
            self.viewer.best_steps = self.best["steps"] if self.best else None
            self.viewer.history.append((env.episode_number, success, session.steps))
            self.viewer.history = self.viewer.history[-10:]
        if improved or env.episode_number % 10 == 0:
            print(f"episode={env.episode_number} success={success} step={session.steps} "
                  f"optimal={self.optimal_steps} gap={gap} reward={session.total_reward:.1f}",
                  flush=True)

    def close(self):
        self.csv_file.close()


def evaluate(model, task, max_actions):
    """独立的确定性策略评估，不把探索中的最好轨迹当成模型表现。"""
    from robot_env import RobotEnv
    env = RobotEnv(task, max_actions)
    obs, _ = env.reset()
    while not env.session.ended:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, _ = env.step(action)
    return task.describe_path(env.session.actions, "RL deterministic policy")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", choices=("train", "solve", "play"), default="train")
    result.add_argument("--algorithm", choices=("qlearning", "dqn"), default="qlearning")
    result.add_argument("--blue", type=int, nargs=2, default=DEFAULT_BLUE, metavar=("X", "Y"))
    result.add_argument("--red", type=int, nargs=2, default=DEFAULT_RED, metavar=("X", "Y"))
    result.add_argument("--timesteps", type=int, default=50000,
                        help="强化学习累计训练动作数，默认50000（含续训前的动作）；达到最优后仍继续训练到此预算")
    result.add_argument("--max-actions", type=int, default=1000, help="每回合动作次数上限")
    result.add_argument("--speed", type=int, default=60, help="动态展示每秒动作数，1～240")
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--planning-steps", type=int, default=10,
                        help="每次实际动作后的 Dyna-Q 规划更新次数；0=普通 Q-learning")
    result.add_argument("--seeds", type=int, nargs="+", help="独立重复训练的随机种子列表")
    result.add_argument("--compare-planning", type=int, nargs="+",
                        help="对比规划次数，例如 0 10；每组使用相同 seeds 和动作预算")
    result.add_argument("--output", type=Path, help="新建运行目录，必须为空，避免覆盖已有记录")
    result.add_argument("--model", type=Path, help="play 模式的 q_table.json 或 model.zip")
    result.add_argument("--resume", type=Path, help="从已有 q_table.json 续训；写入新的输出目录")
    result.add_argument("--headless", action="store_true", help="训练时不开窗口、不限速，结束后退出")
    result.add_argument("--test-episodes", type=int, default=0,
                        help="play 测试轮数；默认 0=持续循环，正整数=测试指定轮数")
    return result


def main(argv=None):
    arg_parser = parser()
    args = arg_parser.parse_args(argv)
    if args.timesteps <= 0 or args.max_actions <= 0 or not 1 <= args.speed <= 240:
        arg_parser.error("timesteps/max-actions 必须大于 0，speed 必须在 1～240 之间")
    if args.planning_steps < 0 or any(n < 0 for n in (args.compare_planning or [])):
        arg_parser.error("规划次数不能为负数")
    if args.test_episodes < 0:
        arg_parser.error("--test-episodes 必须大于等于 0")
    if args.headless and args.mode != "train":
        arg_parser.error("--headless 仅用于训练模式")
    if args.resume and (args.mode != "train" or args.algorithm != "qlearning" or args.seeds or args.compare_planning):
        arg_parser.error("--resume 仅用于单次 qlearning 训练")
    if any(not 0 <= seed < 2**32 for seed in [args.seed] + (args.seeds or [])):
        arg_parser.error("随机种子必须在 0～2**32-1 之间")
    if args.seeds and len(args.seeds) != len(set(args.seeds)):
        arg_parser.error("--seeds 不应包含重复的种子")
    if args.compare_planning and len(args.compare_planning) != len(set(args.compare_planning)):
        arg_parser.error("--compare-planning 不应包含重复的规划次数")
    if args.seeds or args.compare_planning:
        if args.mode != "train" or args.algorithm != "qlearning":
            arg_parser.error("多种子/规划对比仅用于 qlearning 训练")
        from experiments import run_experiment
        return run_experiment(args)
    return run_single(args)


def validate_play_model(args, arg_parser):
    if args.model is None or not args.model.is_file():
        arg_parser.error("play 模式需要 --model 指定已保存的 q_table.json 或 model.zip")
    if args.model.name.lower() == "config.json":
        arg_parser.error("--model 指向了配置文件 config.json；请改为同目录的 q_table.json（Q-learning/Dyna-Q）或 model.zip（DQN）")
    config_path = args.model.parent / "config.json"
    if not config_path.is_file():
        arg_parser.error("模型同目录缺少 config.json，无法核对球位置")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not {"blue", "red"}.issubset(config):
            raise ValueError("config.json 缺少 blue/red 球坐标")
        algorithm = config.get("algorithm", "dqn")
        if algorithm not in ("qlearning", "dqn"):
            raise ValueError(f"config.json 中的算法不受支持：{algorithm}")
        if algorithm == "qlearning":
            if args.model.suffix.lower() != ".json":
                raise ValueError("该训练使用 Q-learning/Dyna-Q，--model 应指向 q_table.json")
            data = json.loads(args.model.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not {"gamma", "learning_rate", "table"}.issubset(data):
                raise ValueError("此文件不是有效的 Q 表模型，缺少 gamma、learning_rate 或 table；请使用 q_table.json")
        elif args.model.suffix.lower() != ".zip":
            raise ValueError("该训练使用 DQN，--model 应指向 model.zip")
        if config.get("action_names") != list(ACTION_KEYS):
            raise ValueError("当前仅支持前进、左转90°、右转90°；旧四动作模型需重新训练")
        if algorithm == "qlearning" and any(len(values) != len(ACTION_KEYS) for _, values in data["table"]):
            raise ValueError("Q 表需要三个动作值；旧四动作模型需重新训练")
    except (OSError, ValueError, TypeError) as exc:
        arg_parser.error(f"无法读取模型或配置：{exc}")
    if config["blue"] != list(args.blue) or config["red"] != list(args.red):
        arg_parser.error(f"模型球位为 blue={config['blue']}、red={config['red']}；请使用相同的 --blue/--red")
    return config


def load_resume_model(args, arg_parser):
    """Resume learned Q values, observed transitions and RNGs in a fresh episode."""
    from argparse import Namespace
    from q_agent import QAgent
    config = validate_play_model(Namespace(**{**vars(args), "model": args.resume}), arg_parser)
    if config.get("algorithm") != "qlearning":
        arg_parser.error("--resume 需要 Q-learning/Dyna-Q 的 q_table.json")
    if config.get("seed", args.seed) != args.seed:
        arg_parser.error(f"续训请使用原随机种子 --seed {config['seed']}")
    try:
        model = QAgent.load(args.resume)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        arg_parser.error(f"无法读取续训模型：{exc}")
    if type(model.real_updates) is not int or model.real_updates < 0:
        arg_parser.error("续训模型的 real_updates 无效")
    if model.planning_steps != args.planning_steps:
        arg_parser.error(f"续训请使用原规划次数 --planning-steps {model.planning_steps}")
    if model.gamma != 1.0:
        arg_parser.error("续训模型 gamma 必须与当前环境的 1.0 一致")
    if args.timesteps < model.real_updates:
        arg_parser.error(f"--timesteps 是累计预算，不能小于已完成的 {model.real_updates} 次动作")
    return model


def run_single(args, keep_replay=True):
    arg_parser = parser()
    play_config = None
    resumed_model = load_resume_model(args, arg_parser) if args.resume else None
    starting_actions = resumed_model.real_updates if resumed_model is not None else 0
    if args.mode == "play":
        # 在创建输出目录和窗口之前检查文件，错误输入不留下无效运行目录。
        play_config = validate_play_model(args, arg_parser)
        args.algorithm = play_config.get("algorithm", "dqn")
        args.planning_steps = play_config.get("planning_steps", 0)
    try:
        task = TransportTask(tuple(args.blue), tuple(args.red))
        optimal_actions, searched = task.solve()
    except ValueError as exc:
        arg_parser.error(str(exc))
    optimal = task.describe_path(optimal_actions, "BFS exact optimum")
    optimal["searched_states"] = searched
    print(f"Exact optimum: step={optimal['steps']}, moves={optimal['moves']}, "
          f"turns={optimal['turns']}, searched_states={searched}", flush=True)
    if args.mode == "train" and args.max_actions < len(optimal_actions):
        arg_parser.error(f"每回合至少需要 {len(optimal_actions)} 次动作；请增大 --max-actions")
    directory = args.output or ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if directory.exists() and any(directory.iterdir()):
        arg_parser.error(f"输出目录非空：{directory}；请使用新的 --output 目录")
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", dict(
        blue=task.balls[0], red=task.balls[1], mode=args.mode, seed=args.seed,
        algorithm=args.algorithm,
        planning_steps=args.planning_steps if args.algorithm == "qlearning" else 0,
        timesteps=args.timesteps, max_actions=args.max_actions,
        action_names=list(ACTION_KEYS),
        optimal_steps=len(optimal_actions), gamma=1.0, shaping=.5,
        stop_rule="action_budget", continue_after_optimal=True,
        resume_model=str(args.resume.resolve()) if args.resume else None,
        resumed_training_actions=starting_actions,
        test_episodes=args.test_episodes if args.mode == "play" else None))
    print(f"Output: {directory}", flush=True)
    viewer = None
    recorder = None
    model = None
    env = None
    best_replay = None
    metrics = None
    try:
        if not args.headless:
            from viewer import PathViewer
            viewer = PathViewer(task, len(optimal_actions), args.speed)
        if viewer and args.mode == "train":
            viewer.training_budget = args.timesteps
        if args.mode == "train" and not task.initial.complete:
            from robot_env import RobotEnv
            recorder = RunRecorder(directory, task, len(optimal_actions), viewer)
            env = RobotEnv(task, args.max_actions,
                           observer=viewer.show if viewer else None, recorder=recorder)
            env.training_steps = starting_actions
            if viewer:
                label = f"Dyna-Q({args.planning_steps})" if args.algorithm == "qlearning" and args.planning_steps else args.algorithm.upper()
                viewer.mode = f"{label} seed={args.seed}"
            started = perf_counter()
            if args.algorithm == "qlearning":
                from q_agent import QAgent
                model = resumed_model if resumed_model is not None else QAgent(seed=args.seed, planning_steps=args.planning_steps)
                if resumed_model is not None:
                    print(f"Resume: {starting_actions}/{args.timesteps} actions; 新回合继续更新原 Q 表", flush=True)
                try:
                    obs, _ = env.reset(seed=args.seed)
                    for step in range(starting_actions, args.timesteps):
                        # 最优成绩仅作记录；保留当前 Q 表，继续后续回合与规划更新。
                        env.epsilon = max(.05, 1 - step / (args.timesteps * .8))
                        action = model.select(obs, env.epsilon)
                        next_obs, reward, terminated, truncated, _ = env.step(action)
                        model.update(obs, action, reward, next_obs, terminated)
                        obs = next_obs
                        if (terminated or truncated) and step + 1 < args.timesteps:
                            obs, _ = env.reset()
                finally:
                    model.save(directory / "q_table.json")
            else:
                from stable_baselines3 import DQN
                from stable_baselines3.common.callbacks import BaseCallback
                import torch
                torch.set_num_threads(1)
                model = DQN("MlpPolicy", env, learning_rate=5e-4, buffer_size=50000,
                            learning_starts=500, batch_size=64, gamma=1.0,
                            train_freq=4, gradient_steps=1, target_update_interval=500,
                            exploration_fraction=.6, exploration_final_eps=.05,
                            policy_kwargs=dict(net_arch=[128, 128]),
                            seed=args.seed, device="cpu", verbose=0)

                class Progress(BaseCallback):
                    def _on_step(self):
                        env.epsilon = self.model.exploration_rate
                        # 达到最优也不提前停止 DQN，继续执行剩余动作预算。
                        return True

                try:
                    model.learn(total_timesteps=args.timesteps, callback=Progress())
                finally:
                    model.save(directory / "model.zip")
            training_seconds = perf_counter() - started
            result = evaluate(model, task, args.max_actions)
            result["optimal_steps"] = len(optimal_actions)
            result["gap"] = result["steps"] - len(optimal_actions) if result["success"] else None
            write_json(directory / "policy_path.json", result)
            metrics = dict(seed=args.seed, algorithm=args.algorithm,
                           planning_steps=args.planning_steps if args.algorithm == "qlearning" else 0,
                           training_actions=env.training_steps,
                           training_actions_this_run=env.training_steps-starting_actions,
                           resumed_training_actions=starting_actions,
                           real_updates=getattr(model, "real_updates", None),
                           planning_updates=getattr(model, "planning_updates", None),
                           training_seconds=training_seconds,
                           completed_episodes=recorder.episodes,
                           training_success_rate=recorder.successes / recorder.episodes if recorder.episodes else 0.0,
                           first_success_action=recorder.first_success_action,
                           first_optimal_exploration_action=recorder.first_optimal_action,
                           optimal_episodes=recorder.optimal_episodes,
                           training_actions_after_first_optimal=(
                               env.training_steps - recorder.first_optimal_action
                               if recorder.first_optimal_action is not None else 0),
                           best_exploration_steps=recorder.best["steps"] if recorder.best else None,
                           policy_success=result["success"],
                           policy_steps=result["steps"] if result["success"] else None,
                           policy_action_count=len(result["actions"]),
                           policy_gap=result["gap"], optimal_steps=len(optimal_actions),
                           output=str(directory.resolve()))
            write_json(directory / "metrics.json", metrics)
            print(f"RL policy: success={result['success']}, step={result['steps']}, "
                  f"gap={result['gap']}", flush=True)
            if recorder.best:
                best_replay = ("强化学习探索中的最佳成功路径", recorder.best["actions"])
            if viewer:
                viewer.best_steps = recorder.best["steps"] if recorder.best else None
        elif args.mode == "play":
            if args.algorithm == "qlearning":
                from q_agent import QAgent
                model = QAgent.load(args.model)
            else:
                from stable_baselines3 import DQN
                model = DQN.load(args.model, device="cpu")
            from evaluation import run_model_tests
            return run_model_tests(model, task, args.max_actions, viewer, directory,
                                   test_episodes=args.test_episodes)
        if viewer and keep_replay:
            viewer.replay(("BFS 精确最优（非学习路径）", optimal_actions), best_replay)
        return metrics
    except (KeyboardInterrupt, ViewerClosed):
        print(f"已退出，结果目录：{directory}" +
              ("；训练模型已保存。" if model is not None and args.mode == "train" else ""),
              flush=True)
        if model is not None and args.mode == "train":
            done = getattr(model, "real_updates", env.training_steps)
            print(f"训练进度：{done}/{args.timesteps}；中断保存的模型需要评估后才能用于 ROS。", flush=True)
    except ImportError as exc:
        raise SystemExit(
            f"缺少依赖：{exc}\n当前解释器：{sys.executable}\n"
            f'请使用此解释器安装："{sys.executable}" -m pip install -r "{ROOT / "requirements.txt"}"'
        ) from exc
    finally:
        if model is not None and args.mode == "train":
            done = getattr(model, "real_updates", env.training_steps)
            write_json(directory / "training_status.json", dict(
                status="completed" if metrics is not None else "interrupted",
                training_actions=done, requested_actions=args.timesteps,
                budget_complete=done >= args.timesteps,
                policy_success=metrics["policy_success"] if metrics else None,
                resume_model=str(args.resume.resolve()) if args.resume else None))
        if recorder:
            recorder.close()
        if viewer:
            viewer.close()


if __name__ == "__main__":
    main()
