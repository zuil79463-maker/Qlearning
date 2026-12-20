"""按相同动作预算独立运行多种子实验；聚合失败率和成功路径长度。"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev

from task import TransportTask


def aggregate_results(rows):
    groups = []
    for planning_steps in sorted({r["planning_steps"] for r in rows}):
        runs = [r for r in rows if r["planning_steps"] == planning_steps]
        successful = [r for r in runs if r["policy_success"]]
        steps = [r["policy_steps"] for r in successful]
        gaps = [r["policy_gap"] for r in successful]
        groups.append(dict(
            planning_steps=planning_steps, runs=len(runs),
            policy_success_rate=len(successful) / len(runs),
            policy_optimal_rate=sum(r["policy_success"] and r["policy_gap"] == 0
                                    for r in runs) / len(runs),
            successful_policy_steps_mean=mean(steps) if steps else None,
            successful_policy_steps_std=pstdev(steps) if steps else None,
            successful_policy_gap_mean=mean(gaps) if gaps else None,
            training_seconds_mean=mean(r["training_seconds"] for r in runs),
            training_seconds_std=pstdev(r["training_seconds"] for r in runs)))
    return groups


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(args):
    from train import ROOT, parser, run_single, write_json
    arg_parser = parser()
    # 先检查任务，避免参数错误时留下实验目录。
    try:
        task = TransportTask(tuple(args.blue), tuple(args.red))
        optimal, _ = task.solve()
    except ValueError as exc:
        arg_parser.error(str(exc))
    if args.max_actions < len(optimal):
        arg_parser.error(f"每回合至少需要 {len(optimal)} 次动作")
    seeds = args.seeds or [args.seed]
    planning_options = args.compare_planning or [args.planning_steps]
    directory = args.output or ROOT / "runs" / (
        "experiment_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if directory.exists() and any(directory.iterdir()):
        arg_parser.error(f"输出目录非空：{directory}")
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(blue=task.balls[0], red=task.balls[1], seeds=seeds,
                  planning_steps=planning_options, timesteps_per_run=args.timesteps,
                  max_actions=args.max_actions,
                  optimal_steps=len(optimal))
    write_json(directory / "experiment_config.json", config)
    rows = []
    expected = len(seeds) * len(planning_options)
    for planning_steps in planning_options:
        for seed in seeds:
            print(f"Experiment {len(rows) + 1}/{expected}: planning={planning_steps}, seed={seed}",
                  flush=True)
            run_args = argparse.Namespace(**vars(args))
            run_args.seed = seed
            run_args.planning_steps = planning_steps
            run_args.seeds = run_args.compare_planning = None
            run_args.output = directory / f"planning_{planning_steps}" / f"seed_{seed}"
            # 每个种子都新建智能体，不共享 Q 表或模型；窗口模式自动进入下一次训练。
            result = run_single(run_args, keep_replay=False)
            if result is None:
                print("Experiment interrupted; remaining runs were not started.", flush=True)
                return save_summary(directory, config, rows, expected)
            rows.append(result)
            save_summary(directory, config, rows, expected)
    summary = save_summary(directory, config, rows, expected)
    for group in summary["groups"]:
        print(f"planning={group['planning_steps']} runs={group['runs']} "
              f"success={group['policy_success_rate']:.1%} optimal={group['policy_optimal_rate']:.1%} "
              f"successful_steps_mean={group['successful_policy_steps_mean']} "
              f"seconds_mean={group['training_seconds_mean']:.3f}", flush=True)
    print(f"Comparison: {directory / 'comparison.json'}", flush=True)
    return summary


def save_summary(directory, config, rows, expected):
    from train import write_json
    groups = aggregate_results(rows)
    summary = dict(config=config, completed_runs=len(rows), expected_runs=expected,
                   complete=len(rows) == expected, groups=groups, runs=rows)
    write_json(directory / "comparison.json", summary)
    write_csv(directory / "seed_results.csv", rows)
    write_csv(directory / "group_results.csv", groups)
    return summary
