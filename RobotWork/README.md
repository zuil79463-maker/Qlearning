# RobotWork

16×16 地图中的搬运任务，支持 Dyna-Q / Q-learning、DQN、BFS 最优路径和模型测试。
这是独立的 Python/Pygame 工程，当前不依赖 ROS 2。
动作仅有前进、左转 90°、右转 90°。掉头需要连续执行两次同方向转向，共计 2 次动作、2 Step。
旧四动作 Q 表和 DQN 模型需重新训练；保留的旧文件不能直接加载或用于三动作续训。

地图使用人物主题：原蓝球显示为屈原，送达“楚”；原红球显示为王昭君，送达“汉”。
人物插画、终点字牌和生成提示词保存在 [assets/README.md](assets/README.md)。
训练参数及模型配置仍使用 `--blue` / `--red`、`blue` / `red`，现有三动作模型可直接显示新主题。

## Ubuntu 环境

本机使用 Ubuntu 22.04、Python 3.10，依赖安装在本目录的 `.venv/` 中。
Gymnasium 和 Stable-Baselines3 沿用原 Windows 环境的版本；DQN 按现有代码使用 CPU 版 PyTorch。

首次安装或重建环境：

```bash
sudo apt-get install python3-venv fonts-noto-cjk
./setup_env.sh
```

安装脚本默认使用清华 PyPI 镜像、PyTorch 官方 CPU 软件源。可通过 `PIP_INDEX_URL`
指定其他 PyPI 源，例如 `PIP_INDEX_URL=https://pypi.org/simple ./setup_env.sh`。
虚拟环境不能在 Windows 和 Linux 之间复制使用，应在目标系统重新创建。

## 运行

在本目录执行，无需手动激活环境：
默认训练预算为 50,000 次动作，达到预算后自动保存并进行确定性模型评估。
默认球位为蓝球 `(7, 11)`、红球 `(2, 9)`，可用 `--blue`、`--red` 覆盖。
直接运行 `draw_map.py` 时，坐标输入处按回车即可使用这些默认值。

```bash
# 默认球位，Dyna-Q 训练
./run.sh

# 指定球位训练
./run.sh --blue 13 4 --red 4 10

# 展示 BFS 最优路线
./run.sh --mode solve --blue 13 4 --red 4 10

# DQN 训练
./run.sh --algorithm dqn --timesteps 10000 --speed 240

# 加载保留的 Q 表，测试一轮
./run.sh --mode play --model runs/maze_model_01_three_actions/q_table.json \
  --blue 13 13 --red 10 5 --test-episodes 1 --speed 240
```

窗口中空格暂停，`N` 单步，`+`/`-` 调整速度，`O` 切换最优路径，`Esc` 退出。
训练结束后会继续显示路径回放，关闭窗口即可退出。结果写入新的 `runs/` 子目录。
运行图形窗口需要桌面会话；远程无桌面环境可使用下方的虚拟显示测试命令。

无窗口、不限速训练，训练结束后自动退出：

```bash
./run.sh --headless --algorithm qlearning --blue 13 13 --red 10 5 \
  --timesteps 50000 --planning-steps 10 --output runs/new_model
```

训练途中关窗或按 `Ctrl+C` 会保存可续训快照。继续已有 Q 表，在新目录保存结果：

```bash
./run.sh --headless --resume runs/new_model/q_table.json \
  --blue 13 13 --red 10 5 --timesteps 50000 --planning-steps 10 \
  --output runs/continued_model
```

`--timesteps` 是累计训练预算，例如已有 24,820 次更新时，上述续训再执行 25,180 次。
续训保留 Q 表、已观测转移和随机状态，从新回合开始；球坐标、随机种子和规划次数需与原训练一致。
输出目录必须是新的空目录，原模型保持不变。

`training_status.json` 记录已完成/请求动作数及 `completed`、`interrupted` 状态。
完成训练后查看 `metrics.json` 的 `policy_success: true`，确认确定性模型评估成功再用于 ROS。
训练和 ROS 均使用三动作规则，掉头需要两次 90° 转向，各计 1 Step。

也可以手动激活后使用 Python，或在 VS Code 中打开本目录，选择 `.venv/bin/python`：

```bash
source .venv/bin/activate
python train.py --help
```

## 测试和文件清理

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s . -p test_robot.py -v
```

迁移时移除了旧 Windows `.venv` 和 Python 字节码缓存，并重新创建 Linux 环境。
`runs/` 中的训练模型、配置和历史结果保留；`test_robot.py` 是回归测试，也应保留。
源码、测试和依赖清单应纳入版本管理，`.venv/`、缓存、`runs/` 已列入 `.gitignore`。
