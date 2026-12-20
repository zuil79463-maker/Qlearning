# Qlearning

16×16 迷宫中的人物接送任务，包含 Dyna-Q / Q-learning、DQN 训练与测试，以及 ROS 2 + Gazebo + RViz 仿真。

地图中屈原对应模型的 `blue`，默认起点 `(7, 11)`，目的地为“楚” `(7, 7)`；
王昭君对应 `red`，默认起点 `(2, 9)`，目的地为“汉” `(8, 8)`。
机器人从 `(0, 0)` 朝上出发，每次只能携带一人，到达同格时自动接取或送达。

## 工程目录

- [`RobotWork/`](RobotWork/README.md)：独立 Python 训练、模型评估和 Pygame 界面。
- [`RobotWork/assets/`](RobotWork/assets/README.md)：人物图标、生成的“楚”“汉”字牌及素材提示词。
- [`ros2_ws/`](ros2_ws/README.md)：TurtleBot3 Burger 迷宫仿真、JSON 模型控制及激光点云显示。
- [`scripts/`](scripts/)：Ubuntu 22.04 的 ROS 2 Humble 安装辅助脚本。

## 训练与测试

训练环境使用 Python 3.10，首次使用先创建虚拟环境：

```bash
git clone https://github.com/zuil79463-maker/Qlearning.git
cd Qlearning/RobotWork
sudo apt-get install python3-venv fonts-noto-cjk
./setup_env.sh
```

有 UI 的 Dyna-Q 训练，默认球位、50,000 次动作：

```bash
./run.sh --mode train --timesteps 50000 --speed 240 --output runs/my_model
```

加上 `--headless` 可无窗口不限速训练；默认每次交互执行 10 次 Dyna-Q 规划更新。
训练结束会保存 Q 表并评估确定性策略。有 UI 时随后进入路径回放；提前关窗会保存中断快照。
输出目录必须是新的空目录。

测试自己训练的模型一轮：

```bash
./run.sh --mode play --model runs/my_model/q_table.json --test-episodes 1 --speed 60
```

可用 `--blue X Y --red X Y` 指定起点，测试时需与模型同目录 `config.json` 一致。
当前动作仅有前进、左转 90°、右转 90°，掉头需要两次转向。
模型能否完成任务以实际策略评估为准，训练预算不是测试通过的门槛。

## Gazebo + RViz

已验证环境为 Ubuntu 22.04、ROS 2 Humble、Gazebo Fortress。安装 ROS 2 并初始化 rosdep 后：

```bash
cd ../ros2_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src --rosdistro humble -r -y
./run_maze.sh
```

启动后在终端选择自己的 `q_table.json`，也可以显式指定：

```bash
./run_maze.sh model:=../RobotWork/runs/my_model/q_table.json
```

仿真使用开源 TurtleBot3 Burger。前进一格为 0.5 m，左右转 90°，每个动作 Step +1。
Gazebo 和 RViz 均复用人物图片与“楚”“汉”字牌，接取后人物图标跟随机器人，送达后显示在对应终点旁。
连续直行保持速度，RViz 显示真实仿真雷达的 `/scan/points` 点云和实时实际轨迹。
模型定位使用 Gazebo 实际位姿，点云用于显示。地图源文件为 [`ros2_ws/src/maze.yaml`](ros2_ws/src/maze.yaml)。

源码、测试和图片素材纳入版本管理；虚拟环境、训练输出、构建文件和日志按 `.gitignore` 排除。
克隆后先自行训练模型，再在 Gazebo 中选择它。更多参数、续训及测试说明见各子目录 README。
