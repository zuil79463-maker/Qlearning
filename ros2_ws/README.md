# Gazebo 模型自动控制与 RViz 激光点云

使用 ROS 2 Humble、Gazebo Fortress 和 ROBOTIS 开源 TurtleBot3 Burger。
启动时在终端选择 `RobotWork/runs` 下训练出的 Q 表 JSON，机器人随后自动运行，不再使用键盘控制。
启动后同时打开 Gazebo 三维场景和 RViz，显示真实仿真雷达点云、机器人、搬运状态及实际轨迹。

## 启动

```bash
cd /home/l9zui/Qlearning/ros2_ws
./run_maze.sh
```

可直接在已激活 RobotWork `.venv` 的终端运行。脚本固定使用系统 `/usr/bin/python3`
构建和启动 ROS，并覆盖 CMake 中已缓存的虚拟环境解释器路径，无需退出训练虚拟环境。

脚本先列出相邻 `RobotWork/runs` 中的三动作模型，等待输入编号、运行目录名或 `q_table.json` 路径，
例如输入 `1`、`maze_model_01_three_actions` 或完整文件路径。不会自动选择模型；输入后才构建并启动。
所选模型必须格式正确且能在当前迷宫完成任务。
旧四动作模型保留为历史记录，启动菜单会跳过；需要使用当前 RobotWork 重新训练三动作模型。
同目录必须有训练时生成的 `config.json`。不会将 `policy_path.json`、`best_path.json`
或 `metrics.json` 当成模型，也不会修改原模型或重新训练。

也可直接在启动命令中指定模型，跳过交互提示：

```bash
./run_maze.sh model:=/home/l9zui/Qlearning/RobotWork/runs/maze_model_01_three_actions/q_table.json
```

指定其他训练输出根目录：

```bash
./run_maze.sh runs_dir:=/path/to/RobotWork/runs
```

启动日志和 `/maze/action_status` 会显示实际加载的文件路径。
如果提示策略循环并显示训练进度，先核对对应训练目录的 `training_status.json`、`metrics.json`。
中途保存的 Q 表可通过 RobotWork 的 `--resume` 和 `--headless` 继续训练；具体命令见
[RobotWork 说明](../RobotWork/README.md)。完成后选择新输出目录中的模型。
任务完成后机器人停止，Gazebo 与 RViz 保持显示。关闭任一窗口或在启动终端按 `Ctrl+C`
会结束整套仿真；重新启动会恢复起点并将 Step 清零。

## 模型如何控制机器人

- 从实际 Gazebo 位姿取得格子坐标和朝向，结合球的状态组成训练时的 Q 表索引。
- 每次在该状态的三个 Q 值中选择最大值，与 RobotWork 的确定性 `predict()` 一致。
- 动作 0：前进一格，即 0.5 m；动作 1/2：左/右转 90°。没有单次 180° 转身动作。
- 前进 0.5 m、左转 90°、右转 90° 各计 1 Step。掉头必须执行两次同方向 90° 转向，逐次完成和计步。
- 三动作模型的 Step 与动作次数一致；训练配置中的 `max_actions` 限制动作次数。
- 完成当前物理动作、核对实际状态后，再查询 Q 表决定下一步。
- 前进使用格子中心作为绝对目标，避免多次半米动作累计误差。
- 根据 Q 表预看下一个动作；连续直行时以 1.08 m/s 穿过中间格子，不在每格减速、停车再加速。
  到转弯或任务结束前的最后一格才减速。每过一格仍核对真实位姿、更新搬运状态并按一个动作计 Step。
- 转向最高角速度为 4.2 rad/s（约 241°/s）。直行、转向和末段减速均按上次 0.36 m/s、1.4 rad/s 配置的 3 倍执行。
- 同格自动拾取/投放、一次只能携带一个球、蓝球优先等规则与 RobotWork 一致。
- 蓝、红球初始位置读取模型的 `config.json`；目标分别是 `(7, 7)` 和 `(8, 8)`。

这是已有坐标状态 Q 表的推理：定位使用仿真实际位姿，激光点云用于 RViz 显示。
不会把点云直接作为该 Q 表的新输入。接送按训练中的格子规则模拟，人物贴图随接取和送达状态更新。
缺失 Q 状态、策略循环、地图不兼容或物理动作未到达预期状态时会报错或停止，不会改用 BFS 路线代替模型。

## RViz 显示

已预配置固定坐标系 `map`：

| 显示项 | 数据 |
| --- | --- |
| Maze | `/map` 占据栅格地图 |
| TurtleBot3 Burger | 原模型的 URDF、实际 TF 和轮关节状态 |
| Lidar point cloud | `/scan/points`，红色 PointCloud2 点云 |
| 屈原·王昭君·楚汉终点 | `/maze/markers`，人物贴图、楚汉字牌及 Step/完成状态 |
| Actual model trajectory | `/maze/actual_path`，实际执行轨迹 |

轨迹按仿真时间 20 Hz 采样实际位姿并发布，机器人在一格内移动时线尾也实时跟随，
不再等一个动作完成才更新；静止时不重复累积轨迹点。

Gazebo 与 RViz 复用 `RobotWork/assets/` 中的四张图片：原 `blue` 显示为屈原，
送达“楚” `(7, 7)`；原 `red` 显示为王昭君，送达“汉” `(8, 8)`。
人物初始位置由所选模型的 `config.json` 决定。接取后人物图标跟随机器人；送达后人物与字牌并排显示。
图标按 20 Hz 更新，Gazebo 通过 `/world/maze/set_pose` 同步实际场景实体位置。
贴图为无碰撞的显示网格，继续使用已有模型和接送规则，无需为主题外观重新训练。

雷达由 Gazebo GPU lidar 实际扫描墙体，每帧 360 个方位采样、5 Hz、最远 8 m。
它是 TurtleBot3 类型的二维环扫雷达，点云位于一个扫描平面；不是三维体积雷达。
有限距离转换为 XYZ 点，坐标系为 `laser_link`。

TF：`map → base_footprint → base_link → base_scan → laser_link`，
轮关节变换由 Gazebo `/joint_states` 和 Robot State Publisher 提供。
动态位姿、雷达和 RViz 均使用 Gazebo `/clock` 仿真时钟。

## 地图与模型来源

`src/maze.yaml` 为原始二维墙体数据，保持不变。启动时生成同一快照对应的三维碰撞墙与二维地图。
地图为 16×16 格，每格 0.5 m；默认墙高 0.25 m、墙厚 0.05 m。起点为格子 `[0, 0]`，朝北。
Gazebo 初始相机位于地图中心正上方，俯视地图；当前地图中心为世界坐标 `(4, 4)`。
Gazebo 绿色地面为起点；“楚”“汉”字牌分别为屈原和王昭君的目的地。
两个人物均使用带透明背景的 PNG 贴图，Gazebo 和 RViz 使用相同素材与位置规则。

```bash
./run_maze.sh wall_height:=0.8
```

机器人使用系统 `turtlebot3_description` 包的原始 URDF 和 STL，保留上游质量、惯量与轮关节，
接入 Gazebo 原生差速驱动、关节状态和传感器系统，无需在线下载 Fuel 模型。

- [ROBOTIS 模型源码](https://github.com/ROBOTIS-GIT/turtlebot3/tree/humble/turtlebot3_description)
- [上游 Apache-2.0 许可证](https://github.com/ROBOTIS-GIT/turtlebot3/blob/humble/LICENSE)

## 运行接口

| 接口 | 用途 |
| --- | --- |
| `/maze/action_status` | JSON 状态：模型路径、step、action_count、expected_steps、expected_actions、phase、state、success、error |
| `/step_count` | 三动作计数，每个动作加 1，`std_msgs/msg/Int32` |
| `/scan` | `sensor_msgs/msg/LaserScan` |
| `/scan/points` | `sensor_msgs/msg/PointCloud2` |
| `/ground_truth` | Gazebo 场景实际动态位姿 |
| `/world/maze/set_pose` | `ros_gz_interfaces/srv/SetEntityPose`，人物图标场景同步 |
| `/maze/start_model` | `std_srvs/srv/Trigger`，允许开始自动控制 |
| `/maze/stop_model` | `std_srvs/srv/Trigger`，终止本次任务 |

只查看场景和雷达、暂不自动移动：

```bash
./run_maze.sh autostart:=false
# 另开已加载工作空间的终端，开始执行：
ros2 service call /maze/start_model std_srvs/srv/Trigger '{}'
```

无可视窗口运行：

```bash
./run_maze.sh gui:=false rviz:=false
```

## 验证与依赖

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select maze_bringup --cmake-args -DPython3_EXECUTABLE:FILEPATH=/usr/bin/python3
source install/setup.bash
colcon test --packages-select maze_bringup --event-handlers console_direct+
colcon test-result --verbose
```

测试覆盖模型选择、Q 值推理、训练轨迹一致性、搬运状态、半米动作、拒绝单次 180° 转身、两次 90° 掉头、动作上限、
绝对格子目标和激光点云转换。依赖由 `src/maze_bringup/package.xml` 声明。
使用系统 Python，不需要 RobotWork 的训练虚拟环境、Gymnasium 或 PyTorch。

模型及配置以只读方式加载；真实雷达每帧 360 个扫描采样已转换为 PointCloud2，完整 TF 链和 RViz 显示已确认。
终端选模、蓝/红终点方块、连续直行及运动中实时更新的轨迹均有验证覆盖。
`maze_model_01_three_actions/q_table.json` 已用蓝球 `(13, 13)`、红球 `(10, 5)` 训练 100,000 次更新，
确定性策略以 72 个动作完成两球投放。45 项 ROS 单元测试和 29 项 RobotWork 测试通过。
Gazebo 实跑同样为 72 个动作、72 Step；核验了 20 次独立 90° 转向，无单次 180° 动作。

人物主题已用已有 `maze_3/q_table.json` 实跑验证：68 Step 完成接送，实时 Gazebo 位姿确认
屈原与王昭君分别送达楚、汉；RViz 的四个带贴图网格及 360 点激光数据均正常。
