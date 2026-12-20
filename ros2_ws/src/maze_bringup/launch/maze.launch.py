"""Gazebo maze with a trained Q-table policy and RViz laser point clouds."""

from pathlib import Path
import shutil
import tempfile

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit, OnProcessStart, OnShutdown
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml

from maze_bringup.gazebo_world import generate_gui, generate_world, initial_camera_pose
from maze_bringup.map_tools import export_map, load_maze
from maze_bringup.model_policy import select_model


def launch_nodes(context):
    directory = Path(tempfile.mkdtemp(prefix='maze_gazebo-'))
    source = directory / 'maze_grid.yaml'
    try:
        model = LaunchConfiguration('model').perform(context).strip()
        if not model:
            raise ValueError('No model selected. Run ./run_maze.sh to choose a model in the terminal, '
                             'or supply model:=/absolute/path/q_table.json')
        shutil.copyfile(LaunchConfiguration('maze').perform(context), source)
        policy = select_model(LaunchConfiguration('runs_dir').perform(context), load_maze(source),
                              model)
        policy_dir = directory / 'policy'
        policy_dir.mkdir()
        model_file = policy_dir / 'q_table.json'
        model_file.write_bytes(policy.model_bytes)
        (policy_dir / 'config.json').write_bytes(policy.config_bytes)
        world = generate_world(source, directory, wall_height=float(LaunchConfiguration('wall_height').perform(context)),
                               balls=policy.balls, real_time_factor=float(LaunchConfiguration('simulation_speed').perform(context)))
        map_yaml = export_map(source, directory)
        gui_config = generate_gui(directory, load_maze(source))
        bridges = []
        for ros_topic, gz_topic, ros_type, gz_type, direction in [
            ('/clock', '/clock', 'rosgraph_msgs/msg/Clock', 'Clock', 'GZ_TO_ROS'),
            ('/cmd_vel', '/model/turtlebot3_burger/cmd_vel', 'geometry_msgs/msg/Twist', 'Twist', 'ROS_TO_GZ'),
            ('/odom', '/model/turtlebot3_burger/odometry', 'nav_msgs/msg/Odometry', 'Odometry', 'GZ_TO_ROS'),
            ('/ground_truth', '/world/maze/dynamic_pose/info', 'tf2_msgs/msg/TFMessage', 'Pose_V', 'GZ_TO_ROS'),
            ('/scan_raw', '/maze/lidar', 'sensor_msgs/msg/LaserScan', 'LaserScan', 'GZ_TO_ROS'),
            ('/joint_states', '/model/turtlebot3_burger/joint_state', 'sensor_msgs/msg/JointState', 'Model', 'GZ_TO_ROS'),
        ]:
            bridges.append(dict(ros_topic_name=ros_topic, gz_topic_name=gz_topic,
                                ros_type_name=ros_type, gz_type_name=f'ignition.msgs.{gz_type}',
                                direction=direction))
        bridge_file = directory / 'bridge.yaml'
        bridge_file.write_text(yaml.safe_dump(bridges))
    except Exception:
        shutil.rmtree(directory)
        raise

    def cleanup(_context, *args, **kwargs):
        shutil.rmtree(directory, ignore_errors=True)
        return []

    server = ExecuteProcess(cmd=['ign', 'gazebo', '-s', '-r', '-v', '2', str(world)], output='screen')
    gui = ExecuteProcess(cmd=['ign', 'gazebo', '-g', '--gui-config', str(gui_config)],
                         condition=IfCondition(LaunchConfiguration('gui')), output='screen')
    x, y, height, *_ = initial_camera_pose(load_maze(source))
    # Wait for the rendered camera: GUI startup can override the XML pose.
    camera_ready = ExecuteProcess(cmd=[
        'ign', 'topic', '-e', '-t', '/gui/camera/pose', '-n', '1'], output='log')
    camera_request = (f'pose: {{ position: {{ x: {x} y: {y} z: {height} }} '
                      'orientation: { x: -0.5 y: 0.5 z: 0.5 w: 0.5 } }')
    center_camera = ExecuteProcess(cmd=[
        'ign', 'service', '-s', '/gui/move_to/pose', '--reqtype', 'ignition.msgs.GUICamera',
        '--reptype', 'ignition.msgs.Boolean', '--timeout', '10000', '--req', camera_request], output='log')
    share = Path(get_package_share_directory('maze_bringup'))
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2',
                arguments=['-d', str(share / 'config/maze.rviz')],
                parameters=[{'use_sim_time': True}],
                condition=IfCondition(LaunchConfiguration('rviz')), output='screen')
    controller = Node(package='maze_bringup', executable='maze_policy_controller',
                      parameters=[{'maze_file': str(source), 'model_file': str(model_file),
                                   'theme_directory': str(directory / 'theme'),
                                   'model_source': str(policy.path), 'use_sim_time': True,
                                   'autostart': LaunchConfiguration('autostart').perform(context).lower() == 'true'}],
                      output='screen')
    shutdown_handlers = [RegisterEventHandler(OnProcessExit(target_action=process, on_exit=[
        EmitEvent(event=Shutdown(reason='Gazebo, RViz, or model controller closed'))])) for process in (server, gui, rviz, controller)]
    return [
        RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=cleanup)])),
        RegisterEventHandler(OnProcessStart(target_action=gui, on_start=[camera_ready])),
        RegisterEventHandler(OnProcessExit(target_action=camera_ready, on_exit=[center_camera])),
        *shutdown_handlers,
        server,
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='maze_gazebo_bridge',
             arguments=['/world/maze/set_pose@ros_gz_interfaces/srv/SetEntityPose'],
             parameters=[{'config_file': str(bridge_file)}], output='screen'),
        controller,
        Node(package='maze_bringup', executable='maze_lidar_points',
             parameters=[{'use_sim_time': True}], output='screen'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': (directory / 'turtlebot3_burger.urdf').read_text(),
                          'use_sim_time': True}], output='screen'),
        Node(package='tf2_ros', executable='static_transform_publisher', name='laser_frame',
             arguments=['--x', '0', '--y', '0', '--z', '0.038', '--yaw', '0', '--pitch', '0', '--roll', '0',
                        '--frame-id', 'base_scan', '--child-frame-id', 'laser_link']),
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             parameters=[{'yaml_filename': str(map_yaml), 'frame_id': 'map', 'use_sim_time': True}], output='screen'),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_map',
             parameters=[{'autostart': True, 'node_names': ['map_server'], 'use_sim_time': True}], output='screen'),
        gui, rviz,
    ]


def generate_launch_description():
    share = Path(get_package_share_directory('maze_bringup'))
    workspace = Path(get_package_prefix('maze_bringup')).parent.parent
    return LaunchDescription([
        DeclareLaunchArgument('maze', default_value=str(share / 'config/maze.yaml')),
        DeclareLaunchArgument('wall_height', default_value='0.25', description='Physical wall height in metres'),
        DeclareLaunchArgument('gui', default_value='true', description='Open the Gazebo 3D window'),
        DeclareLaunchArgument('rviz', default_value='true', description='Show the robot, map, and lidar point cloud'),
        DeclareLaunchArgument('model', default_value='', description='Required RobotWork Q-table JSON; run_maze.sh prompts when omitted'),
        DeclareLaunchArgument('runs_dir', default_value=str(workspace.parent / 'RobotWork/runs')),
        DeclareLaunchArgument('autostart', default_value='true', description='Run the loaded model automatically'),
        DeclareLaunchArgument('simulation_speed', default_value='1.0', description='Gazebo real-time factor'),
        DeclareLaunchArgument('partition', default_value='maze', description='Gazebo transport partition'),
        SetEnvironmentVariable('IGN_PARTITION', LaunchConfiguration('partition')),
        OpaqueFunction(function=launch_nodes),
    ])
