from dataclasses import replace
import json
import math
import os
from pathlib import Path
import struct
import time
from unittest.mock import Mock

import pytest
from sensor_msgs.msg import LaserScan

from maze_bringup.discrete_motion import DiscreteMotion, STEP_COSTS
from maze_bringup.lidar_points import scan_cloud
from maze_bringup.map_tools import load_maze
from maze_bringup.model_policy import COMMANDS, JsonPolicy, PolicyState, select_model
from maze_bringup.historical_theme import prepare_theme, scene_poses

SOURCE = Path(__file__).resolve().parents[2] / 'maze.yaml'
RUNS = Path(__file__).resolve().parents[4] / 'RobotWork/runs'


@pytest.fixture
def policy():
    return select_model(RUNS, load_maze(SOURCE))


def test_real_model_matches_saved_policy_and_finishes(policy):
    actions = policy.rollout()
    assert set(actions) <= {0, 1, 2}
    result_path = policy.path.parent / 'policy_path.json'
    if result_path.exists():
        expected = json.loads(result_path.read_text())
        assert expected['success']
        assert actions == expected['actions']
    state = policy.initial
    for action in actions:
        assert action == policy.predict(state)
        state = policy.transition(state, action)
    assert state.complete


def test_newest_valid_q_table_is_selected(policy, tmp_path):
    for index, name in enumerate(('older', 'newer')):
        directory = tmp_path / name
        directory.mkdir()
        (directory / 'q_table.json').write_bytes(policy.model_bytes)
        (directory / 'config.json').write_bytes(policy.config_bytes)
        os.utime(directory / 'q_table.json', (100 + index, 100 + index))
    # Other JSON output files are never treated as models.
    (tmp_path / 'metrics.json').write_text('{}')
    assert select_model(tmp_path, policy.maze).path.parent.name == 'newer'


def test_explicit_model_selection_is_respected(policy, tmp_path):
    assert select_model(tmp_path, policy.maze, str(policy.path)).path == policy.path


def test_legacy_four_action_models_require_retraining(policy, tmp_path):
    config = json.loads(policy.config_bytes)
    config['action_names'].append('turn_180')
    (tmp_path / 'config.json').write_text(json.dumps(config))
    path = tmp_path / 'q_table.json'
    path.write_bytes(policy.model_bytes)
    with pytest.raises(ValueError, match='旧四动作模型需重新训练'):
        JsonPolicy(path, policy.maze)
    (tmp_path / 'config.json').write_bytes(policy.config_bytes)
    data = json.loads(policy.model_bytes)
    for _, values in data['table']:
        values.append(0.)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='three finite numbers'):
        JsonPolicy(path, policy.maze)


def test_argmax_ties_match_robotwork_and_missing_states_fail(policy):
    policy.table[policy.initial.key] = (1., 1., 1.)
    assert policy.predict(policy.initial) == 0
    del policy.table[policy.initial.key]
    with pytest.raises(ValueError, match='no Q values'):
        policy.predict(policy.initial)


def test_pickup_capacity_delivery_and_overlapping_balls(policy):
    policy.balls = ((7, 7), (7, 7))
    state = policy.settle(PolicyState(7, 7))
    assert (state.blue, state.red) == (2, 1)
    assert policy.settle(replace(state, x=8, y=8)).complete
    policy.balls = ((5, 5), (5, 5))
    state = policy.settle(PolicyState(5, 5))
    assert (state.blue, state.red) == (1, 0)


def test_looping_model_is_rejected_without_a_planner_fallback(policy):
    first = policy.initial
    second = policy.transition(first, 1)
    policy.table[first.key] = (0., 1., 0.)
    policy.table[second.key] = (0., 0., 1.)
    with pytest.raises(ValueError, match='loops'):
        policy.rollout()


def test_incomplete_looping_checkpoint_reports_training_progress(policy):
    first = policy.initial
    second = policy.transition(first, 1)
    policy.table[first.key] = (0., 1., 0.)
    policy.table[second.key] = (0., 0., 1.)
    policy.training_actions = 29873
    policy.config['timesteps'] = 100000
    with pytest.raises(ValueError, match='29873/100000') as error:
        policy.rollout()
    assert '--resume' in str(error.value) and 'cycle length 2' in str(error.value)


def test_trajectory_json_is_not_a_q_model(policy, tmp_path):
    (tmp_path / 'config.json').write_bytes(policy.config_bytes)
    path = tmp_path / 'policy_path.json'
    path.write_text('{"actions": [0, 1]}')
    with pytest.raises(ValueError, match='q_table.json'):
        JsonPolicy(path, policy.maze)


def test_actual_pose_is_used_and_large_drift_is_rejected(policy):
    state = policy.observe((.253, .249, math.pi / 2 + .01), policy.initial)
    assert state == policy.initial
    with pytest.raises(ValueError, match='grid-centred'):
        policy.observe((.4, .25, math.pi / 2), policy.initial)


def test_absolute_cell_targets_prevent_accumulated_distance_error(policy):
    motion = DiscreteMotion(policy.maze)
    motion.accept('w', target=(.25, 1.25, math.pi / 2))
    motion.update((.25, .746, math.pi / 2), 0.)
    assert motion.active['requested'] == pytest.approx(.504)
    motion.update((.25, 1.25, math.pi / 2), 4.)
    assert motion.last_result == 'completed'


def test_turnaround_requires_two_separate_quarter_turn_actions(policy):
    motion = DiscreteMotion(policy.maze)
    assert not motion.accept('u')
    with pytest.raises(ValueError, match='Invalid policy action'):
        policy.transition(policy.initial, 3)
    motion.accept('a', target=(.25, .25, math.pi))
    for _ in range(100):
        assert motion.update((.25, .25, math.pi / 2), 0.)[1] != 0
        assert motion.step == motion.action_count == 1
    motion.update((.25, .25, math.pi), 2.)
    assert motion.last_result == 'completed'
    motion.accept('a', target=(.25, .25, -math.pi / 2))
    assert motion.update((.25, .25, math.pi), 3.)[1] != 0
    motion.update((.25, .25, -math.pi / 2), 5.)
    assert motion.step == motion.action_count == 2
    assert motion.last_result == 'completed'


def test_final_action_is_allowed_at_the_model_action_limit(policy):
    from maze_bringup.policy_controller import PolicyController

    actions = policy.rollout()
    policy.max_actions = len(actions)
    state = policy.initial
    for action in actions[:-1]:
        state = policy.transition(state, action)
    node = Mock()
    node.failed, node.started, node.pending = '', True, None
    node.policy, node.state = policy, state
    node.motion = DiscreteMotion(policy.maze)
    node.motion.action_count = len(actions) - 1
    node.motion.step = sum(STEP_COSTS[COMMANDS[action]] for action in actions[:-1])
    assert node.motion.step == policy.max_actions - 1
    node.pose = policy.target_pose(state)
    node.first_sim_time, node.last_feedback = 0., time.monotonic()
    node.get_clock.return_value.now.return_value.nanoseconds = 2_000_000_000
    PolicyController.tick(node)
    assert node.motion.action_count == len(actions)
    node.pose = policy.target_pose(policy.transition(state, actions[-1]))
    PolicyController.tick(node)
    assert node.state.complete
    assert node.motion.step == sum(STEP_COSTS[COMMANDS[action]] for action in actions)
    node.fail.assert_not_called()


def test_controller_hands_forward_actions_over_without_a_zero_velocity(policy):
    from maze_bringup.policy_controller import PolicyController

    node = Mock()
    node.failed, node.started, node.pending = '', True, None
    node.policy, node.state = policy, policy.initial
    node.motion = DiscreteMotion(policy.maze)
    node.pose = policy.target_pose(node.state)
    node.first_sim_time, node.last_feedback = 0., time.monotonic()
    node.get_clock.return_value.now.return_value.nanoseconds = 2_000_000_000
    node.path.poses = []
    PolicyController.tick(node)
    assert node.motion.step == 1
    assert node.motion.active['continuous']
    for y in (.65, .73, .749):
        node.pose = (.25, y, math.pi / 2)
        PolicyController.tick(node)
    assert node.state.key[:2] == (0, 1)
    assert node.motion.step == 2
    assert not node.motion.active['continuous']  # The next model action is a turn.
    assert all(call.args[0] == pytest.approx(1.08) for call in node.send_velocity.call_args_list)
    node.pose = (.25, 1.20, math.pi / 2)
    PolicyController.tick(node)
    assert 0 < node.send_velocity.call_args.args[0] < 1.08
    node.pose = (.25, 1.249, math.pi / 2)
    PolicyController.tick(node)
    assert node.motion.step == 3 and node.motion.active['command'] == 'd'
    assert node.send_velocity.call_args.args[0] == 0
    assert node.send_velocity.call_args.args[1] < 0
    node.fail.assert_not_called()


def test_live_path_follows_feedback_before_action_finishes_and_skips_stale_poses():
    from builtin_interfaces.msg import Time
    from nav_msgs.msg import Path as RosPath
    from maze_bringup.policy_controller import PolicyController

    node = Mock()
    node.path = RosPath()
    node.path.header.frame_id = 'map'
    node.pose = (.25, .25, math.pi / 2)
    node.pending = ('unfinished forward action', 0)
    node.last_feedback = time.monotonic()
    node.get_clock.return_value.now.return_value.to_msg.return_value = Time(sec=5)
    node.append_path = lambda: PolicyController.append_path(node)
    PolicyController.publish_path(node)
    node.pose = (.25, .30, math.pi / 2)
    PolicyController.publish_path(node)
    assert node.pending == ('unfinished forward action', 0)
    assert len(node.path.poses) == 2
    assert node.path.poses[-1].pose.position.y == pytest.approx(.30)
    assert node.paths.publish.call_count == 2
    PolicyController.publish_path(node)  # Stationary feedback adds no duplicate.
    node.pose = (.25, .35, math.pi / 2)
    node.last_feedback = time.monotonic() - 2.
    PolicyController.publish_path(node)
    assert len(node.path.poses) == 2
    assert node.paths.publish.call_count == 2


def test_portrait_markers_and_gazebo_positions_agree_during_carry_and_delivery(policy, tmp_path):
    from maze_bringup.policy_controller import PolicyController
    from visualization_msgs.msg import Marker

    node = Mock()
    node.theme_directory = prepare_theme(tmp_path)
    node.maze, node.policy = policy.maze, policy
    node.pose = (1.25, 2.25, 0.)
    node.motion.step, node.phase = 4, 'RUNNING'
    for status in (0, 1, 2):
        node.state = replace(policy.initial, blue=status, red=0)
        PolicyController.publish_markers(node)
        markers = node.markers.publish.call_args.args[0].markers
        portrait = next(m for m in markers if m.ns == 'task_people' and m.id == 0)
        assert portrait.type == Marker.MESH_RESOURCE and portrait.mesh_use_embedded_materials
        assert Path(portrait.mesh_resource.removeprefix('file://')).is_file()
        poses = scene_poses(node.maze, policy.balls, policy.targets, (status, 0), node.pose)
        position = poses['qu_yuan_delivered' if status == 2 else 'qu_yuan']
        assert (portrait.pose.position.x, portrait.pose.position.y, portrait.pose.position.z) == pytest.approx(position)
        goal = next(m for m in markers if m.ns == 'task_targets' and m.id == 0)
        assert goal.mesh_resource.endswith('/chu.dae')
        if status == 2:
            assert portrait.pose.position.x > goal.pose.position.x


def test_scene_updates_wait_for_inflight_requests_and_follow_latest_pose(policy):
    from maze_bringup.policy_controller import PolicyController

    node = Mock()
    node.maze, node.policy = policy.maze, policy
    node.state = replace(policy.initial, blue=1, red=0)
    node.pose = (1., 2., 0.)
    node.scene_futures, node.scene_positions = {}, {}
    future = Mock()
    future.done.return_value = False
    future.result.return_value.success = True
    node.scene_client.call_async.return_value = future
    PolicyController.publish_theme(node)
    assert node.scene_client.call_async.call_count == 4
    node.pose = (1.2, 2., 0.)
    PolicyController.publish_theme(node)
    assert node.scene_client.call_async.call_count == 4
    future.done.return_value = True
    PolicyController.publish_theme(node)
    assert node.scene_client.call_async.call_count == 5
    request = node.scene_client.call_async.call_args.args[0]
    assert request.entity.name == 'qu_yuan'
    assert request.pose.position.x == pytest.approx(1.2)
    node.state = replace(node.state, blue=2)
    PolicyController.publish_theme(node)
    assert node.scene_client.call_async.call_count == 7


def test_laser_points_have_correct_coordinates_and_skip_invalid_ranges():
    scan = LaserScan()
    scan.header.frame_id = 'laser_link'
    scan.header.stamp.sec = 123
    scan.angle_min, scan.angle_increment = 0., math.pi / 2
    scan.range_min, scan.range_max = .05, 2.
    scan.ranges = [1., 1., math.inf, math.nan, 0.]
    cloud = scan_cloud(scan)
    assert cloud.width == 2 and cloud.height == 1
    assert cloud.header.frame_id == 'laser_link' and cloud.header.stamp.sec == 123
    assert cloud.point_step == 12 and cloud.row_step == 24
    assert cloud.is_dense
    assert struct.unpack_from('<fff', cloud.data) == pytest.approx((1., 0., 0.))
    assert struct.unpack_from('<fff', cloud.data, 12) == pytest.approx((0., 1., 0.), abs=1e-6)


def test_shutdown_race_does_not_fail_final_stop(monkeypatch):
    from maze_bringup import policy_controller
    node = Mock()
    node.send_velocity.side_effect = RuntimeError('publisher context is invalid')
    replies = iter((True, False, False))
    monkeypatch.setattr(policy_controller, 'PolicyController', lambda: node)
    monkeypatch.setattr(policy_controller.rclpy, 'init', lambda: None)
    monkeypatch.setattr(policy_controller.rclpy, 'ok', lambda: next(replies))

    def interrupt(_node):
        raise KeyboardInterrupt

    monkeypatch.setattr(policy_controller.rclpy, 'spin', interrupt)
    policy_controller.main()
    node.destroy_node.assert_called_once()
