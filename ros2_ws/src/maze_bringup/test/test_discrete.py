import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from maze_bringup.discrete_motion import DiscreteMotion
from maze_bringup.gazebo_world import generate_world, merged_walls
from maze_bringup.map_tools import load_maze

SOURCE = Path(__file__).resolve().parents[2] / 'maze.yaml'


def test_each_command_adds_its_step_cost_once_and_is_queued():
    motion = DiscreteMotion(load_maze(SOURCE))
    assert not motion.accept('bad')
    assert not motion.accept('u')
    for key in 'wad':
        assert motion.accept(key)
    assert motion.step == 3 and motion.action_count == 3
    for _ in range(100):
        motion.update((.25, .25, math.pi / 2), 0.)
    assert motion.step == 3 and motion.action_count == 3
    assert len(motion.queue) == 2


def test_forward_target_is_half_metre_and_done_uses_feedback():
    motion = DiscreteMotion(load_maze(SOURCE))
    motion.accept('w')
    assert motion.update((.25, .25, math.pi / 2), 0.)[0] > 0
    assert motion.active['distance'] == .5
    motion.update((.25, .50, math.pi / 2), 5.)
    assert motion.active is not None
    motion.update((.25, .75, math.pi / 2), 10.)
    assert motion.active is None
    assert motion.last_result == 'completed'
    assert motion.step == 1


def test_continuous_forward_does_not_brake_at_intermediate_cell():
    motion = DiscreteMotion(load_maze(SOURCE))
    motion.accept('w', target=(.25, .75, math.pi / 2), continuous=True)
    for index, y in enumerate((.25, .5, .65, .72, .749)):
        assert motion.update((.25, y, math.pi / 2), index)[0] == pytest.approx(1.08)
    assert motion.active is None and motion.last_result == 'completed'
    motion.accept('w', target=(.25, 1.25, math.pi / 2))
    assert motion.update((.25, .749, math.pi / 2), 5)[0] == pytest.approx(1.08)
    assert motion.update((.25, 1.20, math.pi / 2), 8)[0] == pytest.approx(.45)
    assert motion.update((.25, 1.25, math.pi / 2), 10) == (0., 0.)
    assert motion.step == 2


def test_blocked_forward_cannot_cruise_through_wall():
    motion = DiscreteMotion(load_maze(SOURCE))
    motion.accept('w', continuous=True)
    motion.update((.25, .25, 0.), 0.)
    assert not motion.active['continuous']
    x = .25 + motion.active['distance']
    assert motion.update((x, .25, 0.), 2.) == (0., 0.)
    assert motion.last_result == 'blocked'


@pytest.mark.parametrize('key,sign', [('a', 1), ('d', -1)])
def test_quarter_turn_in_either_direction(key, sign):
    motion = DiscreteMotion(load_maze(SOURCE))
    motion.accept(key)
    velocity = motion.update((.25, .25, math.pi / 2), 0.)
    assert velocity[0] == 0
    assert math.copysign(1, velocity[1]) == sign
    assert abs(velocity[1]) == pytest.approx(4.2)
    remaining = motion.update((.25, .25, math.pi / 2 + sign * (math.pi / 2 - .1)), 3.)
    assert remaining[1] == pytest.approx(sign * 1.2)
    motion.update((.25, .25, math.pi / 2 + sign * math.pi / 2), 4.)
    assert motion.last_result == 'completed'
    assert motion.step == 1


def test_blocked_action_still_counts_and_cannot_cross_a_wall():
    motion = DiscreteMotion(load_maze(SOURCE))
    motion.accept('w')
    motion.update((.25, .25, 0.), 0.)
    assert motion.active['distance'] < .12
    motion.update((.25 + motion.active['distance'], .25, 0.), 2.)
    assert motion.last_result == 'blocked'
    assert motion.step == 1


def test_emergency_stop_does_not_add_steps():
    motion = DiscreteMotion(load_maze(SOURCE))
    motion.accept('w')
    motion.accept('a')
    motion.update((.25, .25, math.pi / 2), 0.)
    motion.stop()
    assert motion.step == 2 and motion.action_count == 2
    assert motion.active is None and not motion.queue
    assert motion.update((.25, .25, math.pi / 2), 1.) == (0., 0.)


def test_quarter_turn_cannot_take_a_half_turn_absolute_target():
    motion = DiscreteMotion(load_maze(SOURCE))
    motion.accept('a', target=(.25, .25, -math.pi / 2))
    assert motion.update((.25, .25, math.pi / 2), 0.) == (0., 0.)
    assert motion.last_result == 'invalid_turn_target'


def test_merged_walls_preserve_total_wall_length():
    maze = load_maze(SOURCE)
    def length(walls):
        return sum(math.dist(a, b) for a, b in walls)
    assert length(merged_walls(maze)) == pytest.approx(length(maze.wall_segments()))
    assert len(merged_walls(maze)) < len(maze.wall_segments())


def test_world_has_real_collisions_and_upstream_robot_meshes(tmp_path):
    world = ET.parse(generate_world(SOURCE, tmp_path)).getroot().find('world')
    robot = world.find("model[@name='turtlebot3_burger']")
    assert robot is not None
    assert robot.find("joint[@name='wheel_left_joint']") is not None
    assert robot.find("joint[@name='wheel_right_joint']") is not None
    drive = robot.find("plugin[@name='gz::sim::systems::DiffDrive']")
    assert drive is not None
    assert float(drive.findtext('max_linear_velocity')) == pytest.approx(1.2)
    assert float(drive.findtext('max_angular_velocity')) == pytest.approx(6.)
    for mesh in robot.findall('.//mesh/uri'):
        assert mesh.text.startswith('file://')
        assert Path(mesh.text.removeprefix('file://')).is_file()
    walls = world.find("model[@name='maze_walls']/link")
    assert len(walls.findall('collision')) == len(merged_walls(load_maze(SOURCE))) + 1
    targets = {}
    for visual in walls.findall('visual'):
        if visual.get('name', '').startswith('marker_'):
            position = tuple(map(float, visual.findtext('pose').split()[:2]))
            targets[position] = tuple(map(float, visual.findtext('material/diffuse').split()))
    assert targets[(3.75, 3.75)] == pytest.approx((.1, .35, 1., 1.))
    assert targets[(4.25, 4.25)] == pytest.approx((1., .15, .1, 1.))
