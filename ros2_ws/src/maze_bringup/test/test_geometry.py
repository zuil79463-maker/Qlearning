import math
from pathlib import Path

import pytest
import yaml

from maze_bringup.map_tools import export_map, load_maze, rasterize
from maze_bringup.simulation import RobotSimulation


SOURCE = Path(__file__).resolve().parents[2] / 'maze.yaml'


@pytest.fixture
def maze():
    return load_maze(SOURCE)


def test_real_map_scale_origin_and_start(maze):
    assert maze.grid == 16
    assert maze.cell_size == .5
    assert maze.cell_center(maze.start) == (.25, .25)
    assert maze.cell_center(maze.destinations['楚国']) == (4.25, 4.25)
    assert maze.cell_center(maze.destinations['西汉']) == (3.75, 3.75)


def test_wall_segments_are_unique(maze):
    segments = maze.wall_segments()
    assert len(set(segments)) == len(segments)
    assert ((0., 0.), (0., .5)) in segments
    assert ((0., .5), (.5, .5)) not in segments  # First cell is open to the north.


def test_raster_has_correct_scale_and_passages(maze):
    width, pixels = rasterize(maze)
    assert width == 320
    assert len(pixels) == width * width
    assert pixels[10 * width + 10] == 255  # Start cell centre.
    assert pixels[20 * width + 10] == 255  # North opening.
    assert pixels[10 * width + 20] == 0    # East wall.
    assert all(pixels[x] == 0 for x in range(width))
    assert all(pixels[y * width] == 0 for y in range(width))


def test_pgm_is_flipped_only_for_image_storage(maze, tmp_path):
    output = export_map(SOURCE, tmp_path)
    metadata = yaml.safe_load(output.read_text())
    assert metadata['resolution'] == .025
    assert metadata['origin'] == [0., 0., 0.]
    image = tmp_path / metadata['image']
    header = b'P5\n320 320\n255\n'
    content = image.read_bytes()
    assert content.startswith(header)
    width, pixels = rasterize(maze)
    assert content[len(header):len(header) + width] == pixels[-width:]
    assert content[-width:] == pixels[:width]


def test_origin_is_applied_to_map_and_robot(tmp_path):
    data = yaml.safe_load(SOURCE.read_text())
    data['origin'] = [-2., 3.]
    source = tmp_path / 'shifted.yaml'
    source.write_text(yaml.safe_dump(data))
    maze = load_maze(source)
    assert maze.cell_center(maze.start) == (-1.75, 3.25)
    assert ((-2., 3.), (-2., 3.5)) in maze.wall_segments()
    robot = RobotSimulation(maze)
    assert (robot.x, robot.y) == (-1.75, 3.25)
    assert yaml.safe_load(export_map(source, tmp_path / 'out').read_text())['origin'] == [-2., 3., 0.]


@pytest.mark.parametrize('mutation', ['shared_wall', 'outside_boundary', 'invalid_start', 'bad_rows'])
def test_invalid_maze_is_rejected(tmp_path, mutation):
    data = yaml.safe_load(SOURCE.read_text())
    if mutation == 'shared_wall':
        data['cells'][0][0] ^= 2
    elif mutation == 'outside_boundary':
        data['cells'][0][0] ^= 4
    elif mutation == 'invalid_start':
        data['start'] = [16, 0]
    else:
        data['cells'].pop()
    source = tmp_path / 'bad.yaml'
    source.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_maze(source)


def test_raster_rejects_incompatible_resolution(maze):
    with pytest.raises(ValueError):
        rasterize(maze, resolution=.03)


def test_robot_starts_north_and_can_cross_an_opening(maze):
    robot = RobotSimulation(maze)
    assert robot.yaw == pytest.approx(math.pi / 2)
    robot.advance(.25, 0., 2.)
    assert robot.x == pytest.approx(.25)
    assert robot.y == pytest.approx(.75)


def test_swept_motion_stops_before_a_wall(maze):
    robot = RobotSimulation(maze)
    robot.reset(.25, .25, yaw=0.)
    robot.advance(.25, 0., 20.)
    assert .36 <= robot.x <= .375 + 1e-9
    assert robot.y == pytest.approx(.25)
    assert robot.is_free(robot.x, robot.y)


def test_rotation_is_allowed_when_translation_is_blocked(maze):
    robot = RobotSimulation(maze)
    robot.reset(.375, .25, yaw=0.)
    robot.advance(0., 1., .5)
    assert robot.x == pytest.approx(.375)
    assert robot.yaw == pytest.approx(.5)


def test_initial_pose_rejects_walls_and_outside(maze):
    robot = RobotSimulation(maze)
    for x, y in ((.5, .25), (-1., .25), (.01, .25)):
        with pytest.raises(ValueError):
            robot.reset(x, y)


def test_laser_casting_uses_the_same_world_coordinates(maze):
    robot = RobotSimulation(maze)
    assert robot.raycast(0.) == pytest.approx(.25)
    assert robot.raycast(math.pi) == pytest.approx(.25)
    assert robot.raycast(math.pi / 2) == pytest.approx(2.25)
    assert math.isinf(robot.raycast(math.pi / 2, max_range=1.))
