"""Extrude the maze and adapt ROBOTIS' installed Burger URDF for Gazebo Fortress."""

from collections import defaultdict
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import xacro

from .map_tools import load_maze


def element(parent, tag, text=None, **attributes):
    child = ET.SubElement(parent, tag, attributes)
    if text is not None:
        child.text = str(text)
    return child


def plugin(parent, filename, name, **parameters):
    result = element(parent, 'plugin', filename=filename, name=f'gz::sim::systems::{name}')
    for key, value in parameters.items():
        element(result, key, str(value).lower() if isinstance(value, bool) else value)
    return result


def merged_walls(maze):
    groups = defaultdict(list)
    for (x0, y0), (x1, y1) in maze.wall_segments():
        vertical = x0 == x1
        groups[vertical, x0 if vertical else y0].append((y0, y1) if vertical else (x0, x1))
    result = []
    for (vertical, fixed), intervals in sorted(groups.items()):
        low, high = sorted(intervals)[0]
        for start, end in sorted(intervals)[1:]:
            if math.isclose(start, high, abs_tol=1e-9):
                high = end
            else:
                result.append(((fixed, low), (fixed, high)) if vertical else ((low, fixed), (high, fixed)))
                low, high = start, end
        result.append(((fixed, low), (fixed, high)) if vertical else ((low, fixed), (high, fixed)))
    return result


def box(link, name, pose, size, color, collision=True):
    for kind in (('collision', 'visual') if collision else ('visual',)):
        item = element(link, kind, name=f'{name}_{kind}')
        element(item, 'pose', ' '.join(map(str, pose)))
        element(element(element(item, 'geometry'), 'box'), 'size', ' '.join(map(str, size)))
        if kind == 'visual':
            material = element(item, 'material')
            element(material, 'ambient', color)
            element(material, 'diffuse', color)


def burger_model(directory, maze):
    """Use the upstream model, meshes, masses, and joints, rather than a substitute shape."""
    description = Path(get_package_share_directory('turtlebot3_description'))
    urdf = xacro.process_file(str(description / 'urdf/turtlebot3_burger.urdf')).toxml()
    urdf = urdf.replace('package://turtlebot3_description/', description.as_uri() + '/')
    urdf_path = directory / 'turtlebot3_burger.urdf'
    urdf_path.write_text(urdf)
    converted = subprocess.run(['ign', 'sdf', '-p', str(urdf_path)],
                               capture_output=True, text=True, check=True)
    model = ET.fromstring(converted.stdout).find('model')
    if model is None:
        raise ValueError('Could not convert TurtleBot3 Burger to SDF')
    model.set('name', 'turtlebot3_burger')
    x, y = maze.cell_center(maze.start)
    element(model, 'pose', f'{x} {y} 0.015 0 0 {math.pi / 2}')
    # The upstream caster is a skid; low friction lets the differential drive turn.
    for link in model.findall('link'):
        for collision in link.findall('collision'):
            surface = element(collision, 'surface')
            ode = element(element(surface, 'friction'), 'ode')
            friction = .01 if 'caster' in collision.get('name', '') else 1.
            element(ode, 'mu', friction)
            element(ode, 'mu2', friction)
    plugin(model, 'ignition-gazebo-diff-drive-system', 'DiffDrive',
           left_joint='wheel_left_joint', right_joint='wheel_right_joint',
           wheel_separation=.160, wheel_radius=.033,
           topic='/model/turtlebot3_burger/cmd_vel', odom_topic='/model/turtlebot3_burger/odometry',
           tf_topic='/model/turtlebot3_burger/tf', frame_id='odom', child_frame_id='base_footprint',
           odom_publish_frequency=30,
           max_linear_velocity=1.20, min_linear_velocity=-1.20,
           max_angular_velocity=6., min_angular_velocity=-6.)
    plugin(model, 'ignition-gazebo-joint-state-publisher-system', 'JointStatePublisher',
           topic='/model/turtlebot3_burger/joint_state')
    # Fixed joints are lumped by SDFormat; the real LDS sensor sits on the root link.
    sensor = element(model.find("link[@name='base_footprint']"), 'sensor', name='maze_lidar', type='gpu_lidar')
    element(sensor, 'pose', '-0.032 0 0.22 0 0 0')
    element(sensor, 'topic', '/maze/lidar')
    element(sensor, 'always_on', 'true')
    element(sensor, 'update_rate', 5)
    element(sensor, 'visualize', 'false')
    lidar = element(sensor, 'lidar')
    horizontal = element(element(lidar, 'scan'), 'horizontal')
    for tag, value in [('samples', 360), ('resolution', 1), ('min_angle', -math.pi), ('max_angle', math.pi)]:
        element(horizontal, tag, value)
    ranges = element(lidar, 'range')
    for tag, value in [('min', .05), ('max', 8.), ('resolution', .01)]:
        element(ranges, tag, value)
    return model


def generate_world(source, directory, wall_height=.5, wall_thickness=.05, balls=(), real_time_factor=1.):
    if not math.isfinite(wall_height) or wall_height <= 0:
        raise ValueError('wall_height must be positive')
    maze = load_maze(source)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sdf = ET.Element('sdf', version='1.8')
    world = element(sdf, 'world', name='maze')
    element(world, 'gravity', '0 0 -9.81')
    physics = element(world, 'physics', name='physics', type='ignored')
    element(physics, 'max_step_size', .002)
    element(physics, 'real_time_factor', real_time_factor)
    plugin(world, 'ignition-gazebo-physics-system', 'Physics')
    plugin(world, 'ignition-gazebo-user-commands-system', 'UserCommands')
    plugin(world, 'ignition-gazebo-scene-broadcaster-system', 'SceneBroadcaster')
    plugin(world, 'ignition-gazebo-sensors-system', 'Sensors', render_engine='ogre2')
    light = element(world, 'light', name='sun', type='directional')
    element(light, 'pose', '0 0 10 0 0 0')
    element(light, 'diffuse', '1 1 1 1')
    element(light, 'specular', '.2 .2 .2 1')
    element(light, 'direction', '-0.3 0.1 -1')
    element(light, 'cast_shadows', 'true')
    scene = element(world, 'scene')
    element(scene, 'ambient', '.6 .6 .6 1')
    element(scene, 'background', '.85 .9 .95 1')
    model = element(world, 'model', name='maze_walls')
    element(model, 'static', 'true')
    link = element(model, 'link', name='walls')
    extent = maze.grid * maze.cell_size
    ox, oy = maze.origin
    box(link, 'floor', (ox + extent / 2, oy + extent / 2, -.05, 0, 0, 0),
        (extent + 2, extent + 2, .1), '.88 .87 .80 1')
    for index, ((x0, y0), (x1, y1)) in enumerate(merged_walls(maze)):
        box(link, f'wall_{index}', ((x0 + x1) / 2, (y0 + y1) / 2, wall_height / 2, 0, 0, 0),
            (max(wall_thickness, x1 - x0 + wall_thickness),
             max(wall_thickness, y1 - y0 + wall_thickness), wall_height), '.32 .43 .52 1')
    locations = [(maze.start, '.2 .75 .35 1')]
    # RobotWork TARGETS: blue -> (7, 7), red -> (8, 8).
    target_colors = {(7, 7): '.1 .35 1 1', (8, 8): '1 .15 .1 1'}
    locations += [(cell, target_colors.get(cell, '.9 .4 .12 1')) for cell in maze.destinations.values()]
    for index, (cell, color) in enumerate(locations):
        x, y = maze.cell_center(cell)
        box(link, f'marker_{index}', (x, y, .003, 0, 0, 0), (.3, .3, .005), color, collision=False)
    for index, (cell, color) in enumerate(zip(balls, ('.1 .35 1 1', '1 .15 .1 1'))):
        x, y = maze.cell_center(cell)
        box(link, f'ball_start_{index}', (x, y, .005, 0, 0, 0), (.12, .12, .005), color, collision=False)
    world.append(burger_model(directory, maze))
    ET.indent(sdf)
    path = directory / 'maze.sdf'
    ET.ElementTree(sdf).write(path, encoding='utf-8', xml_declaration=True)
    return path


def generate_gui(directory):
    # Use Gazebo's installed GUI plugins, with a camera framing this 8 m maze.
    template = Path('/usr/share/ignition/ignition-gazebo6/gui/gui.config').read_text()
    template = template[template.index('?>') + 2:]
    root = ET.fromstring('<gui>' + template + '</gui>')
    root.find('dialog').set('show_again', 'false')
    root.find('window/width').text = '1100'
    root.find('window/height').text = '850'
    root.find('window/dialog_on_exit').text = 'false'
    root.find("plugin[@filename='MinimalScene']/camera_pose").text = '4 -5 9 0 0.785398 1.570796'
    path = Path(directory) / 'maze_gui.config'
    path.write_text(''.join(ET.tostring(child, encoding='unicode') for child in root))
    return path
