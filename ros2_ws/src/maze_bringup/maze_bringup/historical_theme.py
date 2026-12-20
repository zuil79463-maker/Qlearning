"""Shared textured portraits and destination plaques for Gazebo and RViz."""

from pathlib import Path
import shutil

from ament_index_python.packages import get_package_share_directory


PEOPLE = ('qu_yuan', 'wang_zhaojun')
GOALS = ('chu', 'han')
PORTRAIT_SIZE = .32
DELIVERED_SIZE = .20
GOAL_SIZE = .24
GOAL_OFFSET = -.11
DELIVERED_OFFSET = .125


def prepare_theme(directory):
    directory = Path(directory) / 'theme'
    directory.mkdir(parents=True, exist_ok=True)
    assets = Path(__file__).resolve().parents[4] / 'RobotWork/assets'
    if not (assets / 'qu_yuan.png').is_file():
        assets = Path(get_package_share_directory('maze_bringup')) / 'assets'
    for name in PEOPLE + GOALS:
        shutil.copyfile(assets / f'{name}.png', directory / f'{name}.png')
        (directory / f'{name}.dae').write_text(_textured_plane(f'{name}.png'))
    return directory


def _textured_plane(texture):
    # Unit XY plane; a shared material embeds the PNG and its alpha channel.
    return f'''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_images><image id="portrait"><init_from>{texture}</init_from></image></library_images>
  <library_effects><effect id="ink"><profile_COMMON>
    <newparam sid="paper"><surface type="2D"><init_from>portrait</init_from></surface></newparam>
    <newparam sid="paint"><sampler2D><source>paper</source><wrap_s>CLAMP</wrap_s><wrap_t>CLAMP</wrap_t></sampler2D></newparam>
    <technique sid="common"><phong>
      <ambient><color>1 1 1 1</color></ambient>
      <diffuse><texture texture="paint" texcoord="UVMap"/></diffuse>
      <specular><color>0 0 0 1</color></specular>
      <transparent opaque="A_ONE"><texture texture="paint" texcoord="UVMap"/></transparent>
      <transparency><float>1</float></transparency>
    </phong></technique>
  </profile_COMMON></effect></library_effects>
  <library_materials><material id="paper-material"><instance_effect url="#ink"/></material></library_materials>
  <library_geometries><geometry id="card"><mesh>
    <source id="positions"><float_array id="positions-array" count="12">-.5 -.5 0 .5 -.5 0 .5 .5 0 -.5 .5 0</float_array>
      <technique_common><accessor source="#positions-array" count="4" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
    <source id="uv"><float_array id="uv-array" count="8">0 0 1 0 1 1 0 1</float_array>
      <technique_common><accessor source="#uv-array" count="4" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
    <source id="normals"><float_array id="normals-array" count="6">0 0 1 0 0 -1</float_array>
      <technique_common><accessor source="#normals-array" count="2" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
    <vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
    <triangles material="paper" count="4"><input semantic="VERTEX" source="#vertices" offset="0"/>
      <input semantic="TEXCOORD" source="#uv" offset="1" set="0"/>
      <input semantic="NORMAL" source="#normals" offset="2"/>
      <p>0 0 0 1 1 0 2 2 0 0 0 0 2 2 0 3 3 0 2 2 1 1 1 1 0 0 1 3 3 1 2 2 1 0 0 1</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="scene"><node id="icon"><instance_geometry url="#card">
    <bind_material><technique_common><instance_material symbol="paper" target="#paper-material">
      <bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/>
    </instance_material></technique_common></bind_material>
  </instance_geometry></node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>'''


def character_pose(maze, start, target, status, robot_pose=None):
    if status == 1 and robot_pose is not None:
        return (*robot_pose[:2], .32)
    x, y = maze.cell_center(target if status == 2 else start)
    return x + (DELIVERED_OFFSET if status == 2 else 0.), y, .028


def scene_poses(maze, balls, targets, statuses, robot_pose=None):
    result = {}
    for name, start, target, status in zip(PEOPLE, balls, targets, statuses):
        visible = character_pose(maze, start, target, status, robot_pose)
        result[name] = visible if status != 2 else (0., 0., -2.)
        result[name + '_delivered'] = visible if status == 2 else (0., 0., -2.)
    return result
