"""Run a RobotWork Q-table policy against actual Gazebo motion feedback."""

import json
import math
from pathlib import Path as FilePath
import time

from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav_msgs.msg import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from std_msgs.msg import Int32, String
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .discrete_motion import DiscreteMotion, STEP_COSTS
from .map_tools import load_maze
from .model_policy import COMMANDS, DELIVERED, JsonPolicy
from .historical_theme import (DELIVERED_SIZE, GOALS, GOAL_OFFSET, GOAL_SIZE,
                               PEOPLE, PORTRAIT_SIZE, character_pose, scene_poses)


class PolicyController(Node):
    def __init__(self):
        super().__init__('maze_policy_controller')
        self.declare_parameter('maze_file', '')
        self.declare_parameter('model_file', '')
        self.declare_parameter('model_source', '')
        self.declare_parameter('autostart', True)
        self.declare_parameter('theme_directory', '')
        self.theme_directory = FilePath(self.get_parameter('theme_directory').value)
        if not (self.theme_directory / 'qu_yuan.dae').is_file():
            raise ValueError('Use maze.launch.py to prepare the portrait meshes and textures')
        self.maze = load_maze(self.get_parameter('maze_file').value)
        self.policy = JsonPolicy(self.get_parameter('model_file').value, self.maze)
        self.model_source = self.get_parameter('model_source').value or str(self.policy.path)
        rollout = self.policy.rollout()
        self.expected_actions = len(rollout)
        self.expected_steps = sum(STEP_COSTS[COMMANDS[action]] for action in rollout)
        self.state = self.policy.initial
        self.motion = DiscreteMotion(self.maze)
        self.pose = None
        self.last_feedback = 0.
        self.first_sim_time = None
        self.started = self.get_parameter('autostart').value
        self.pending = None
        self.failed = ''
        self.phase = 'WAITING'
        self.velocity = self.create_publisher(Twist, '/cmd_vel', 10)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.steps = self.create_publisher(Int32, '/step_count', qos)
        self.status = self.create_publisher(String, '/maze/action_status', qos)
        self.markers = self.create_publisher(MarkerArray, '/maze/markers', qos)
        self.paths = self.create_publisher(Path, '/maze/actual_path', qos)
        self.tf = TransformBroadcaster(self)
        self.scene_client = self.create_client(SetEntityPose, '/world/maze/set_pose')
        self.scene_futures = {}
        self.scene_positions = {}
        self.path = Path()
        self.path.header.frame_id = 'map'
        self.create_subscription(TFMessage, '/ground_truth', self.on_pose, 10)
        self.create_service(Trigger, '/maze/start_model', self.start_model)
        self.create_service(Trigger, '/maze/stop_model', self.stop_model)
        self.create_timer(.01, self.tick)
        self.create_timer(.2, self.publish_status)
        self.create_timer(.05, self.publish_path)
        self.create_timer(.05, self.publish_theme)
        self.get_logger().info(f'Loaded Q-table: {self.model_source}; expected {self.expected_actions} actions, '
                               f'{self.expected_steps} Steps; '
                               f'blue={self.policy.balls[0]}, red={self.policy.balls[1]}')
        self.publish_status()

    def on_pose(self, message):
        for transform in message.transforms:
            if transform.child_frame_id.replace('::', '/').split('/')[-1] != 'turtlebot3_burger':
                continue
            p, q = transform.transform.translation, transform.transform.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            self.pose = (p.x, p.y, yaw)
            self.last_feedback = time.monotonic()
            actual = TransformStamped()
            actual.header.stamp = transform.header.stamp
            # Fortress Pose_V carries its stamp on the outer message; the TF
            # bridge may leave individual poses unstamped. Use the bridged clock.
            if actual.header.stamp.sec == 0 and actual.header.stamp.nanosec == 0:
                actual.header.stamp = self.get_clock().now().to_msg()
            actual.header.frame_id, actual.child_frame_id = 'map', 'base_footprint'
            actual.transform.translation, actual.transform.rotation = p, q
            self.tf.sendTransform(actual)

    def start_model(self, request, response):
        response.success = not self.failed and not self.state.complete
        if response.success:
            self.started = True
        response.message = 'Model enabled' if response.success else 'Task has ended; restart the simulation for a new episode'
        return response

    def stop_model(self, request, response):
        self.fail('Stopped by user', phase='STOPPED')
        response.success, response.message = True, 'Model stopped'
        return response

    def send_velocity(self, linear=0., angular=0.):
        message = Twist()
        message.linear.x, message.angular.z = float(linear), float(angular)
        self.velocity.publish(message)

    def fail(self, reason, phase='ERROR'):
        self.failed, self.phase = reason, phase
        self.motion.stop(reason)
        self.pending = None
        self.send_velocity()
        self.get_logger().error(reason)
        self.publish_status()

    def append_path(self):
        if self.pose is None:
            return False
        if self.path.poses:
            last = self.path.poses[-1].pose.position
            if math.hypot(self.pose[0] - last.x, self.pose[1] - last.y) < .001:
                return False
        pose = PoseStamped()
        pose.header.frame_id, pose.header.stamp = 'map', self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = self.pose[:2]
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(self.pose[2] / 2), math.cos(self.pose[2] / 2)
        self.path.poses.append(pose)
        return True

    def publish_path(self):
        # Sample actual feedback independently of action completion. Avoid
        # accumulating duplicate points while the robot is stationary.
        if self.pose is not None and time.monotonic() - self.last_feedback <= 1. and self.append_path():
            self.path.header.stamp = self.get_clock().now().to_msg()
            self.paths.publish(self.path)

    def tick(self):
        if self.failed or self.state.complete:
            self.send_velocity()
            if self.state.complete and not self.failed:
                self.phase = 'COMPLETE'
            return
        if self.pose is None or time.monotonic() - self.last_feedback > 1.:
            self.send_velocity()
            return
        now = self.get_clock().now().nanoseconds / 1e9
        if self.first_sim_time is None:
            self.first_sim_time = now
        if now - self.first_sim_time < 1.:
            return  # Allow the physical robot to settle onto the floor.
        if not self.started:
            self.phase = 'READY'
            return
        self.phase = 'RUNNING'
        try:
            if self.pending is not None:
                velocity = self.motion.update(self.pose, now)
                if self.motion.active is not None or self.motion.queue:
                    self.send_velocity(*velocity)
                    return
                expected, action = self.pending
                if self.motion.last_result != 'completed':
                    raise ValueError(f'Policy action {action} did not complete: {self.motion.last_result}')
                observed = self.policy.observe(self.pose, self.state)
                if observed != expected:
                    raise ValueError(f'Physical/model state mismatch: observed {observed.key}, expected {expected.key}')
                self.state, self.pending = observed, None
                self.get_logger().info(f'Step {self.motion.step}: state={self.state.key}')
                if self.state.complete:
                    self.phase = 'COMPLETE'
                    self.send_velocity()
                    self.get_logger().info(f'MODEL TASK COMPLETE: {self.motion.action_count} actions, '
                                           f'{self.motion.step} Steps; both balls delivered.')
                self.publish_status()
                if self.state.complete:
                    return
            if self.motion.action_count >= self.policy.max_actions:
                raise ValueError('Model exceeded max_actions')
            observed = self.policy.observe(self.pose, self.state)
            if observed != self.state:
                raise ValueError('Robot moved outside the expected policy state')
            action = self.policy.predict(observed)
            expected = self.policy.transition(observed, action)
            # Look ahead one learned action so intermediate cell centres do not
            # become braking targets. Pickup/drop and Step still update per cell.
            continuous = (action == 0 and expected != observed and not expected.complete and
                          self.policy.predict(expected) == 0 and
                          self.policy.transition(expected, 0) != expected)
            self.motion.accept(COMMANDS[action], target=self.policy.target_pose(expected), continuous=continuous)
            self.pending = expected, action
            self.get_logger().info(f'Step {self.motion.step}: Q[{observed.key}] -> action {action}')
            self.publish_status()
            # Start the next action in this tick, without publishing a zero Twist
            # between consecutive forward actions.
            self.send_velocity(*self.motion.update(self.pose, now))
        except ValueError as error:
            self.fail(str(error))

    def publish_status(self):
        self.steps.publish(Int32(data=self.motion.step))
        status = self.motion.status()
        status.update(ready=self.pose is not None, pose=self.pose, phase=self.phase,
                      model=self.model_source, expected_actions=self.expected_actions,
                      expected_steps=self.expected_steps,
                      state=self.state.key, success=self.state.complete and not self.failed,
                      error=self.failed)
        self.status.publish(String(data=json.dumps(status)))

    def publish_theme(self):
        self.publish_markers()
        if not self.scene_client.service_is_ready():
            return
        poses = scene_poses(self.maze, self.policy.balls, self.policy.targets,
                            (self.state.blue, self.state.red), self.pose)
        for name, position in poses.items():
            future = self.scene_futures.get(name)
            if future is not None:
                if not future.done():
                    continue
                try:
                    if not future.result().success:
                        self.scene_positions.pop(name, None)
                except Exception as error:
                    self.scene_positions.pop(name, None)
                    self.get_logger().warning(f'Gazebo portrait update: {error}', throttle_duration_sec=5.)
            if self.scene_positions.get(name) == position:
                continue
            request = SetEntityPose.Request()
            request.entity.name, request.entity.type = name, Entity.MODEL
            request.pose.position.x, request.pose.position.y, request.pose.position.z = map(float, position)
            request.pose.orientation.w = 1.
            self.scene_futures[name] = self.scene_client.call_async(request)
            self.scene_positions[name] = position

    def publish_markers(self):
        markers = MarkerArray()
        for index, (state, start, target) in enumerate(zip(
                (self.state.blue, self.state.red), self.policy.balls, self.policy.targets)):
            portrait = Marker()
            portrait.header.frame_id, portrait.ns, portrait.id = 'map', 'task_people', index
            portrait.type, portrait.action = Marker.MESH_RESOURCE, Marker.ADD
            portrait.mesh_resource = (self.theme_directory / f'{PEOPLE[index]}.dae').resolve().as_uri()
            portrait.mesh_use_embedded_materials = True
            portrait.pose.orientation.w = 1.
            portrait.scale.x = portrait.scale.y = portrait.scale.z = DELIVERED_SIZE if state == DELIVERED else PORTRAIT_SIZE
            portrait.color.r = portrait.color.g = portrait.color.b = portrait.color.a = 1.
            portrait.pose.position.x, portrait.pose.position.y, portrait.pose.position.z = character_pose(
                self.maze, start, target, state, self.pose)
            markers.markers.append(portrait)
            goal = Marker()
            goal.header.frame_id, goal.ns, goal.id = 'map', 'task_targets', index
            goal.type, goal.action, goal.pose.orientation.w = Marker.MESH_RESOURCE, Marker.ADD, 1.
            goal.mesh_resource = (self.theme_directory / f'{GOALS[index]}.dae').resolve().as_uri()
            goal.mesh_use_embedded_materials = True
            goal.pose.position.x, goal.pose.position.y = self.maze.cell_center(target)
            goal.pose.position.x += GOAL_OFFSET
            goal.pose.position.z = .012
            goal.scale.x = goal.scale.y = goal.scale.z = GOAL_SIZE
            goal.color.r = goal.color.g = goal.color.b = goal.color.a = 1.
            markers.markers.append(goal)
        text = Marker()
        text.header.frame_id, text.ns, text.id = 'map', 'model_status', 0
        text.type, text.action, text.pose.orientation.w = Marker.TEXT_VIEW_FACING, Marker.ADD, 1.
        text.pose.position.x = self.maze.origin[0] + self.maze.grid * self.maze.cell_size / 2
        text.pose.position.y, text.pose.position.z = self.maze.origin[1] - .35, .2
        text.scale.z = .16
        text.color.r, text.color.g, text.color.b, text.color.a = .1, .2, .35, 1.
        delivered = int(self.state.blue == DELIVERED) + int(self.state.red == DELIVERED)
        text.text = f'{self.phase} | Step {self.motion.step} | Delivered {delivered}/2'
        markers.markers.append(text)
        self.markers.publish(markers)


def main():
    rclpy.init()
    node = None
    try:
        node = PolicyController()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                if rclpy.ok():
                    node.send_velocity()
            except RuntimeError:
                # SIGINT can invalidate the context between ok() and publish().
                if rclpy.ok():
                    raise
            finally:
                node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
