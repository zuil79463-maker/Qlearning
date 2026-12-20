"""Publish Gazebo laser scans and finite XYZ points in a stable ROS laser frame."""

import math
import struct

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2, PointField


def scan_cloud(scan):
    points = bytearray()
    for index, distance in enumerate(scan.ranges):
        if math.isfinite(distance) and scan.range_min <= distance <= scan.range_max:
            angle = scan.angle_min + index * scan.angle_increment
            points.extend(struct.pack('<fff', distance * math.cos(angle), distance * math.sin(angle), 0.))
    cloud = PointCloud2()
    cloud.header = scan.header
    cloud.height, cloud.width = 1, len(points) // 12
    cloud.fields = [PointField(name=name, offset=index * 4, datatype=PointField.FLOAT32, count=1)
                    for index, name in enumerate(('x', 'y', 'z'))]
    cloud.is_bigendian, cloud.is_dense = False, True
    cloud.point_step, cloud.row_step = 12, len(points)
    cloud.data = bytes(points)
    return cloud


class LidarPoints(Node):
    def __init__(self):
        super().__init__('maze_lidar_points')
        self.scan = self.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
        self.points = self.create_publisher(PointCloud2, '/scan/points', qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan_raw', self.receive, qos_profile_sensor_data)

    def receive(self, message):
        message.header.frame_id = 'laser_link'
        self.scan.publish(message)
        self.points.publish(scan_cloud(message))


def main():
    rclpy.init()
    node = LidarPoints()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
