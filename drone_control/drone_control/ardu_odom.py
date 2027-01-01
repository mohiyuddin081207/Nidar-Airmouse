#!/usr/bin/env python3
# /odom_rf2o                    -> vision_pose/pose   (to ArduPilot)
# local_position/pose           -> /odom and TF odom -> base_link   (from ArduPilot)
import rclpy
from rclpy.clock import Clock
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster


class ArduOdom(Node):
    def __init__(self):
        super().__init__('ardu_odom')
        self.vision_pub = self.create_publisher(PoseStamped, 'vision_pose/pose', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf_pub = TransformBroadcaster(self)
        self.create_subscription(Odometry, '/odom_rf2o', self.rf2o_cb, 10)
        self.create_subscription(PoseStamped, 'local_position/pose', self.pose_cb,
                                 qos_profile_sensor_data)

    def rf2o_cb(self, msg):
        out = PoseStamped()
        out.header.stamp = Clock().now().to_msg()     # PC time: MAVROS needs it
        out.header.frame_id = 'map'
        out.pose = msg.pose.pose
        self.vision_pub.publish(out)

    def pose_cb(self, msg):
        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id, odom.child_frame_id = 'odom', 'base_link'
        odom.pose.pose = msg.pose
        self.odom_pub.publish(odom)

        t = TransformStamped()
        t.header = odom.header
        t.child_frame_id = 'base_link'
        p = msg.pose.position
        t.transform.translation.x = p.x
        t.transform.translation.y = p.y
        t.transform.translation.z = p.z
        t.transform.rotation = msg.pose.orientation
        self.tf_pub.sendTransform(t)


def main():
    rclpy.init()
    try:
        rclpy.spin(ArduOdom())
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()