"""Publish the hands of the bridge as /<side>_hand/hand_joint_pos, and with the elbow as hand_arm_joint_pos."""

import numpy as np
import rclpy
from geometry_msgs.msg import Point32
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from rkk_hand_msgs.msg import HandJoints as RokokoHandJoints
from robotis_interfaces.msg import HandArmJoints, HandJoints

from rkk_hand_bridge.hand21 import to_hand21

SENSOR_QOS = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT,
                        durability=QoSDurabilityPolicy.VOLATILE)
SIDES = {RokokoHandJoints.HAND_LEFT: "left", RokokoHandJoints.HAND_RIGHT: "right"}


class HandJointPos(Node):
    """Convert each solved hand frame of the bridge and publish it on the topic of its side."""

    def __init__(self):
        super().__init__("rkk_hand_joint_pos")
        topic = self.declare_parameter("input_topic", "/rkk_hand_bridge/hand/joints").value
        self.pubs = {side: self.create_publisher(HandJoints, f"/{side}_hand/hand_joint_pos", SENSOR_QOS)
                     for side in SIDES.values()}
        self.arm_pubs = {side: self.create_publisher(HandArmJoints, f"/{side}_hand/hand_arm_joint_pos", SENSOR_QOS)
                         for side in SIDES.values()}
        self.create_subscription(RokokoHandJoints, topic, self.on_hand, SENSOR_QOS)

    def on_hand(self, msg):
        side = SIDES.get(msg.hand)
        if side is None:
            return
        points = to_hand21([(j.position.x, j.position.y, j.position.z) for j in msg.joints], side,
                           (msg.elbow.x, msg.elbow.y, msg.elbow.z))
        out = HandJoints()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = f"rkk_{side}_hand"
        out.joints = to_point32(points[:21])
        self.pubs[side].publish(out)
        self.arm_pubs[side].publish(with_elbow(out, points[21]))


def to_point32(points):
    return [Point32(x=x, y=y, z=z) for x, y, z in np.asarray(points, dtype=float).tolist()]


def with_elbow(hand, elbow):
    """HandArmJoints of a HandJoints message and the elbow in its frame."""
    return HandArmJoints(header=hand.header, joints=hand.joints, elbow=to_point32([elbow])[0])


def main(args=None):
    rclpy.init(args=args)
    node = HandJointPos()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
