"""Publish the hands of the bridge in the Coil Pro frame as /coil/<side>_hand/hand_joint_pos and hand_arm_joint_pos."""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rkk_hand_msgs.msg import HandJoints as RokokoHandJoints
from robotis_interfaces.msg import HandArmJoints, HandJoints

from rkk_hand_bridge.hand21 import to_hand21_coil
from rkk_hand_bridge.hand_joint_pos_node import SENSOR_QOS, SIDES, to_point32, with_elbow


class CoilHandJointPos(Node):
    """Publish each solved hand frame only while a Coil Pro tracks it."""

    def __init__(self):
        super().__init__("rkk_coil_hand_joint_pos")
        topic = self.declare_parameter("input_topic", "/rkk_hand_bridge/hand/joints").value
        self.pubs = {side: self.create_publisher(HandJoints, f"/coil/{side}_hand/hand_joint_pos", SENSOR_QOS)
                     for side in SIDES.values()}
        self.arm_pubs = {side: self.create_publisher(HandArmJoints, f"/coil/{side}_hand/hand_arm_joint_pos", SENSOR_QOS)
                         for side in SIDES.values()}
        self.tracking = {side: None for side in SIDES.values()}
        self.create_subscription(RokokoHandJoints, topic, self.on_hand, SENSOR_QOS)

    def on_hand(self, msg):
        side = SIDES.get(msg.hand)
        if side is None:
            return
        points = to_hand21_coil([(j.position.x, j.position.y, j.position.z) for j in msg.joints])
        tracking = points is not None
        if tracking != self.tracking[side]:
            # rclpy fixes the log severity per call site
            if tracking:
                self.get_logger().info(f"{side} hand: Coil Pro tracking, publishing")
            else:
                self.get_logger().warning(f"{side} hand: no Coil Pro (wrist at origin), not publishing")
            self.tracking[side] = tracking
        if not tracking:
            return
        out = HandJoints()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "rkk_coil_pro"
        out.joints = to_point32(points)
        self.pubs[side].publish(out)
        self.arm_pubs[side].publish(with_elbow(out, (msg.elbow.x, msg.elbow.y, msg.elbow.z)))


def main(args=None):
    rclpy.init(args=args)
    node = CoilHandJointPos()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
