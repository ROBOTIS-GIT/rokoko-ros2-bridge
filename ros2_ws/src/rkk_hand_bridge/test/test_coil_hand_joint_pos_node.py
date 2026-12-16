"""The Coil Pro converter survives the Coil Pro going off and on, and publishes only while it tracks."""

import rclpy
from geometry_msgs.msg import Pose
from rkk_hand_msgs.msg import HandJoints as RokokoHandJoints

from rkk_hand_bridge.coil_hand_joint_pos_node import CoilHandJointPos


def _frame(hand, wrist):
    msg = RokokoHandJoints(hand=hand)
    msg.joints = [Pose() for _ in range(26)]
    for k, j in enumerate(msg.joints):
        j.position.x, j.position.y, j.position.z = 0.7 + 0.01 * k, 0.1, -0.2
    msg.joints[1].position.x, msg.joints[1].position.y, msg.joints[1].position.z = wrist
    return msg


def test_on_off_on_publishes_only_while_tracking():
    rclpy.init()
    try:
        node = CoilHandJointPos()
        sent = {side: [] for side in node.pubs}
        for side, pub in node.pubs.items():
            pub.publish = sent[side].append
        on, off, residue = (0.75, 0.1, -0.2), (0.0, 0.0, 0.0), (6.2e-17, 0.0, -1.1e-17)
        for wrist in (on, off, residue, on, off, on):
            node.on_hand(_frame(RokokoHandJoints.HAND_LEFT, wrist))
            node.on_hand(_frame(RokokoHandJoints.HAND_RIGHT, wrist))
        assert len(sent["left"]) == len(sent["right"]) == 3
        assert all(m.header.frame_id == "rkk_coil_pro" for m in sent["left"] + sent["right"])
        node.destroy_node()
    finally:
        rclpy.shutdown()
