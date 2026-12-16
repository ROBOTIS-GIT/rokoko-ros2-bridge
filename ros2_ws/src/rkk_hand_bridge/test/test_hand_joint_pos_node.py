"""Each hand-frame message names its own hand frame."""

import rclpy
from geometry_msgs.msg import Point, Pose
from rkk_hand_msgs.msg import HandJoints as RokokoHandJoints

from rkk_hand_bridge.hand21 import XR_NAMES
from rkk_hand_bridge.hand_joint_pos_node import HandJointPos


def _frame(hand):
    msg = RokokoHandJoints(hand=hand)
    msg.joints = [Pose() for _ in range(26)]
    for name in ("wrist", "index_proximal", "middle_proximal", "little_proximal"):
        msg.joints[XR_NAMES.index(name)].position.y = 0.0 if name == "wrist" else 0.09
    msg.joints[XR_NAMES.index("index_proximal")].position.x = 0.03
    msg.joints[XR_NAMES.index("little_proximal")].position.x = -0.03
    msg.header.stamp.sec = 7
    return msg


def test_frame_id_per_hand():
    rclpy.init()
    try:
        node = HandJointPos()
        sent = {side: [] for side in node.pubs}
        for side, pub in node.pubs.items():
            pub.publish = sent[side].append
        node.on_hand(_frame(RokokoHandJoints.HAND_LEFT))
        node.on_hand(_frame(RokokoHandJoints.HAND_RIGHT))
        assert [m.header.frame_id for m in sent["left"] + sent["right"]] == ["rkk_left_hand", "rkk_right_hand"]
        assert sent["left"][0].header.stamp.sec == 7
        node.destroy_node()
    finally:
        rclpy.shutdown()


def test_the_elbow_goes_out_in_the_hand_frame():
    rclpy.init()
    try:
        node = HandJointPos()
        sent = []
        node.arm_pubs["left"].publish = sent.append
        msg = _frame(RokokoHandJoints.HAND_LEFT)
        msg.elbow = Point(y=-0.28)
        node.on_hand(msg)
        assert sent[0].header.frame_id == "rkk_left_hand" and len(sent[0].joints) == 21
        assert abs(sent[0].elbow.z + 0.28) < 1e-6
        node.destroy_node()
    finally:
        rclpy.shutdown()
