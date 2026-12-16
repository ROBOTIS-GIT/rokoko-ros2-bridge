import numpy as np
import pytest

from rkk_hand_bridge.hand21 import (INDEX_MCP, LITTLE_MCP, MIDDLE_MCP, WRIST, XR_NAMES, XR_TO_MP, to_hand21,
                                   to_hand21_coil)


def _hand(seed=0):
    """Return 26 OpenXR joint positions of a plausible left hand: fingers along +y, palm toward -z."""
    rng = np.random.default_rng(seed)
    p = np.zeros((26, 3))
    for k, finger in enumerate(("index", "middle", "ring", "little")):
        base = np.array([0.03 - 0.02 * k, 0.09, 0.0])
        for j, joint in enumerate(("metacarpal", "proximal", "intermediate", "distal", "tip")):
            p[XR_NAMES.index(f"{finger}_{joint}")] = base + [0, 0.025 * j, -0.004 * j]
    for j, joint in enumerate(("metacarpal", "proximal", "distal", "tip")):
        p[XR_NAMES.index(f"thumb_{joint}")] = [0.03 + 0.02 * j, 0.02 + 0.02 * j, -0.01 * j]
    p[XR_NAMES.index("palm")] = [0.0, 0.05, 0.0]
    return p + rng.normal(scale=0.002, size=p.shape)


def _rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_mapping_has_21_distinct_joints():
    assert len(XR_NAMES) == 26 and len(set(XR_TO_MP)) == 21


@pytest.mark.parametrize("side", ["left", "right"])
def test_hand_frame(side):
    h = to_hand21(_hand(), side)
    assert np.allclose(h[WRIST], 0)
    assert np.allclose(h[MIDDLE_MCP, :2], 0) and h[MIDDLE_MCP, 2] > 0
    across = (h[LITTLE_MCP] - h[INDEX_MCP])[1]
    assert across > 0 if side == "left" else across < 0


@pytest.mark.parametrize("side", ["left", "right"])
def test_independent_of_world_pose(side):
    p = _hand(1)
    moved = p @ _rotation(2).T + [0.4, -1.2, 0.9]
    assert np.allclose(to_hand21(p, side), to_hand21(moved, side), atol=1e-9)


def test_coil_keeps_positions_in_mediapipe_order():
    p = _hand(3) + [0.7, -0.07, -0.22]
    np.testing.assert_array_equal(to_hand21_coil(p), p[XR_TO_MP])


@pytest.mark.parametrize("side", ["left", "right"])
def test_coil_points_in_the_hand_frame_are_the_retargeting_points(side):
    p = _hand(4) @ _rotation(5).T + [0.7, -0.07, -0.22]
    spread = np.zeros(26, dtype=int)
    spread[XR_TO_MP] = np.arange(21)
    assert np.allclose(to_hand21(to_hand21_coil(p)[spread], side), to_hand21(p, side), atol=1e-12)


@pytest.mark.parametrize("wrist", [(0.0, 0.0, 0.0), (6.2e-17, -1.1e-17, 0.0)])
def test_coil_wrist_at_origin_means_no_coil(wrist):
    p = _hand(6)
    p[XR_NAMES.index("wrist")] = wrist  # 1e-17: rounding after the Coil Pro is switched off
    assert to_hand21_coil(p) is None


@pytest.mark.parametrize("side", ["left", "right"])
def test_extra_points_move_with_the_hand_frame(side):
    p, elbow, turn = _hand(6), np.array([0.01, -0.28, 0.03]), _rotation(7)
    points = to_hand21(p, side, elbow)
    assert np.allclose(points[:21], to_hand21(p, side))
    assert np.allclose(points, to_hand21(p @ turn.T + 0.5, side, turn @ elbow + 0.5), atol=1e-9)
