import numpy as np
import pytest

from rkk_hand_bridge.hand21 import INDEX_MCP, LITTLE_MCP, MIDDLE_MCP, WRIST, XR_NAMES, XR_TO_MP, to_hand21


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
