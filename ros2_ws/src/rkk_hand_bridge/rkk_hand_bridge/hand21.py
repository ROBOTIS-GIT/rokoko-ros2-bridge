"""26 OpenXR hand joints to the 21 MediaPipe points of the ROBOTIS hand retargeting."""

import numpy as np

# XrHandJointEXT order, as in HandDescription.joint_names
XR_NAMES = ("palm", "wrist", "thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip") + tuple(
    f"{finger}_{joint}"
    for finger in ("index", "middle", "ring", "little")
    for joint in ("metacarpal", "proximal", "intermediate", "distal", "tip")
)
# the OpenXR joint of each MediaPipe point: wrist, thumb cmc/mcp/ip/tip, then mcp/pip/dip/tip of index..little
MP_FROM_XR = ("wrist", "thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip") + tuple(
    f"{finger}_{joint}"
    for finger in ("index", "middle", "ring", "little")
    for joint in ("proximal", "intermediate", "distal", "tip")
)
XR_TO_MP = np.array([XR_NAMES.index(n) for n in MP_FROM_XR])
WRIST, INDEX_MCP, MIDDLE_MCP, LITTLE_MCP = 0, 5, 9, 17


def to_hand21(xr_positions, side, *extra):
    """The 21 points, then extra, in the hand frame: wrist origin, +z to middle base, +y to little (L) / thumb (R)."""
    p = np.asarray(xr_positions, dtype=np.float64)[XR_TO_MP]
    z = p[MIDDLE_MCP] - p[WRIST]
    z /= np.linalg.norm(z)
    across = p[LITTLE_MCP] - p[INDEX_MCP]
    if side == "right":
        across = -across
    y = across - (across @ z) * z
    y /= np.linalg.norm(y)
    points = np.vstack([p, np.reshape(np.asarray(extra, dtype=np.float64), (-1, 3))])
    return (points - p[WRIST]) @ np.stack([np.cross(y, z), y, z]).T


def to_hand21_coil(xr_positions):
    """Return the 21 hand points in the Coil Pro frame, or None without a Coil Pro (wrist at the origin)."""
    p = np.asarray(xr_positions, dtype=np.float64)[XR_TO_MP]
    return None if np.allclose(p[WRIST], 0.0) else p
