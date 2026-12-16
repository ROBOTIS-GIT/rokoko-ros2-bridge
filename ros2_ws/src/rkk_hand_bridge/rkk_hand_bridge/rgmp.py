"""RGMP v2 wire format: framing, and decoding of the solved-hand payloads."""

import json
import struct
from dataclasses import dataclass

MSG_DEFINITION = 1
MSG_DATA = 2
MSG_DISCONNECT = 3

DEVICE_TYPE = "solved_hand"
GROUP_NAME = "joints_openxr"
JOINT_COUNT = 26
RADIUS_LABEL = "joint_radius"
XR_PREFIX = "xr_"

MISSING_OPENXR_GROUP = "missing_joints_openxr"
MISSING_ELBOW_GROUP = "missing_elbow_group"
WRONG_JOINT_COUNT = "wrong_joint_count"

_POSE_SIZE = 28  # FLOAT[7]: position + quaternion, 4 bytes each
_DATA_HEADER_SIZE = 16  # device_id, group_id, timestamp_us


@dataclass(frozen=True)
class Pose:
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]  # x, y, z, w


@dataclass(frozen=True)
class Definition:
    device_id: int
    hand: str
    timestamp_epoch: str | None
    group_id: int
    joint_names: tuple[str, ...]
    joint_radii: tuple[float, ...]
    elbow_group_id: int  # joints_local or joints_world, whose first transform is the forearm


@dataclass(frozen=True)
class DataFrame:
    device_id: int
    group_id: int
    timestamp_us: int
    joints: tuple[Pose, ...]
    elbow: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Disconnect:
    device_id: int


def read_frame(sock) -> tuple[int, bytes]:
    msg_prefix, msg_len = struct.unpack("<II", _read_exact(sock, 8))
    return msg_prefix, _read_exact(sock, msg_len)


def _read_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("connection closed")
        buf.extend(chunk)
    return bytes(buf)


def decode_definition(payload: bytes) -> Definition | None:
    definition = json.loads(payload)
    if definition.get("device_type") != DEVICE_TYPE:
        return None

    groups = definition.get("groups") or []
    group_id, group = _find_group(groups)
    if group is None:
        return None

    joint_names = tuple(
        stream["target_frame"].removeprefix(XR_PREFIX) for stream in group["streams"]
    )
    if len(joint_names) != JOINT_COUNT:
        return None
    elbow_group_id = _find_elbow_group(groups)
    if elbow_group_id is None:
        return None
    radii = _radii_by_joint(definition.get("static_data") or [])

    info = definition.get("device_info") or {}
    return Definition(
        device_id=definition["device_id"],
        hand=info.get("hand", "unknown"),
        timestamp_epoch=definition.get("timestamp_epoch"),
        group_id=group_id,
        joint_names=joint_names,
        joint_radii=tuple(radii.get(name, 0.0) for name in joint_names),
        elbow_group_id=elbow_group_id,
    )


def describe_unsupported(payload: bytes) -> str | None:
    """Why decode_definition returned None for this payload, or None if
    it's not worth a warning (e.g. not a solved-hand device at all)."""
    definition = json.loads(payload)
    if definition.get("device_type") != DEVICE_TYPE:
        return None
    groups = definition.get("groups") or []
    _, group = _find_group(groups)
    if group is None:
        return MISSING_OPENXR_GROUP
    count = len(group.get("streams") or [])
    if count != JOINT_COUNT:
        return f"{WRONG_JOINT_COUNT}:{count}"
    return MISSING_ELBOW_GROUP if _find_elbow_group(groups) is None else None


def _find_group(groups: list, name: str = GROUP_NAME) -> tuple[int, dict | None]:
    for index, group in enumerate(groups):
        if group.get("name") == name:
            # The wire id is the array index unless the group states one.
            return group.get("group_id", group.get("id", index)), group
    return -1, None


def _find_elbow_group(groups: list) -> int | None:
    for name in ("joints_local", "joints_world"):
        group_id, group = _find_group(groups, name)
        streams = (group or {}).get("streams") or []
        if streams and streams[0]["target_frame"].endswith("_fore_arm"):
            return group_id
    return None


def _radii_by_joint(static_data: list) -> dict:
    radii = {}
    for entry in static_data:
        if entry.get("custom_label") == RADIUS_LABEL:
            name = entry["target_frame"].removeprefix(XR_PREFIX)
            radii[name] = entry["value"]
    return radii


def decode_data_header(payload: bytes) -> tuple[int, int, int]:
    return struct.unpack_from("<IIQ", payload, 0)


def decode_data(payload: bytes) -> DataFrame:
    device_id, group_id, timestamp_us = decode_data_header(payload)
    joints = tuple(
        _decode_pose(payload, _DATA_HEADER_SIZE + i * _POSE_SIZE)
        for i in range(JOINT_COUNT)
    )
    return DataFrame(device_id, group_id, timestamp_us, joints)


def decode_elbow(payload: bytes) -> tuple[float, float, float]:
    return _decode_pose(payload, _DATA_HEADER_SIZE).position


def _decode_pose(payload: bytes, offset: int) -> Pose:
    x, y, z, qx, qy, qz, qw = struct.unpack_from("<7f", payload, offset)
    return Pose((x, y, z), (qx, qy, qz, qw))


def decode_disconnect(payload: bytes) -> Disconnect:
    (device_id,) = struct.unpack("<I", payload)
    return Disconnect(device_id)
