"""3D geometry builders for the trajectory strip and aircraft mesh."""

from __future__ import annotations

import numpy as np

from .models import Trajectory


def build_strip_geometry(
    traj: Trajectory, strip_width: float = 4.0, yaw_stride: int = 6
) -> dict:
    """Build wing-plane ribbon surface and yaw indicator segments from a Trajectory."""
    pos = traj.pos
    right = traj.right
    forward = traj.forward

    yaw_rad = np.deg2rad(traj.yaw_offset_deg)[:, None]
    yaw_dir = np.cos(yaw_rad) * right - np.sin(yaw_rad) * forward

    half_w = strip_width / 2.0
    left_edge = pos - half_w * right
    right_edge = pos + half_w * right

    idx = np.arange(0, len(pos), max(1, yaw_stride))
    yaw_segments = np.full((len(idx), 3, 3), np.nan)
    yaw_segments[:, 0, :] = pos[idx] - half_w * yaw_dir[idx]
    yaw_segments[:, 1, :] = pos[idx] + half_w * yaw_dir[idx]

    return {
        "strip_x": np.column_stack([left_edge[:, 0], right_edge[:, 0]]),
        "strip_y": np.column_stack([left_edge[:, 1], right_edge[:, 1]]),
        "strip_z": np.column_stack([left_edge[:, 2], right_edge[:, 2]]),
        "yaw_lines": yaw_segments.reshape(-1, 3),
        "pos": pos,
    }


def build_plane_mesh(
    pos: np.ndarray,
    forward: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    scale: float = 4.0,
) -> dict:
    """Build a lightweight 3D delta-wing aircraft Mesh3d dict in world ENU coordinates."""
    # Local body offsets: (forward, right, up)
    local_verts = np.array(
        [
            [0.80, 0.00, 0.00],    # 0: nose
            [-0.45, -0.75, 0.00],  # 1: left wingtip
            [-0.45, 0.75, 0.00],   # 2: right wingtip
            [-0.35, 0.00, 0.00],   # 3: tail base
            [-0.55, 0.00, 0.32],   # 4: vertical stabilizer top
            [-0.20, 0.00, -0.10],  # 5: fuselage keel
        ],
        dtype=float,
    )

    basis = np.column_stack([forward, right, up])
    world_verts = pos[None, :] + scale * (local_verts @ basis.T)

    # Triangles: left wing, right wing, vertical fin, keel
    i = [0, 0, 0, 0]
    j = [1, 3, 3, 1]
    k = [3, 2, 4, 5]

    return {
        "x": world_verts[:, 0].tolist(),
        "y": world_verts[:, 1].tolist(),
        "z": world_verts[:, 2].tolist(),
        "i": i,
        "j": j,
        "k": k,
    }
