"""Continuous-curve trajectory interpolation from waypoints."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .models import Trajectory


def interpolate_trajectory(
    waypoints: dict, n_samples: int = 250, method: str = "pchip"
) -> Trajectory:
    """Interpolate continuous curves through waypoints into a sampled Trajectory."""
    interpolator = PchipInterpolator if method == "pchip" else CubicSpline
    t_wp = np.asarray(waypoints["t"], dtype=float)
    t_eval = np.linspace(t_wp[0], t_wp[-1], n_samples)

    splines = {
        k: interpolator(t_wp, np.asarray(waypoints[k], dtype=float))
        for k in ("x", "y", "z", "roll_deg", "yaw_deg")
    }

    pos = np.column_stack([splines[k](t_eval) for k in ("x", "y", "z")])
    vel = np.column_stack([splines[k].derivative()(t_eval) for k in ("x", "y", "z")])
    speed = np.linalg.norm(vel, axis=1, keepdims=True)
    forward = vel / np.maximum(speed, 1e-9)

    right_raw = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    norms = np.linalg.norm(right_raw, axis=1, keepdims=True)
    vertical = norms[:, 0] < 1e-6
    if np.any(vertical):
        right_raw[vertical] = np.cross(forward[vertical], np.array([1.0, 0.0, 0.0]))
        norms = np.linalg.norm(right_raw, axis=1, keepdims=True)

    r0 = right_raw / norms
    n0 = np.cross(r0, forward)

    roll_deg = splines["roll_deg"](t_eval)
    yaw_offset_deg = splines["yaw_deg"](t_eval)
    roll_rad = np.deg2rad(roll_deg)[:, None]

    right = np.cos(roll_rad) * r0 - np.sin(roll_rad) * n0
    right = right / np.linalg.norm(right, axis=1, keepdims=True)
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up, axis=1, keepdims=True)

    pitch_deg = np.rad2deg(np.arcsin(np.clip(forward[:, 2], -1.0, 1.0)))
    heading_deg = np.rad2deg(np.arctan2(forward[:, 0], forward[:, 1])) % 360.0

    return Trajectory(
        t=t_eval,
        pos=pos,
        vel=vel,
        forward=forward,
        right=right,
        up=up,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=heading_deg,
        yaw_offset_deg=yaw_offset_deg,
    )


def interpolate_guide_path(
    points: np.ndarray | list[list[float]],
    n_samples: int = 200,
    method: str = "pchip",
) -> np.ndarray:
    """Interpolate a 3D guide curve through [x, y, z] waypoints without time or attitude."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        return np.empty((0, 3), dtype=float)

    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], diffs > 1e-9])
    pts = pts[keep]
    if len(pts) < 2:
        return np.empty((0, 3), dtype=float)

    n_samples = max(2, int(n_samples))
    if len(pts) == 2:
        alpha = np.linspace(0.0, 1.0, n_samples)[:, None]
        return (1.0 - alpha) * pts[0] + alpha * pts[1]

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    s_eval = np.linspace(0.0, s[-1], n_samples)

    interpolator = PchipInterpolator if method == "pchip" else CubicSpline
    return np.column_stack([interpolator(s, pts[:, axis])(s_eval) for axis in range(3)])


def simplify_path(
    points: np.ndarray | list[list[float]],
    n_points: int = 10,
    smooth_passes: int = 0,
) -> np.ndarray:
    """Smooth and resample a dense [x, y, z] trajectory into simplified waypoints."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        return np.empty((0, 3), dtype=float)

    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], diffs > 1e-9])
    pts = pts[keep].copy()
    if len(pts) < 2:
        return np.empty((0, 3), dtype=float)

    for _ in range(max(0, int(smooth_passes))):
        if len(pts) >= 3:
            pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    if s[-1] <= 1e-9:
        return np.empty((0, 3), dtype=float)

    k = min(max(2, int(n_points)), len(pts))
    s_eval = np.linspace(0.0, s[-1], k)
    return np.column_stack([np.interp(s_eval, s, pts[:, axis]) for axis in range(3)])
