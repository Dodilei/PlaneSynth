"""Interactive 3D static and temporal animated Plotly trajectory visualizations."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .geometry import build_plane_mesh, build_strip_geometry
from .models import Trajectory


def _add_strip_traces(fig: go.Figure, geom: dict) -> None:
    """Add wing-fuselage strip, trajectory centerline, and yaw lines to a figure."""
    fig.add_trace(
        go.Surface(
            x=geom["strip_x"],
            y=geom["strip_y"],
            z=geom["strip_z"],
            surfacecolor=np.zeros_like(geom["strip_x"]),
            colorscale=[[0, "#4A90E2"], [1, "#4A90E2"]],
            showscale=False,
            opacity=0.55,
            name="Wing-Fuselage Plane",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=geom["pos"][:, 0],
            y=geom["pos"][:, 1],
            z=geom["pos"][:, 2],
            mode="lines",
            line=dict(color="#111111", width=3),
            name="Trajectory",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=geom["yaw_lines"][:, 0],
            y=geom["yaw_lines"][:, 1],
            z=geom["yaw_lines"][:, 2],
            mode="lines",
            line=dict(color="#D9534F", width=2),
            name="Yaw Lines",
        )
    )


def plot_trajectory_3d(
    traj: Trajectory,
    strip_width: float = 4.0,
    yaw_stride: int = 6,
    title: str = "3D Trajectory",
) -> go.Figure:
    """Create a static interactive 3D trajectory plot with wing-fuselage strip."""
    geom = build_strip_geometry(traj, strip_width=strip_width, yaw_stride=yaw_stride)
    fig = go.Figure()
    _add_strip_traces(fig, geom)

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="X (East)",
            yaxis_title="Y (North)",
            zaxis_title="Z (Altitude)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        height=700,
    )
    return fig


def _compute_scene_bounds(geom: dict, pad_extra: float) -> tuple[dict, dict]:
    """Compute fixed axis ranges and proportional manual aspect ratio."""
    all_x = np.concatenate([geom["strip_x"].ravel(), geom["pos"][:, 0]])
    all_y = np.concatenate([geom["strip_y"].ravel(), geom["pos"][:, 1]])
    all_z = np.concatenate([geom["strip_z"].ravel(), geom["pos"][:, 2]])

    ranges = []
    spans = []
    for arr in (all_x, all_y, all_z):
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        span = max(hi - lo, 1.0)
        pad = max(0.08 * span, pad_extra)
        ranges.append([lo - pad, hi + pad])
        spans.append((hi + pad) - (lo - pad))

    max_span = max(spans)
    aspect = {
        "x": spans[0] / max_span,
        "y": spans[1] / max_span,
        "z": spans[2] / max_span,
    }
    scene_axes = {
        "xaxis": dict(title="X (East)", range=ranges[0]),
        "yaxis": dict(title="Y (North)", range=ranges[1]),
        "zaxis": dict(title="Z (Altitude)", range=ranges[2]),
        "aspectmode": "manual",
        "aspectratio": aspect,
    }
    return scene_axes, aspect


def plot_trajectory_animated(
    traj: Trajectory,
    strip_width: float = 4.0,
    yaw_stride: int = 6,
    plane_scale: float | None = None,
    max_frames: int = 120,
    title: str = "Animated 3D Trajectory",
) -> go.Figure:
    """Create a temporal 3D animation with a plane mesh moving along the strip."""
    geom = build_strip_geometry(traj, strip_width=strip_width, yaw_stride=yaw_stride)
    scale = float(plane_scale) if plane_scale is not None else max(strip_width * 1.1, 4.0)

    fig = go.Figure()
    _add_strip_traces(fig, geom)

    init_mesh = build_plane_mesh(
        traj.pos[0], traj.forward[0], traj.right[0], traj.up[0], scale=scale
    )
    fig.add_trace(
        go.Mesh3d(
            x=init_mesh["x"],
            y=init_mesh["y"],
            z=init_mesh["z"],
            i=init_mesh["i"],
            j=init_mesh["j"],
            k=init_mesh["k"],
            color="#FF6B35",
            opacity=0.95,
            flatshading=True,
            name="Aircraft",
        )
    )

    n_pts = len(traj.t)
    if n_pts <= max_frames:
        indices = np.arange(n_pts)
    else:
        indices = np.unique(np.round(np.linspace(0, n_pts - 1, max_frames)).astype(int))

    frames = []
    slider_steps = []
    for frame_idx, pt_idx in enumerate(indices):
        mesh = build_plane_mesh(
            traj.pos[pt_idx],
            traj.forward[pt_idx],
            traj.right[pt_idx],
            traj.up[pt_idx],
            scale=scale,
        )
        t_label = f"{traj.t[pt_idx]:.2f}"
        frame_name = f"f{frame_idx}"
        frames.append(
            go.Frame(
                name=frame_name,
                traces=[3],
                data=[
                    go.Mesh3d(
                        x=mesh["x"],
                        y=mesh["y"],
                        z=mesh["z"],
                        i=mesh["i"],
                        j=mesh["j"],
                        k=mesh["k"],
                    )
                ],
            )
        )
        slider_steps.append(
            dict(
                method="animate",
                label=f"t = {t_label} s",
                args=[
                    [frame_name],
                    dict(
                        mode="immediate",
                        frame=dict(duration=40, redraw=True),
                        transition=dict(duration=0),
                    ),
                ],
            )
        )

    fig.frames = frames
    scene_axes, _ = _compute_scene_bounds(geom, pad_extra=scale)

    fig.update_layout(
        title=title,
        scene=scene_axes,
        margin=dict(l=0, r=0, b=60, t=45),
        height=740,
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.05,
                y=0.02,
                xanchor="left",
                yanchor="bottom",
                showactive=False,
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=40, redraw=True),
                                transition=dict(duration=0),
                                fromcurrent=True,
                                mode="immediate",
                            ),
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=False),
                                transition=dict(duration=0),
                                mode="immediate",
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.20,
                y=0.02,
                len=0.75,
                xanchor="left",
                yanchor="bottom",
                currentvalue=dict(prefix="Time: ", visible=True, xanchor="right"),
                steps=slider_steps,
            )
        ],
    )
    return fig
