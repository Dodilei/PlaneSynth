"""Session persistence helpers for saving and replaying trajectories, commands, and configs."""

from __future__ import annotations

import csv
from dataclasses import fields
import json
from pathlib import Path

import numpy as np

from .models import AircraftParams, AircraftState, ControlSchedule

TRAJECTORY_FIELDS = [
    "t",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
    "qw",
    "qx",
    "qy",
    "qz",
]

COMMAND_FIELDS = [
    "t",
    "thrust_pct",
    "elevator_pct",
    "aileron_pct",
    "rudder_pct",
]

_DEG_TO_RAD_KEYS = {
    "max_elevator_deg": "max_elevator_rad",
    "max_aileron_deg": "max_aileron_rad",
    "max_rudder_deg": "max_rudder_rad",
    "alpha_stall_deg": "alpha_stall_rad",
    "wing_incidence_deg": "wing_incidence_rad",
}


def _params_from_dict(data: dict) -> AircraftParams:
    valid_fields = {f.name for f in fields(AircraftParams)}
    kwargs: dict[str, float] = {}
    for key, raw_val in data.items():
        try:
            num = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(num):
            continue
        if key in _DEG_TO_RAD_KEYS:
            kwargs[_DEG_TO_RAD_KEYS[key]] = float(np.deg2rad(num))
        elif key in valid_fields:
            kwargs[key] = num
    return AircraftParams(**kwargs)


def _state_from_dict(data: dict | None, params: AircraftParams) -> AircraftState:
    if isinstance(data, dict) and all(k in data for k in ("pos_ned", "vel_body", "quat", "omega")):
        return AircraftState(
            t=0.0,
            pos_ned=np.asarray(data["pos_ned"], dtype=float),
            vel_body=np.asarray(data["vel_body"], dtype=float),
            quat=np.asarray(data["quat"], dtype=float),
            omega=np.asarray(data["omega"], dtype=float),
        )
    return AircraftState.parked_on_ground(pitch_deg=float(np.rad2deg(params.wing_incidence_rad)))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, 0.0) for k in fieldnames})


def save_session(
    session_dir: str | Path,
    trajectory_rows: list[dict],
    command_rows: list[dict],
    config: dict,
) -> Path:
    """Save trajectory.csv, commands.csv, and config.json into session_dir."""
    out_dir = Path(session_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "trajectory.csv", TRAJECTORY_FIELDS, trajectory_rows)
    _write_csv(out_dir / "commands.csv", COMMAND_FIELDS, command_rows)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out_dir


def load_session(session_dir: str | Path) -> dict:
    """Load config.json, commands.csv, and trajectory.csv from session_dir."""
    in_dir = Path(session_dir)
    config = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
    params = _params_from_dict(config.get("params", {}))
    init_state = _state_from_dict(config.get("initial_state"), params)

    with (in_dir / "commands.csv").open("r", newline="", encoding="utf-8") as f:
        cmd_rows = list(csv.DictReader(f))
    if not cmd_rows:
        raise ValueError("commands.csv is empty.")
    controls = ControlSchedule(
        t=[float(r["t"]) for r in cmd_rows],
        thrust_pct=[float(r["thrust_pct"]) for r in cmd_rows],
        elevator_pct=[float(r["elevator_pct"]) for r in cmd_rows],
        rudder_pct=[float(r["rudder_pct"]) for r in cmd_rows],
        aileron_pct=[float(r["aileron_pct"]) for r in cmd_rows],
    )

    traj_rows: list[dict[str, float]] = []
    traj_path = in_dir / "trajectory.csv"
    if traj_path.exists():
        with traj_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                traj_rows.append({k: float(v) for k, v in row.items()})

    return {
        "config": config,
        "params": params,
        "initial_state": init_state,
        "controls": controls,
        "trajectory": traj_rows,
    }
