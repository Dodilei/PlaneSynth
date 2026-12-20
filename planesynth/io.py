"""Session persistence helpers for saving and replaying trajectories, commands, and configs."""

from __future__ import annotations

import csv
from dataclasses import fields
import io
import json
from pathlib import Path

import numpy as np

from .models import AircraftParams, AircraftState, ControlSchedule, _euler_to_quat
from .physics import ned_to_enu, quat_to_dcm, quat_to_euler_deg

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

    params_dict = config.get("params") if isinstance(config.get("params"), dict) else {}
    return {
        "kind": "sim",
        "config": config,
        "params": params,
        "initial_state": init_state,
        "controls": controls,
        "trajectory": traj_rows,
        "capabilities": {
            "has_params": len(params_dict) > 0,
            "has_attitude": True,
            "has_aero": True,
            "has_commands": True,
        },
    }


def _parse_trajectory_csv_text(csv_text: str) -> tuple[dict, bool]:
    """Parse a trajectory CSV string into ENU arrays plus whether attitude was present."""
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) < 3:
        raise ValueError("Trajectory CSV must contain a header and at least 2 data rows.")
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if not reader.fieldnames:
        raise ValueError("Trajectory CSV has no header columns.")
    cols = {c.strip() for c in reader.fieldnames if c is not None}
    rows = [{k.strip(): v.strip() for k, v in r.items() if k is not None} for r in reader]
    if len(rows) < 2:
        raise ValueError("Trajectory CSV must contain at least 2 rows.")
    if "t" not in cols:
        raise ValueError("Trajectory CSV must include a 't' column.")

    has_xyz = {"x", "y", "z"}.issubset(cols)
    has_ned = {"n", "e", "d"}.issubset(cols)
    if not has_xyz and not has_ned:
        raise ValueError("Trajectory CSV must include position columns ('x','y','z' or 'n','e','d').")

    def _col(name: str) -> np.ndarray:
        return np.array([float(r[name]) for r in rows], dtype=float)

    t = _col("t")
    order = np.argsort(t, kind="mergesort")
    t = t[order]

    if has_xyz:
        pos_enu = np.column_stack([_col("x"), _col("y"), _col("z")])[order]
    else:
        pos_ned = np.column_stack([_col("n"), _col("e"), _col("d")])[order]
        pos_enu = np.column_stack([pos_ned[:, 1], pos_ned[:, 0], -pos_ned[:, 2]])

    if {"vx", "vy", "vz"}.issubset(cols):
        vel_enu = np.column_stack([_col("vx"), _col("vy"), _col("vz")])[order]
    elif {"vn", "ve", "vd"}.issubset(cols):
        vel_ned = np.column_stack([_col("vn"), _col("ve"), _col("vd")])[order]
        vel_enu = np.column_stack([vel_ned[:, 1], vel_ned[:, 0], -vel_ned[:, 2]])
    else:
        dt_safe = np.where(np.diff(t) > 1e-9, np.diff(t), 1e-3)
        vel_enu = np.zeros_like(pos_enu)
        vel_enu[1:] = np.diff(pos_enu, axis=0) / dt_safe[:, None]
        vel_enu[0] = vel_enu[1]

    has_attitude = False
    n_pts = len(t)
    quats = np.zeros((n_pts, 4), dtype=float)
    roll_deg = np.zeros(n_pts, dtype=float)
    pitch_deg = np.zeros(n_pts, dtype=float)
    yaw_deg = np.zeros(n_pts, dtype=float)

    if {"qw", "qx", "qy", "qz"}.issubset(cols):
        has_attitude = True
        quats = np.column_stack([_col("qw"), _col("qx"), _col("qy"), _col("qz")])[order]
        quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
        for i in range(n_pts):
            r_deg, p_deg, y_deg = quat_to_euler_deg(quats[i])
            roll_deg[i] = float(r_deg)
            pitch_deg[i] = float(p_deg)
            yaw_deg[i] = float(y_deg) % 360.0
    elif {"roll_deg", "pitch_deg", "yaw_deg"}.issubset(cols):
        has_attitude = True
        roll_deg = _col("roll_deg")[order]
        pitch_deg = _col("pitch_deg")[order]
        yaw_deg = _col("yaw_deg")[order] % 360.0
        for i in range(n_pts):
            quats[i] = _euler_to_quat(
                float(np.deg2rad(roll_deg[i])),
                float(np.deg2rad(pitch_deg[i])),
                float(np.deg2rad(yaw_deg[i])),
            )
    else:
        for i in range(n_pts):
            vx, vy, vz = vel_enu[i]
            vh = float(np.hypot(vx, vy))
            if vh > 1e-3:
                yaw_rad = float(np.arctan2(vx, vy))
                pitch_rad = float(np.arctan2(vz, vh))
            elif i > 0:
                yaw_rad = float(np.deg2rad(yaw_deg[i - 1]))
                pitch_rad = 0.0
            else:
                yaw_rad = float(np.pi / 2.0)
                pitch_rad = 0.0
            yaw_deg[i] = float(np.rad2deg(yaw_rad)) % 360.0
            pitch_deg[i] = float(np.rad2deg(pitch_rad))
            quats[i] = _euler_to_quat(0.0, pitch_rad, yaw_rad)

    return (
        {
            "t": t,
            "pos_enu": pos_enu,
            "vel_enu": vel_enu,
            "quats": quats,
            "roll_deg": roll_deg,
            "pitch_deg": pitch_deg,
            "yaw_deg": yaw_deg,
        },
        has_attitude,
    )


def sample_trajectory_telemetry(traj_data: dict, sim_t: float) -> dict:
    """Interpolate a trajectory-only replay dataset at timestamp sim_t into viewer telemetry."""
    t_arr = traj_data["t"]
    t_clamped = float(np.clip(sim_t, t_arr[0], t_arr[-1]))
    idx = int(np.searchsorted(t_arr, t_clamped, side="right")) - 1
    idx = max(0, min(idx, len(t_arr) - 2))
    t0, t1 = float(t_arr[idx]), float(t_arr[idx + 1])
    u = 0.0 if t1 <= t0 + 1e-12 else float(np.clip((t_clamped - t0) / (t1 - t0), 0.0, 1.0))

    pos = (1.0 - u) * traj_data["pos_enu"][idx] + u * traj_data["pos_enu"][idx + 1]
    vel = (1.0 - u) * traj_data["vel_enu"][idx] + u * traj_data["vel_enu"][idx + 1]

    q0 = traj_data["quats"][idx]
    q1 = traj_data["quats"][idx + 1]
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    q = (1.0 - u) * q0 + u * q1
    q_norm = float(np.linalg.norm(q))
    q = q / q_norm if q_norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])

    rot = quat_to_dcm(q)
    forward = ned_to_enu(rot[:, 0])
    right = ned_to_enu(rot[:, 1])
    up = ned_to_enu(-rot[:, 2])
    r_deg, p_deg, y_deg = quat_to_euler_deg(q)

    return {
        "t": t_clamped,
        "pos": pos.tolist(),
        "vel": vel.tolist(),
        "forward": forward.tolist(),
        "right": right.tolist(),
        "up": up.tolist(),
        "airspeed": float(np.linalg.norm(vel)),
        "altitude": float(pos[2]),
        "roll_deg": float(r_deg),
        "pitch_deg": float(p_deg),
        "yaw_deg": float(y_deg) % 360.0,
        "alpha_deg": 0.0,
        "beta_deg": 0.0,
    }


def load_session_from_files(files: dict[str, str]) -> dict:
    """Load an uploaded external session (full folder or trajectory-only CSV)."""
    norm = {Path(k).name.lower(): v for k, v in files.items() if isinstance(v, str)}
    config: dict = {}
    has_params = False
    if "config.json" in norm:
        parsed_cfg = json.loads(norm["config.json"])
        if isinstance(parsed_cfg, dict):
            config = parsed_cfg
            if isinstance(config.get("params"), dict) and len(config["params"]) > 0:
                has_params = True

    params = _params_from_dict(config.get("params", {})) if has_params else AircraftParams()

    if "commands.csv" in norm and norm["commands.csv"].strip():
        cmd_rows = list(csv.DictReader(io.StringIO(norm["commands.csv"])))
        if not cmd_rows:
            raise ValueError("commands.csv is empty.")
        controls = ControlSchedule(
            t=[float(r["t"]) for r in cmd_rows],
            thrust_pct=[float(r["thrust_pct"]) for r in cmd_rows],
            elevator_pct=[float(r["elevator_pct"]) for r in cmd_rows],
            rudder_pct=[float(r["rudder_pct"]) for r in cmd_rows],
            aileron_pct=[float(r["aileron_pct"]) for r in cmd_rows],
        )
        init_state = _state_from_dict(config.get("initial_state"), params)
        return {
            "kind": "sim",
            "config": config,
            "params": params,
            "initial_state": init_state,
            "controls": controls,
            "capabilities": {
                "has_params": has_params,
                "has_attitude": True,
                "has_aero": True,
                "has_commands": True,
            },
        }

    traj_text = norm.get("trajectory.csv")
    if traj_text is None:
        csv_candidates = [v for k, v in norm.items() if k.endswith(".csv")]
        if csv_candidates:
            traj_text = csv_candidates[0]
    if not traj_text:
        raise ValueError("External session must contain commands.csv or a trajectory CSV file.")

    traj_data, has_attitude = _parse_trajectory_csv_text(traj_text)
    return {
        "kind": "traj",
        "config": config,
        "params": params,
        "traj_data": traj_data,
        "start_t": float(traj_data["t"][0]),
        "end_t": float(traj_data["t"][-1]),
        "capabilities": {
            "has_params": has_params,
            "has_attitude": has_attitude,
            "has_aero": False,
            "has_commands": False,
        },
    }


def load_session_any(source: str | Path) -> dict:
    """Load a session from a folder (full or trajectory-only) or a single trajectory CSV file."""
    p = Path(source)
    if p.is_file():
        return load_session_from_files({p.name: p.read_text(encoding="utf-8")})
    if p.is_dir():
        if (p / "commands.csv").exists() and (p / "config.json").exists():
            return load_session(p)
        files: dict[str, str] = {}
        for fname in ("config.json", "commands.csv", "trajectory.csv"):
            fp = p / fname
            if fp.is_file():
                files[fname] = fp.read_text(encoding="utf-8")
        if not files:
            for fp in sorted(p.glob("*.csv")):
                files[fp.name] = fp.read_text(encoding="utf-8")
                break
        return load_session_from_files(files)
    raise FileNotFoundError(f"Session source not found: {p}")
