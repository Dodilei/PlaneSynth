"""Synthetic IMU (accelerometer + gyroscope) and GPS sensor generation from 6-DOF trajectories."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .io import load_session
from .models import Trajectory

G0 = 9.80665
_ENU_TO_NED_SIGN = np.array([1.0, 1.0, -1.0], dtype=float)


@dataclass
class IMUConfig:
    """Accelerometer and gyroscope hardware and noise model parameters."""

    acc_pos_abf: tuple[float, float, float] = (0.13, 0.055, -0.065)
    alignment_tol_rad: float = float(np.deg2rad(3.0))

    rate_nom_hz: float = 400.0
    odr_accuracy: float = 0.01
    odr_jitter_ratio: float = 0.05

    acc_full_scale: float = 8.0 * G0
    acc_gain_tol: float = 655.0 / 16384.0
    acc_rms_noise: float = 2.5e-3 * G0
    acc_zero_offset_tol: float = 50e-3 * G0
    acc_bias_rw: float = 1e-3
    acc_cxsens_tol: float = 0.01

    gyr_full_scale: float = float(np.deg2rad(500.0))
    gyr_gain_tol: float = 2.0 / 65.6
    gyr_rms_noise: float = 0.00158
    gyr_zero_offset_tol: float = float(np.deg2rad(7.0))
    gyr_bias_rw: float = 1e-3
    gyr_cxsens_tol: float = 0.02
    gyr_gsens: float = float(np.deg2rad(0.1) / G0)


@dataclass
class GPSConfig:
    """GPS receiver lever-arm, noise, Gauss-Markov drift, latency, and dynamic-limit parameters."""

    pos_abf: tuple[float, float, float] = (0.15, 0.05, -0.07)
    rate_hz: float = 1.0
    typical_latency_s: float = 0.075
    latency_tol_s: float = 0.050

    horiz_pos_std: float = 2.12
    vert_pos_std: float = 1.7 * 2.12
    vel_std: float = 0.1
    drift_var_fraction: float = 0.85
    drift_tau_s: float = 60.0

    max_accel_g: float = 4.0
    lock_loss_hold_s: float = 1.0
    output_frame: Literal["ned", "enu"] = "ned"


@dataclass
class SensorSuiteConfig:
    """Top-level configuration for synthetic sensor generation."""

    imu: IMUConfig = field(default_factory=IMUConfig)
    gps: GPSConfig = field(default_factory=GPSConfig)
    gravity: float | None = None
    savgol_window: int = 9
    savgol_polyorder: int = 3
    seed: int | None = None


@dataclass
class SensorRealization:
    """Ground-truth calibration errors drawn for a single synthetic sensor run."""

    seed: int | None
    gravity: float
    gps_frame: str
    imu_rate_hz: float
    alignment_error_rad: list[float]
    acc_gain_error: list[float]
    acc_zero_offset: list[float]
    acc_cxsens_error: list[list[float]]
    acc_distortion: list[list[float]]
    gyr_gain_error: list[float]
    gyr_zero_offset: list[float]
    gyr_cxsens_error: list[list[float]]
    gyr_distortion: list[list[float]]
    gyr_gsens_matrix: list[list[float]]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SensorDataset:
    """Generated IMU (ABF) and GPS (NED or ENU) measurements plus realization metadata."""

    imu_t: np.ndarray
    acc_abf: np.ndarray
    gyr_abf: np.ndarray
    gps_t: np.ndarray
    gps_valid_t: np.ndarray
    gps_pos: np.ndarray
    gps_vel: np.ndarray
    gps_locked: np.ndarray
    realization: SensorRealization

    @property
    def gps_columns(self) -> tuple[str, ...]:
        if self.realization.gps_frame == "enu":
            return ("x", "y", "z", "vx", "vy", "vz")
        return ("n", "e", "d", "vn", "ve", "vd")

    def to_merged_rows(self) -> list[dict[str, str | float]]:
        """Build time-sorted merged IMU+GPS rows ready for CSV export."""
        p_cols = self.gps_columns
        rows: list[tuple[float, dict[str, str | float]]] = []

        for i in range(len(self.imu_t)):
            ts = round(float(self.imu_t[i]), 8)
            rows.append(
                (
                    ts,
                    {
                        "timestamp": ts,
                        "sensor": "imu",
                        "ax": round(float(self.acc_abf[i, 0]), 8),
                        "ay": round(float(self.acc_abf[i, 1]), 8),
                        "az": round(float(self.acc_abf[i, 2]), 8),
                        "wx": round(float(self.gyr_abf[i, 0]), 8),
                        "wy": round(float(self.gyr_abf[i, 1]), 8),
                        "wz": round(float(self.gyr_abf[i, 2]), 8),
                    },
                )
            )

        for i in range(len(self.gps_t)):
            ts = round(float(self.gps_t[i]), 5)
            row: dict[str, str | float] = {"timestamp": ts, "sensor": "gps"}
            if self.gps_locked[i]:
                for d in range(3):
                    row[p_cols[d]] = round(float(self.gps_pos[i, d]), 5)
                    row[p_cols[d + 3]] = round(float(self.gps_vel[i, d]), 5)
            else:
                for col in p_cols:
                    row[col] = ""
            rows.append((ts, row))

        rows.sort(key=lambda item: item[0])
        return [r for _, r in rows]


def canonicalize_quaternions(quats: np.ndarray) -> np.ndarray:
    """Return unit-normalized quaternions [qw, qx, qy, qz] with continuous hemisphere sign."""
    q = np.asarray(quats, dtype=float).copy()
    if q.ndim != 2 or q.shape[1] != 4 or len(q) == 0:
        raise ValueError("quats must have shape (N, 4).")
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Zero-norm quaternion encountered.")
    q /= norms
    if len(q) > 1:
        dots = np.sum(q[1:] * q[:-1], axis=1)
        flips = np.cumsum(np.concatenate(([0], dots < 0.0))) % 2
        q[flips == 1] *= -1.0
    return q


def rotate_vector_by_quat(quat: np.ndarray, vec: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Rotate 3-vector(s) by unit quaternion(s) [qw, qx, qy, qz] without mutating inputs."""
    q = np.asarray(quat, dtype=float)
    v = np.asarray(vec, dtype=float)
    qw = q[..., 0:1]
    qu = -q[..., 1:] if inverse else q[..., 1:]
    uxv = np.cross(qu, v)
    return v + 2.0 * qw * uxv + 2.0 * np.cross(qu, uxv)


def quat_angular_rate(quat: np.ndarray, dquat: np.ndarray) -> np.ndarray:
    """Compute 2 * vec(q* ⊗ dq) in ABF (gives omega for dq=q_dot and alpha for dq=q_ddot)."""
    w1, u1 = quat[..., 0:1], quat[..., 1:]
    w2, u2 = dquat[..., 0:1], dquat[..., 1:]
    return 2.0 * (w1 * u2 - w2 * u1 - np.cross(u1, u2))


def _enu_to_ned_array(arr_enu: np.ndarray) -> np.ndarray:
    return arr_enu[:, [1, 0, 2]] * _ENU_TO_NED_SIGN[None, :]


def _ned_to_enu_array(arr_ned: np.ndarray) -> np.ndarray:
    return arr_ned[:, [1, 0, 2]] * _ENU_TO_NED_SIGN[None, :]


def _quats_from_trajectory(traj: Trajectory) -> np.ndarray:
    """Derive body-to-NED quaternions [qw, qx, qy, qz] from Trajectory ENU basis vectors."""
    fwd_ned = _enu_to_ned_array(traj.forward)
    right_ned = _enu_to_ned_array(traj.right)
    down_ned = -_enu_to_ned_array(traj.up)
    dcms = np.stack([fwd_ned, right_ned, down_ned], axis=-1)
    q_xyzw = Rotation.from_matrix(dcms).as_quat()
    return canonicalize_quaternions(q_xyzw[:, [3, 0, 1, 2]])


def _extract_trajectory_arrays(
    source: Trajectory | dict | str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float | None]:
    """Extract (t, pos_enu, vel_enu, quat_ned, session_gravity) from any supported source."""
    if isinstance(source, Trajectory):
        return (
            np.asarray(source.t, dtype=float),
            np.asarray(source.pos, dtype=float),
            np.asarray(source.vel, dtype=float),
            _quats_from_trajectory(source),
            None,
        )

    session_g: float | None = None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            loaded = load_session(path)
            rows = loaded["trajectory"]
            session_g = float(loaded["params"].g)
        else:
            with path.open("r", newline="", encoding="utf-8") as f:
                rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
            cfg_path = path.parent / "config.json"
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if "g" in cfg.get("params", {}):
                        session_g = float(cfg["params"]["g"])
                except Exception:
                    pass
    elif isinstance(source, dict):
        rows = source.get("trajectory", [])
        params = source.get("params")
        if params is not None and hasattr(params, "g"):
            session_g = float(params.g)
    else:
        raise TypeError(f"Unsupported trajectory source type: {type(source).__name__}")

    if len(rows) < 2:
        raise ValueError("Trajectory must contain at least 2 samples.")

    t = np.array([r["t"] for r in rows], dtype=float)
    pos_enu = np.array([[r["x"], r["y"], r["z"]] for r in rows], dtype=float)
    vel_enu = np.array([[r["vx"], r["vy"], r["vz"]] for r in rows], dtype=float)
    quat = np.array([[r["qw"], r["qx"], r["qy"], r["qz"]] for r in rows], dtype=float)
    return t, pos_enu, vel_enu, quat, session_g


def _differentiate(values: np.ndarray, t: np.ndarray, dt_med: float, window: int, poly: int, deriv: int) -> np.ndarray:
    """Differentiate a (N, D) array using symmetric Savitzky-Golay with safe short-array fallback."""
    n = len(t)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w >= poly + 2 and w >= 3:
        return signal.savgol_filter(
            values,
            axis=0,
            deriv=deriv,
            mode="interp",
            delta=dt_med,
            window_length=w,
            polyorder=poly,
        )
    if deriv == 1:
        return np.gradient(values, t, axis=0)
    first = np.gradient(values, t, axis=0)
    return np.gradient(first, t, axis=0)


def compute_ideal_kinematics(
    t: np.ndarray,
    pos_enu: np.ndarray,
    vel_enu: np.ndarray,
    quat_ned: np.ndarray,
    config: SensorSuiteConfig,
    gravity: float,
) -> dict[str, np.ndarray]:
    """Compute ideal (noise-free) IMU specific force, angular rate, and GPS kinematics."""
    t_arr = np.asarray(t, dtype=float)
    dt_arr = np.diff(t_arr)
    if len(t_arr) < 2 or np.any(dt_arr <= 0.0):
        raise ValueError("Trajectory timestamps must be strictly increasing with at least 2 samples.")
    dt_med = float(np.median(dt_arr))

    pos_ned = _enu_to_ned_array(np.asarray(pos_enu, dtype=float))
    vel_ned = _enu_to_ned_array(np.asarray(vel_enu, dtype=float))
    quat = canonicalize_quaternions(quat_ned)

    win = max(3, int(config.savgol_window) | 1)
    poly = min(int(config.savgol_polyorder), win - 1)

    acc_ned = _differentiate(vel_ned, t_arr, dt_med, win, poly, deriv=1)
    dquat = _differentiate(quat, t_arr, dt_med, win, poly, deriv=1)
    ddquat = _differentiate(quat, t_arr, dt_med, win, poly, deriv=2)

    omega_abf = quat_angular_rate(quat, dquat)
    alpha_abf = quat_angular_rate(quat, ddquat)

    gps_lever = np.asarray(config.gps.pos_abf, dtype=float)
    acc_lever = np.asarray(config.imu.acc_pos_abf, dtype=float)

    gps_dv_abf = np.cross(omega_abf, gps_lever)
    gps_da_abf = np.cross(alpha_abf, gps_lever) + np.cross(omega_abf, gps_dv_abf)
    acc_da_abf = np.cross(alpha_abf, acc_lever) + np.cross(
        omega_abf, np.cross(omega_abf, acc_lever)
    )

    acc_acc_ned = acc_ned + rotate_vector_by_quat(quat, acc_da_abf)
    gps_acc_ned = acc_ned + rotate_vector_by_quat(quat, gps_da_abf)
    gps_pos_ned = pos_ned + rotate_vector_by_quat(quat, gps_lever)
    gps_vel_ned = vel_ned + rotate_vector_by_quat(quat, gps_dv_abf)

    g_ned = np.array([[0.0, 0.0, float(gravity)]], dtype=float)
    acc_f_abf = rotate_vector_by_quat(quat, acc_acc_ned - g_ned, inverse=True)

    return {
        "t": t_arr,
        "acc_f_abf": acc_f_abf,
        "gyr_w_abf": omega_abf,
        "gps_pos_ned": gps_pos_ned,
        "gps_vel_ned": gps_vel_ned,
        "gps_acc_ned": gps_acc_ned,
    }


def generate_sensor_data(
    source: Trajectory | dict | str | Path,
    config: SensorSuiteConfig | None = None,
) -> SensorDataset:
    """Generate realistic synthetic IMU and GPS sensor streams from a trajectory or session."""
    cfg = config or SensorSuiteConfig()
    rng = np.random.default_rng(cfg.seed)

    t, pos_enu, vel_enu, quat_ned, session_g = _extract_trajectory_arrays(source)
    gravity = float(cfg.gravity if cfg.gravity is not None else (session_g if session_g is not None else 9.81))

    kin = compute_ideal_kinematics(t, pos_enu, vel_enu, quat_ned, cfg, gravity)
    t0, t1 = float(t[0]), float(t[-1])

    imu = cfg.imu
    gps = cfg.gps

    # Draw per-run static calibration errors
    acc_gain_error = rng.normal(0.0, imu.acc_gain_tol / 3.0, (3,)) if imu.acc_gain_tol > 0 else np.zeros(3)
    gyr_gain_error = rng.normal(0.0, imu.gyr_gain_tol / 3.0, (3,)) if imu.gyr_gain_tol > 0 else np.zeros(3)

    acc_zero_offset = (
        rng.uniform(-imu.acc_zero_offset_tol, imu.acc_zero_offset_tol, (3,))
        if imu.acc_zero_offset_tol > 0
        else np.zeros(3)
    )
    gyr_zero_offset = (
        rng.normal(0.0, imu.gyr_zero_offset_tol / 3.0, (3,))
        if imu.gyr_zero_offset_tol > 0
        else np.zeros(3)
    )

    acc_cxsens = rng.normal(0.0, imu.acc_cxsens_tol / 3.0, (3, 3)) if imu.acc_cxsens_tol > 0 else np.zeros((3, 3))
    np.fill_diagonal(acc_cxsens, 0.0)
    gyr_cxsens = rng.normal(0.0, imu.gyr_cxsens_tol / 3.0, (3, 3)) if imu.gyr_cxsens_tol > 0 else np.zeros((3, 3))
    np.fill_diagonal(gyr_cxsens, 0.0)

    alignment_err = (
        rng.uniform(-imu.alignment_tol_rad, imu.alignment_tol_rad, (3,))
        if imu.alignment_tol_rad > 0
        else np.zeros(3)
    )
    alignment_mat = Rotation.from_euler("xyz", alignment_err).as_matrix()

    gyr_gsens_mat = rng.normal(0.0, imu.gyr_gsens / 3.0, (3, 3)) if imu.gyr_gsens > 0 else np.zeros((3, 3))

    acc_dist = (np.eye(3) + np.diag(acc_gain_error) + acc_cxsens) @ alignment_mat
    gyr_dist = (np.eye(3) + np.diag(gyr_gain_error) + gyr_cxsens) @ alignment_mat

    acc_f_dist = kin["acc_f_abf"] @ acc_dist.T
    gyr_w_dist = (kin["gyr_w_abf"] @ gyr_dist.T) + (
        (kin["acc_f_abf"] @ alignment_mat.T) @ gyr_gsens_mat.T
    )

    # Resample IMU with clock ODR error and readout jitter
    odr_tol = (1.0 - imu.odr_jitter_ratio) * imu.odr_accuracy
    odr_jitter = imu.odr_jitter_ratio * imu.odr_accuracy
    imu_rate = float(imu.rate_nom_hz * (1.0 + (rng.normal(0.0, odr_tol / 3.0) if odr_tol > 0 else 0.0)))

    imu_t_const = np.arange(t0, t1, 1.0 / imu_rate)
    if len(imu_t_const) == 0:
        imu_t_const = np.array([t0], dtype=float)
    imu_jitter = (
        (1.0 / imu_rate) * rng.uniform(0.0, 2.0 * odr_jitter, imu_t_const.shape)
        if odr_jitter > 0
        else np.zeros_like(imu_t_const)
    )
    imu_t = np.clip(imu_t_const + imu_jitter, t0, t1)

    acc_resamp = PchipInterpolator(t, acc_f_dist)(imu_t)
    gyr_resamp = PchipInterpolator(t, gyr_w_dist)(imu_t)

    acc_wb, acc_wn = rng.normal(0.0, 1.0, (2, imu_t.size, 3))
    acc_rw = np.cumsum(imu.acc_bias_rw * acc_wb / np.sqrt(imu_rate), axis=0)
    acc_noisy = acc_resamp + acc_rw + imu.acc_rms_noise * acc_wn + acc_zero_offset[None, :]
    acc_noisy = np.clip(acc_noisy, -imu.acc_full_scale, imu.acc_full_scale)

    gyr_wb, gyr_wn = rng.normal(0.0, 1.0, (2, imu_t.size, 3))
    gyr_rw = np.cumsum(imu.gyr_bias_rw * gyr_wb / np.sqrt(imu_rate), axis=0)
    gyr_noisy = gyr_resamp + gyr_rw + imu.gyr_rms_noise * gyr_wn + gyr_zero_offset[None, :]
    gyr_noisy = np.clip(gyr_noisy, -imu.gyr_full_scale, imu.gyr_full_scale)

    # Resample GPS and check peak acceleration across each epoch window
    gps_valid_t = np.arange(t0, t1, 1.0 / gps.rate_hz)
    if len(gps_valid_t) == 0:
        gps_valid_t = np.array([t0], dtype=float)

    gps_pos_resamp = PchipInterpolator(t, kin["gps_pos_ned"])(gps_valid_t)
    gps_vel_resamp = PchipInterpolator(t, kin["gps_vel_ned"])(gps_valid_t)

    gps_acc_norm = np.linalg.norm(kin["gps_acc_ned"], axis=1)
    max_accel = gps.max_accel_g * G0
    over_g = np.zeros(gps_valid_t.size, dtype=bool)
    epoch_dt = 1.0 / gps.rate_hz
    for i, t_gps in enumerate(gps_valid_t):
        in_win = (t > t_gps - epoch_dt) & (t <= t_gps)
        if np.any(in_win):
            over_g[i] = float(np.max(gps_acc_norm[in_win])) > max_accel
    hold_steps = max(0, int(np.ceil(gps.lock_loss_hold_s * gps.rate_hz)))
    lock_loss = over_g.copy()
    for shift in range(1, hold_steps + 1):
        if shift < lock_loss.size:
            lock_loss[shift:] |= over_g[:-shift]
    gps_locked = ~lock_loss

    gps_p_std = np.array([gps.horiz_pos_std, gps.horiz_pos_std, gps.vert_pos_std], dtype=float)
    var_split = np.array([gps.drift_var_fraction, 1.0 - gps.drift_var_fraction], dtype=float)
    sigma_df, sigma_wn = np.sqrt(var_split[:, None] * (gps_p_std[None, :] ** 2))

    gps_wd, gps_wn, gps_wnv = rng.normal(0.0, 1.0, (3, gps_valid_t.size, 3))
    alpha = float(np.exp(-1.0 / (gps.drift_tau_s * gps.rate_hz)))
    beta = sigma_df * np.sqrt(max(0.0, 1.0 - alpha * alpha))
    gps_drift = signal.lfilter([1.0], [1.0, -alpha], beta * gps_wd, axis=0)
    gps_drift += (sigma_df * gps_wd[0] - gps_drift[0]) * (
        alpha ** np.arange(gps_valid_t.size)
    )[:, None]

    gps_pos_ned_noisy = gps_pos_resamp + gps_drift + sigma_wn * gps_wn
    gps_vel_ned_noisy = gps_vel_resamp + gps.vel_std * gps_wnv

    gps_pos_ned_noisy[lock_loss] = np.nan
    gps_vel_ned_noisy[lock_loss] = np.nan

    gps_delay = gps.typical_latency_s + (
        rng.uniform(-gps.latency_tol_s, gps.latency_tol_s, gps_valid_t.size)
        if gps.latency_tol_s > 0
        else np.zeros(gps_valid_t.size)
    )
    gps_t = gps_valid_t + gps_delay

    if gps.output_frame == "enu":
        gps_pos_out = _ned_to_enu_array(gps_pos_ned_noisy)
        gps_vel_out = _ned_to_enu_array(gps_vel_ned_noisy)
    else:
        gps_pos_out = gps_pos_ned_noisy
        gps_vel_out = gps_vel_ned_noisy

    realization = SensorRealization(
        seed=cfg.seed,
        gravity=gravity,
        gps_frame=gps.output_frame,
        imu_rate_hz=imu_rate,
        alignment_error_rad=alignment_err.tolist(),
        acc_gain_error=acc_gain_error.tolist(),
        acc_zero_offset=acc_zero_offset.tolist(),
        acc_cxsens_error=acc_cxsens.tolist(),
        acc_distortion=acc_dist.tolist(),
        gyr_gain_error=gyr_gain_error.tolist(),
        gyr_zero_offset=gyr_zero_offset.tolist(),
        gyr_cxsens_error=gyr_cxsens.tolist(),
        gyr_distortion=gyr_dist.tolist(),
        gyr_gsens_matrix=gyr_gsens_mat.tolist(),
    )

    return SensorDataset(
        imu_t=imu_t,
        acc_abf=acc_noisy,
        gyr_abf=gyr_noisy,
        gps_t=gps_t,
        gps_valid_t=gps_valid_t,
        gps_pos=gps_pos_out,
        gps_vel=gps_vel_out,
        gps_locked=gps_locked,
        realization=realization,
    )


def save_sensor_data(
    dataset: SensorDataset,
    output_path: str | Path,
    meta_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Save merged time-ordered sensor CSV and realization JSON sidecar."""
    csv_path = Path(output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(meta_path) if meta_path is not None else csv_path.with_name("sensor_meta.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["timestamp", "sensor", *dataset.gps_columns, "ax", "ay", "az", "wx", "wy", "wz"]
    rows = dataset.to_merged_rows()
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(json.dumps(dataset.realization.to_dict(), indent=2), encoding="utf-8")
    return csv_path, json_path
