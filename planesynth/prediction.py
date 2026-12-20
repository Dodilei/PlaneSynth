"""Trajectory prediction loading, frame normalization, serialization, and error metrics."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path

import numpy as np

from .models import _euler_to_quat
from .physics import ned_to_enu, quat_to_dcm

_T_NED_TO_ENU = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)


@dataclass
class TrajectoryPrediction:
    """Time-series trajectory prediction in ENU with 3x3 position covariance."""

    t: np.ndarray
    pos_enu: np.ndarray
    cov_enu: np.ndarray
    vel_enu: np.ndarray | None = None
    quat_ned: np.ndarray | None = None
    source_frame: str = "enu"
    source_path: str = ""


def _ensure_spd(cov: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Symmetrize and clamp eigenvalues of (M, 3, 3) covariance matrices to >= eps."""
    sym = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eps)
    return np.einsum("...ik,...k,...jk->...ij", eigvecs, eigvals, eigvecs)


def _cov_from_flat6(c00: np.ndarray, c11: np.ndarray, c22: np.ndarray, c01: np.ndarray, c02: np.ndarray, c12: np.ndarray) -> np.ndarray:
    cov = np.zeros((len(c00), 3, 3), dtype=float)
    cov[:, 0, 0] = c00
    cov[:, 1, 1] = c11
    cov[:, 2, 2] = c22
    cov[:, 0, 1] = cov[:, 1, 0] = c01
    cov[:, 0, 2] = cov[:, 2, 0] = c02
    cov[:, 1, 2] = cov[:, 2, 1] = c12
    return cov


def _cov_from_std(std: np.ndarray) -> np.ndarray:
    var = np.square(np.maximum(std, 0.0))
    cov = np.zeros((len(var), 3, 3), dtype=float)
    cov[:, 0, 0] = var[:, 0]
    cov[:, 1, 1] = var[:, 1]
    cov[:, 2, 2] = var[:, 2]
    return cov


def _transform_ned_to_enu(
    pos: np.ndarray,
    cov: np.ndarray,
    vel: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    pos_enu = pos @ _T_NED_TO_ENU.T
    cov_enu = np.einsum("ab,nbc,dc->nad", _T_NED_TO_ENU, cov, _T_NED_TO_ENU)
    vel_enu = vel @ _T_NED_TO_ENU.T if vel is not None else None
    return pos_enu, cov_enu, vel_enu


def _parse_csv_prediction(raw_text: str, source_path: str, frame_override: str | None) -> TrajectoryPrediction:
    raw_lines = raw_text.splitlines()
    detected_frame: str | None = None
    data_lines: list[str] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            lower = stripped.lstrip("#").strip().lower()
            if lower.startswith("frame"):
                parts = lower.replace("=", ":").split(":", 1)
                if len(parts) == 2 and parts[1].strip() in ("ned", "enu"):
                    detected_frame = parts[1].strip()
            continue
        data_lines.append(line)

    if len(data_lines) < 3:
        raise ValueError("Prediction CSV must contain a header and at least 2 data rows.")

    reader = csv.DictReader(io.StringIO("\n".join(data_lines)))
    if not reader.fieldnames:
        raise ValueError("Prediction CSV has no header columns.")
    cols = {c.strip() for c in reader.fieldnames if c is not None}
    rows = [{k.strip(): v.strip() for k, v in r.items() if k is not None} for r in reader]
    if len(rows) < 2:
        raise ValueError("Prediction CSV must contain at least 2 rows.")

    if "t" not in cols:
        raise ValueError("Prediction CSV must include a 't' column.")

    has_ned_pos = {"n", "e", "d"}.issubset(cols)
    has_xyz_pos = {"x", "y", "z"}.issubset(cols)
    if not has_ned_pos and not has_xyz_pos:
        raise ValueError("Prediction CSV must include position columns ('x','y','z' or 'n','e','d').")

    col_frame = None
    if "frame" in cols and rows[0].get("frame", "").lower() in ("ned", "enu"):
        col_frame = rows[0]["frame"].lower()

    if frame_override is not None:
        src_frame = frame_override.lower()
    elif detected_frame is not None:
        src_frame = detected_frame
    elif col_frame is not None:
        src_frame = col_frame
    else:
        src_frame = "ned" if has_ned_pos else "enu"

    if src_frame not in ("enu", "ned"):
        raise ValueError(f"Unsupported coordinate frame: {src_frame!r}")

    def _col(name: str) -> np.ndarray:
        return np.array([float(r[name]) for r in rows], dtype=float)

    t = _col("t")
    pos_keys = ("n", "e", "d") if has_ned_pos else ("x", "y", "z")
    pos = np.column_stack([_col(k) for k in pos_keys])

    if {"cov_nn", "cov_ee", "cov_dd", "cov_ne", "cov_nd", "cov_ed"}.issubset(cols):
        cov = _cov_from_flat6(
            _col("cov_nn"), _col("cov_ee"), _col("cov_dd"),
            _col("cov_ne"), _col("cov_nd"), _col("cov_ed"),
        )
    elif {"cov_xx", "cov_yy", "cov_zz", "cov_xy", "cov_xz", "cov_yz"}.issubset(cols):
        cov = _cov_from_flat6(
            _col("cov_xx"), _col("cov_yy"), _col("cov_zz"),
            _col("cov_xy"), _col("cov_xz"), _col("cov_yz"),
        )
    elif {"std_n", "std_e", "std_d"}.issubset(cols):
        cov = _cov_from_std(np.column_stack([_col("std_n"), _col("std_e"), _col("std_d")]))
    elif {"std_x", "std_y", "std_z"}.issubset(cols):
        cov = _cov_from_std(np.column_stack([_col("std_x"), _col("std_y"), _col("std_z")]))
    else:
        raise ValueError(
            "Prediction CSV must include uncertainty columns: either full covariance "
            "('cov_xx..cov_yz' or 'cov_nn..cov_ed') or diagonal std ('std_x..std_z' or 'std_n..std_d')."
        )

    vel: np.ndarray | None = None
    if {"vn", "ve", "vd"}.issubset(cols):
        vel = np.column_stack([_col("vn"), _col("ve"), _col("vd")])
    elif {"vx", "vy", "vz"}.issubset(cols):
        vel = np.column_stack([_col("vx"), _col("vy"), _col("vz")])

    quat: np.ndarray | None = None
    if {"qw", "qx", "qy", "qz"}.issubset(cols):
        quat = np.column_stack([_col("qw"), _col("qx"), _col("qy"), _col("qz")])
        quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
    elif {"roll_deg", "pitch_deg", "yaw_deg"}.issubset(cols):
        r_rad = np.deg2rad(_col("roll_deg"))
        p_rad = np.deg2rad(_col("pitch_deg"))
        y_rad = np.deg2rad(_col("yaw_deg"))
        quat = np.array([_euler_to_quat(r, p, y) for r, p, y in zip(r_rad, p_rad, y_rad)], dtype=float)

    return _finalize_prediction(t, pos, cov, vel, quat, src_frame, source_path)


def _parse_json_prediction(raw_text: str, source_path: str, frame_override: str | None) -> TrajectoryPrediction:
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Prediction JSON root must be an object.")
    src_frame = (frame_override or str(data.get("frame", "enu"))).lower()
    if src_frame not in ("enu", "ned"):
        raise ValueError(f"Unsupported coordinate frame: {src_frame!r}")

    t = np.asarray(data["t"], dtype=float)
    pos = np.asarray(data["pos"], dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3 or len(t) != len(pos) or len(t) < 2:
        raise ValueError("Prediction JSON must have matching 't' and (N, 3) 'pos' with N >= 2.")

    if "cov" in data and data["cov"] is not None:
        cov = np.asarray(data["cov"], dtype=float)
        if cov.shape != (len(t), 3, 3):
            raise ValueError("Prediction JSON 'cov' must have shape (N, 3, 3).")
    elif "std" in data and data["std"] is not None:
        std = np.asarray(data["std"], dtype=float)
        if std.shape != (len(t), 3):
            raise ValueError("Prediction JSON 'std' must have shape (N, 3).")
        cov = _cov_from_std(std)
    else:
        raise ValueError("Prediction JSON must contain 'cov' or 'std'.")

    vel = np.asarray(data["vel"], dtype=float) if data.get("vel") is not None else None
    quat = np.asarray(data["quat"], dtype=float) if data.get("quat") is not None else None
    if quat is not None:
        quat = quat / np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)

    return _finalize_prediction(t, pos, cov, vel, quat, src_frame, source_path)


def _finalize_prediction(
    t: np.ndarray,
    pos: np.ndarray,
    cov: np.ndarray,
    vel: np.ndarray | None,
    quat: np.ndarray | None,
    src_frame: str,
    source_path: str,
) -> TrajectoryPrediction:
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(pos)) and np.all(np.isfinite(cov))):
        raise ValueError("Prediction file contains non-finite values.")

    order = np.argsort(t, kind="mergesort")
    t = t[order]
    pos = pos[order]
    cov = cov[order]
    if vel is not None:
        vel = vel[order]
    if quat is not None:
        quat = quat[order]

    if src_frame == "ned":
        pos_enu, cov_enu, vel_enu = _transform_ned_to_enu(pos, cov, vel)
    else:
        pos_enu, cov_enu, vel_enu = pos, cov, vel

    cov_enu = _ensure_spd(cov_enu)
    return TrajectoryPrediction(
        t=t,
        pos_enu=pos_enu,
        cov_enu=cov_enu,
        vel_enu=vel_enu,
        quat_ned=quat,
        source_frame=src_frame,
        source_path=source_path,
    )


def load_trajectory_prediction_from_text(
    content: str,
    filename: str = "prediction.csv",
    frame: str | None = None,
) -> TrajectoryPrediction:
    """Parse a trajectory prediction CSV or JSON string and normalize into ENU."""
    if Path(filename).suffix.lower() == ".json":
        return _parse_json_prediction(content, filename, frame)
    return _parse_csv_prediction(content, filename, frame)


def load_trajectory_prediction(
    path: str | Path,
    frame: str | None = None,
) -> TrajectoryPrediction:
    """Load a trajectory prediction CSV or JSON file and normalize into ENU."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Prediction file not found: {p}")
    raw_text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return _parse_json_prediction(raw_text, str(p), frame)
    return _parse_csv_prediction(raw_text, str(p), frame)


def prediction_to_payload(pred: TrajectoryPrediction, max_points: int = 4000) -> dict:
    """Serialize TrajectoryPrediction into a compact JSON payload for the realtime viewer."""
    n = len(pred.t)
    if n > max_points:
        idx = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))
    else:
        idx = np.arange(n)

    t_sub = pred.t[idx]
    pos_sub = pred.pos_enu[idx]
    cov_sub = pred.cov_enu[idx]
    cov6 = np.column_stack(
        [
            cov_sub[:, 0, 0],
            cov_sub[:, 1, 1],
            cov_sub[:, 2, 2],
            cov_sub[:, 0, 1],
            cov_sub[:, 0, 2],
            cov_sub[:, 1, 2],
        ]
    )

    payload: dict = {
        "frame": pred.source_frame,
        "t": np.round(t_sub, 6).tolist(),
        "pos": np.round(pos_sub, 4).tolist(),
        "cov": np.round(cov6, 6).tolist(),
        "has_vel": pred.vel_enu is not None,
        "has_attitude": pred.quat_ned is not None,
    }
    if pred.vel_enu is not None:
        payload["vel"] = np.round(pred.vel_enu[idx], 4).tolist()
    if pred.quat_ned is not None:
        axes: list[list[list[float]]] = []
        for q in pred.quat_ned[idx]:
            rot = quat_to_dcm(q)
            fwd = np.round(ned_to_enu(rot[:, 0]), 5).tolist()
            right = np.round(ned_to_enu(rot[:, 1]), 5).tolist()
            up = np.round(ned_to_enu(-rot[:, 2]), 5).tolist()
            axes.append([fwd, right, up])
        payload["axes"] = axes
    return payload


def evaluate_prediction_metrics(
    true_t: np.ndarray,
    true_pos_enu: np.ndarray,
    pred: TrajectoryPrediction,
) -> dict[str, float]:
    """Compute position RMSE, max error, mean NEES, and sigma containment over overlapping times."""
    t_ref = np.asarray(true_t, dtype=float)
    p_ref = np.asarray(true_pos_enu, dtype=float)
    mask = (t_ref >= pred.t[0]) & (t_ref <= pred.t[-1])
    if not np.any(mask):
        return {
            "samples": 0.0,
            "rmse_3d": float("nan"),
            "rmse_horiz": float("nan"),
            "rmse_vert": float("nan"),
            "max_err_3d": float("nan"),
            "mean_nees": float("nan"),
            "pct_within_1sigma": float("nan"),
            "pct_within_2sigma": float("nan"),
            "pct_within_3sigma": float("nan"),
        }

    t_eval = t_ref[mask]
    p_true = p_ref[mask]
    p_pred = np.column_stack([np.interp(t_eval, pred.t, pred.pos_enu[:, d]) for d in range(3)])
    err = p_pred - p_true

    # Interpolate covariance matrices linearly in time (convex combination preserves SPD)
    idx_hi = np.clip(np.searchsorted(pred.t, t_eval, side="right"), 1, len(pred.t) - 1)
    idx_lo = idx_hi - 1
    dt_seg = np.maximum(pred.t[idx_hi] - pred.t[idx_lo], 1e-12)
    u = np.clip((t_eval - pred.t[idx_lo]) / dt_seg, 0.0, 1.0)
    cov_eval = (1.0 - u)[:, None, None] * pred.cov_enu[idx_lo] + u[:, None, None] * pred.cov_enu[idx_hi]

    nees = np.einsum("ni,nij,nj->n", err, np.linalg.inv(cov_eval), err)
    mahal = np.sqrt(np.maximum(nees, 0.0))

    err_3d = np.linalg.norm(err, axis=1)
    err_h = np.hypot(err[:, 0], err[:, 1])
    err_v = np.abs(err[:, 2])

    return {
        "samples": float(len(t_eval)),
        "rmse_3d": float(np.sqrt(np.mean(err_3d**2))),
        "rmse_horiz": float(np.sqrt(np.mean(err_h**2))),
        "rmse_vert": float(np.sqrt(np.mean(err_v**2))),
        "max_err_3d": float(np.max(err_3d)),
        "mean_nees": float(np.mean(nees)),
        "pct_within_1sigma": float(100.0 * np.mean(mahal <= 1.0)),
        "pct_within_2sigma": float(100.0 * np.mean(mahal <= 2.0)),
        "pct_within_3sigma": float(100.0 * np.mean(mahal <= 3.0)),
    }
