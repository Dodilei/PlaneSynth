"""Real-time interactive WebSocket flight simulator server."""

from __future__ import annotations

import asyncio
from dataclasses import fields, replace
from datetime import datetime
import json
from pathlib import Path
import re
import threading
import webbrowser

import numpy as np
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
import uvicorn

from .curves import interpolate_guide_path, simplify_path
from .io import load_session, load_session_any, load_session_from_files, sample_trajectory_telemetry, save_session
from .models import AircraftParams, AircraftState, ControlCommand
from .physics import FlightSimulator
from .prediction import (
    load_trajectory_prediction,
    load_trajectory_prediction_from_text,
    prediction_to_payload,
)

_STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "realtime.html"

_RAD_TO_DEG_KEYS = {
    "max_elevator_rad": "max_elevator_deg",
    "max_aileron_rad": "max_aileron_deg",
    "max_rudder_rad": "max_rudder_deg",
    "alpha_stall_rad": "alpha_stall_deg",
    "wing_incidence_rad": "wing_incidence_deg",
}
_DEG_TO_RAD_KEYS = {v: k for k, v in _RAD_TO_DEG_KEYS.items()}
_POSITIVE_MIN = {
    "mass": 1e-3,
    "wing_area": 1e-3,
    "wingspan": 1e-3,
    "mean_chord": 1e-3,
    "ix": 1e-3,
    "iy": 1e-3,
    "iz": 1e-3,
    "rho": 1e-3,
    "max_thrust": 1e-3,
    "alpha_stall_rad": float(np.deg2rad(5.0)),
}
_NONNEGATIVE_KEYS = {
    "thrust_poly_deg",
    "thrust_vel_coef",
    "cd_de",
    "cd_da",
    "cd_dr",
    "ge_lift_gain",
    "ge_drag_reduction",
    "mu_rolling",
}

_TIME_SCALE_MIN = 0.25
_TIME_SCALE_MAX = 8.0
_FRAME_PERIOD = 1.0 / 30.0
_MAX_TICKS_PER_FRAME = 8


def _parse_time_scale(raw) -> float | None:
    """Validate and clamp a requested simulation time scale, rejecting bools/NaN/<=0."""
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val <= 0.0:
        return None
    return float(np.clip(val, _TIME_SCALE_MIN, _TIME_SCALE_MAX))


def _params_to_dict(params: AircraftParams) -> dict[str, float]:
    """Serialize AircraftParams into JSON-friendly floats with degrees for UI angles."""
    out: dict[str, float] = {}
    for f in fields(AircraftParams):
        val = float(getattr(params, f.name))
        if f.name in _RAD_TO_DEG_KEYS:
            out[_RAD_TO_DEG_KEYS[f.name]] = round(float(np.rad2deg(val)), 4)
        else:
            out[f.name] = val
    return out


def _apply_params_update(current: AircraftParams, updates: dict) -> AircraftParams:
    """Return a new AircraftParams applying partial updates and physical bounds."""
    kwargs: dict[str, float] = {}
    valid_fields = {f.name for f in fields(AircraftParams)}
    for key, raw_val in updates.items():
        try:
            num = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(num):
            continue

        if key in _DEG_TO_RAD_KEYS:
            target = _DEG_TO_RAD_KEYS[key]
            val = float(np.deg2rad(num))
        elif key in valid_fields:
            target = key
            val = num
        else:
            continue

        if target in _POSITIVE_MIN:
            val = max(val, _POSITIVE_MIN[target])
        elif target in _NONNEGATIVE_KEYS:
            val = max(val, 0.0)
            if target == "ge_drag_reduction":
                val = min(val, 1.0)
        kwargs[target] = val

    return replace(current, **kwargs) if kwargs else current


def _record_sample(
    sim: FlightSimulator,
    cmd: ControlCommand,
    rec_traj: list[dict],
    rec_cmds: list[dict],
) -> dict:
    """Record current 6-DOF telemetry and control command rows, returning telemetry."""
    tel = sim.telemetry()
    q = sim.state.quat
    t_val = round(float(tel["t"]), 6)
    rec_traj.append(
        {
            "t": t_val,
            "x": float(tel["pos"][0]),
            "y": float(tel["pos"][1]),
            "z": float(tel["pos"][2]),
            "vx": float(tel["vel"][0]),
            "vy": float(tel["vel"][1]),
            "vz": float(tel["vel"][2]),
            "roll_deg": float(tel["roll_deg"]),
            "pitch_deg": float(tel["pitch_deg"]),
            "yaw_deg": float(tel["yaw_deg"]),
            "qw": float(q[0]),
            "qx": float(q[1]),
            "qy": float(q[2]),
            "qz": float(q[3]),
        }
    )
    rec_cmds.append(
        {
            "t": t_val,
            "thrust_pct": float(cmd.thrust_pct),
            "elevator_pct": float(cmd.elevator_pct),
            "aileron_pct": float(cmd.aileron_pct),
            "rudder_pct": float(cmd.rudder_pct),
        }
    )
    return tel


_VALID_MODES = ("realtime", "replay", "validation")
_FULL_CAPABILITIES = {"has_params": True, "has_attitude": True, "has_aero": True, "has_commands": True}
_EMPTY_CAPABILITIES = {"has_params": False, "has_attitude": True, "has_aero": True, "has_commands": False}


def create_app(
    params: AircraftParams | None = None,
    initial_state: AircraftState | None = None,
    state_path: str | Path | None = None,
    sessions_dir: str | Path | None = None,
    initial_mode: str = "realtime",
    initial_session: str | Path | None = None,
    prediction_path: str | Path | None = None,
    prediction_session: str | None = None,
) -> Starlette:
    """Create the Starlette ASGI app serving the unified 3-mode flight viewer."""
    sim_params = params or AircraftParams()
    sim_init = initial_state or AircraftState.parked_on_ground(
        pitch_deg=float(np.rad2deg(sim_params.wing_incidence_rad))
    )
    save_file = Path(state_path) if state_path is not None else Path(".data") / "sim_state.json"
    sessions_root = Path(sessions_dir) if sessions_dir is not None else Path(".data") / "sessions"
    is_parked = float(-sim_init.pos_ned[2]) <= 0.05 and float(np.linalg.norm(sim_init.vel_body)) < 1.0
    default_cmd = ControlCommand(thrust_pct=0.0 if is_parked else 48.0)

    start_mode = str(initial_mode or "realtime").lower()
    if start_mode not in _VALID_MODES:
        raise ValueError(f"Unsupported mode: {initial_mode!r}. Expected one of {_VALID_MODES}.")
    if prediction_path is not None and start_mode == "realtime":
        start_mode = "validation"
    if initial_session is None and prediction_session is not None and str(prediction_session).strip():
        initial_session = prediction_session

    mode_store: dict[str, str] = {"mode": start_mode}
    pred_store: dict = {"payload": None, "file": None}
    ext_sessions: dict[str, dict] = {}

    if prediction_path is not None:
        pred_obj = load_trajectory_prediction(prediction_path)
        pred_store["payload"] = prediction_to_payload(pred_obj)
        pred_store["file"] = Path(prediction_path).name

    default_session_id: str | None = None
    if initial_session is not None and str(initial_session).strip():
        raw_sess = str(initial_session).strip()
        candidate_dir = sessions_root / Path(raw_sess).name
        if (
            candidate_dir.is_dir()
            and (candidate_dir / "commands.csv").exists()
            and (candidate_dir / "config.json").exists()
        ):
            default_session_id = candidate_dir.name
        else:
            ext_path = Path(raw_sess)
            if not ext_path.exists():
                raise FileNotFoundError(f"Session not found: {raw_sess} (in {sessions_root})")
            loaded_ext = load_session_any(ext_path)
            clean_key = re.sub(r"[^A-Za-z0-9._-]+", "_", ext_path.name).strip("_") or "session"
            ext_id = f"ext:{clean_key}"
            ext_sessions[ext_id] = {"label": f"{ext_path.name} (external)", "loaded": loaded_ext}
            default_session_id = ext_id

    async def _index(_request) -> HTMLResponse:
        html = _STATIC_HTML_PATH.read_text(encoding="utf-8")
        return HTMLResponse(html)

    async def _get_params(_request) -> JSONResponse:
        return JSONResponse(_params_to_dict(sim_params))

    async def _post_path(request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"curve": []})
        raw_pts = body.get("points", [])
        method = "cubic" if body.get("method") == "cubic" else "pchip"
        n_samples = int(np.clip(int(body.get("n_samples", 200)), 10, 600))
        try:
            curve = interpolate_guide_path(raw_pts, n_samples=n_samples, method=method)
        except Exception:
            return JSONResponse({"curve": []})
        return JSONResponse({"curve": curve.tolist()})

    async def _post_sample_path(request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"points": []})
        raw_pts = body.get("points", [])
        n_points = int(np.clip(int(body.get("n_points", 10)), 2, 100))
        smooth_passes = int(np.clip(int(body.get("smooth_passes", 2)), 0, 50))
        try:
            sampled = simplify_path(raw_pts, n_points=n_points, smooth_passes=smooth_passes)
        except Exception:
            return JSONResponse({"points": []})
        return JSONResponse({"points": np.round(sampled, 2).tolist()})

    async def _get_state(_request) -> JSONResponse:
        if not save_file.exists():
            return JSONResponse({"exists": False}, status_code=404)
        try:
            data = json.loads(save_file.read_text(encoding="utf-8"))
        except Exception:
            return JSONResponse({"exists": False}, status_code=404)
        return JSONResponse(data)

    async def _post_state(request) -> JSONResponse:
        if mode_store["mode"] != "realtime":
            return JSONResponse({"ok": False, "error": "View-only mode"}, status_code=403)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "Invalid JSON"}, status_code=400)
        payload = {
            "params": body.get("params", {}),
            "guide_path": body.get("guide_path", {}),
            "trim": body.get("trim", {}),
        }
        if isinstance(body.get("trail"), dict):
            payload["trail"] = body["trail"]
        save_file.parent.mkdir(parents=True, exist_ok=True)
        save_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return JSONResponse({"ok": True, "path": str(save_file)})

    async def _get_bootstrap(_request) -> JSONResponse:
        return JSONResponse(
            {
                "mode": mode_store["mode"],
                "selected_session": default_session_id,
                "prediction": {
                    "active": pred_store["payload"] is not None,
                    "file": pred_store["file"],
                    "payload": pred_store["payload"],
                },
            }
        )

    async def _get_prediction(_request) -> JSONResponse:
        return JSONResponse(
            {
                "active": pred_store["payload"] is not None,
                "mode": mode_store["mode"],
                "view_only": mode_store["mode"] != "realtime",
                "file": pred_store["file"],
                "selected_session": default_session_id,
                "locked_session": None,
                "prediction": pred_store["payload"],
            }
        )

    async def _get_sessions(_request) -> JSONResponse:
        saved_names: list[str] = []
        if sessions_root.exists():
            saved_names = sorted(
                [
                    d.name
                    for d in sessions_root.iterdir()
                    if d.is_dir() and (d / "commands.csv").exists() and (d / "config.json").exists()
                ],
                reverse=True,
            )
        external = [{"id": k, "label": v["label"]} for k, v in ext_sessions.items()]
        return JSONResponse({"sessions": saved_names, "external": external})

    async def _post_external_session(request) -> JSONResponse:
        try:
            body = await request.json()
            raw_name = str(body.get("name") or "external_session").strip()
            files = body.get("files")
            if not isinstance(files, dict) or not files:
                return JSONResponse({"ok": False, "error": "No session files provided."}, status_code=400)
            loaded = load_session_from_files(files)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        clean_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("_") or "session"
        ext_id = f"ext:{clean_name}"
        label = f"{raw_name} (external)"
        ext_sessions[ext_id] = {"label": label, "loaded": loaded}
        return JSONResponse(
            {
                "ok": True,
                "id": ext_id,
                "label": label,
                "capabilities": loaded["capabilities"],
            }
        )

    async def _post_external_prediction(request) -> JSONResponse:
        try:
            body = await request.json()
            filename = str(body.get("filename") or "prediction.csv").strip()
            content = body.get("content")
            if not isinstance(content, str) or not content.strip():
                return JSONResponse({"ok": False, "error": "Prediction file is empty."}, status_code=400)
            pred_obj = load_trajectory_prediction_from_text(content, filename=filename)
            payload = prediction_to_payload(pred_obj)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        pred_store["payload"] = payload
        pred_store["file"] = Path(filename).name
        return JSONResponse(
            {
                "ok": True,
                "file": pred_store["file"],
                "prediction": payload,
            }
        )

    def _load_session_by_id(sid: str) -> tuple[str, dict] | None:
        if sid in ext_sessions:
            entry = ext_sessions[sid]
            return entry["label"], entry["loaded"]
        safe_name = Path(sid).name
        sess_path = sessions_root / safe_name
        if not sess_path.exists():
            return None
        return safe_name, load_session_any(sess_path)

    async def _ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        sim = FlightSimulator(params=replace(sim_params), initial_state=sim_init)
        state: dict = {
            "mode": mode_store["mode"],
            "realtime_params": replace(sim_params),
            "session_id": default_session_id,
            "capabilities": dict(_FULL_CAPABILITIES if mode_store["mode"] == "realtime" else _EMPTY_CAPABILITIES),
            "cmd": replace(default_cmd),
            "paused": mode_store["mode"] != "realtime",
            "closed": False,
            "replay": None,
            "last_traj_tel": None,
            "time_scale": 1.0,
            "tick_acc": 0.0,
        }
        rec_traj: list[dict] = []
        rec_cmds: list[dict] = []

        def _missing_reason() -> str | None:
            mode = state["mode"]
            if mode == "realtime":
                return None
            has_sess = bool(state["session_id"])
            if mode == "replay":
                return None if has_sess else "Select a session to replay"
            has_pred = pred_store["payload"] is not None
            if not has_sess and not has_pred:
                return "Select a session and prediction file"
            if not has_sess:
                return "Select a session"
            if not has_pred:
                return "Select a prediction file"
            return None

        def _current_tel() -> dict:
            rep = state["replay"]
            if rep is not None and rep["kind"] == "traj":
                return sample_trajectory_telemetry(rep["traj_data"], rep["sim_t"])
            if state["last_traj_tel"] is not None and state["mode"] != "realtime":
                return dict(state["last_traj_tel"])
            return sim.telemetry()

        def _with_meta(tel: dict) -> dict:
            cmd = state["cmd"]
            mode = state["mode"]
            tel["mode"] = mode
            tel["view_only"] = mode != "realtime"
            tel["replaying"] = state["replay"] is not None
            tel["paused"] = state["paused"]
            tel["time_scale"] = float(state["time_scale"])
            tel["session_id"] = state["session_id"]
            tel["capabilities"] = dict(state["capabilities"])
            tel["missing_reason"] = _missing_reason()
            tel["cmd"] = {
                "thrust_pct": float(cmd.thrust_pct),
                "elevator_pct": float(cmd.elevator_pct),
                "aileron_pct": float(cmd.aileron_pct),
                "rudder_pct": float(cmd.rudder_pct),
            }
            return tel

        def _reset_to_realtime() -> dict:
            sim.params = replace(state["realtime_params"])
            state["replay"] = None
            state["last_traj_tel"] = None
            if initial_state is None:
                sim.reset(
                    AircraftState.parked_on_ground(
                        pitch_deg=float(np.rad2deg(sim.params.wing_incidence_rad))
                    )
                )
            else:
                sim.reset(sim_init)
            state["cmd"] = replace(default_cmd)
            state["paused"] = False
            state["time_scale"] = 1.0
            state["tick_acc"] = 0.0
            state["capabilities"] = dict(_FULL_CAPABILITIES)
            rec_traj.clear()
            rec_cmds.clear()
            return _record_sample(sim, state["cmd"], rec_traj, rec_cmds)

        async def _start_session(sid: str, auto_play: bool = True) -> None:
            resolved = _load_session_by_id(sid)
            if resolved is None:
                await websocket.send_json({"type": "error", "message": "Session not found"})
                return
            label, loaded = resolved
            state["session_id"] = sid
            state["capabilities"] = dict(loaded["capabilities"])
            state["time_scale"] = 1.0
            state["tick_acc"] = 0.0
            rec_traj.clear()
            rec_cmds.clear()

            if loaded["kind"] == "sim":
                state["last_traj_tel"] = None
                sim.params = loaded["params"]
                sim.reset(loaded["initial_state"])
                controls = loaded["controls"]
                state["replay"] = {
                    "kind": "sim",
                    "controls": controls,
                    "end_t": float(controls.t[-1]),
                }
                state["cmd"] = controls.at(sim.state.t)
                tel = _record_sample(sim, state["cmd"], rec_traj, rec_cmds)
            else:
                sim.params = loaded["params"]
                start_t = float(loaded["start_t"])
                state["replay"] = {
                    "kind": "traj",
                    "traj_data": loaded["traj_data"],
                    "sim_t": start_t,
                    "end_t": float(loaded["end_t"]),
                }
                state["cmd"] = ControlCommand()
                tel = sample_trajectory_telemetry(loaded["traj_data"], start_t)
                state["last_traj_tel"] = dict(tel)

            can_play = auto_play and (_missing_reason() is None)
            state["paused"] = not can_play
            await websocket.send_json(
                {
                    "type": "session_loaded",
                    "name": sid,
                    "label": label,
                    "config": loaded["config"],
                    "capabilities": dict(state["capabilities"]),
                    "time_scale": 1.0,
                    "mode": state["mode"],
                    "missing_reason": _missing_reason(),
                }
            )
            await websocket.send_json(_with_meta(tel))

        if state["mode"] == "realtime":
            await websocket.send_json(_with_meta(_record_sample(sim, state["cmd"], rec_traj, rec_cmds)))
        elif default_session_id is not None:
            await _start_session(default_session_id, auto_play=(_missing_reason() is None))
        else:
            state["paused"] = True
            await websocket.send_json(_with_meta(sim.telemetry()))

        async def _receiver() -> None:
            try:
                while True:
                    msg = await websocket.receive_json()

                    if "set_mode" in msg:
                        target = str(msg["set_mode"] or "").lower()
                        if target not in _VALID_MODES:
                            await websocket.send_json({"type": "error", "message": "Invalid mode"})
                            continue
                        prev_mode = state["mode"]
                        if prev_mode == "realtime" and target != "realtime":
                            state["realtime_params"] = replace(sim.params)
                        state["mode"] = target
                        mode_store["mode"] = target
                        if target == "realtime":
                            tel = _reset_to_realtime()
                            await websocket.send_json(
                                {
                                    "type": "mode_changed",
                                    "mode": "realtime",
                                    "params": _params_to_dict(sim.params),
                                    "capabilities": dict(state["capabilities"]),
                                    "missing_reason": None,
                                    "session_id": state["session_id"],
                                }
                            )
                            await websocket.send_json(_with_meta(tel))
                        else:
                            if state["session_id"]:
                                await websocket.send_json(
                                    {
                                        "type": "mode_changed",
                                        "mode": target,
                                        "capabilities": dict(state["capabilities"]),
                                        "missing_reason": _missing_reason(),
                                        "session_id": state["session_id"],
                                    }
                                )
                                await _start_session(state["session_id"], auto_play=(_missing_reason() is None))
                            else:
                                state["replay"] = None
                                state["last_traj_tel"] = None
                                state["paused"] = True
                                state["time_scale"] = 1.0
                                state["capabilities"] = dict(_EMPTY_CAPABILITIES)
                                await websocket.send_json(
                                    {
                                        "type": "mode_changed",
                                        "mode": target,
                                        "capabilities": dict(state["capabilities"]),
                                        "missing_reason": _missing_reason(),
                                        "session_id": None,
                                    }
                                )
                                await websocket.send_json(_with_meta(_current_tel()))
                        continue

                    if "select_session" in msg or "replay_session" in msg:
                        raw_sid = msg.get("select_session") if "select_session" in msg else msg.get("replay_session")
                        sid = str(raw_sid or "").strip()
                        if state["mode"] == "realtime":
                            if not sid:
                                continue
                            state["realtime_params"] = replace(sim.params)
                            state["mode"] = "replay"
                            mode_store["mode"] = "replay"
                        if not sid:
                            state["session_id"] = None
                            state["replay"] = None
                            state["last_traj_tel"] = None
                            state["paused"] = True
                            state["time_scale"] = 1.0
                            state["capabilities"] = dict(_EMPTY_CAPABILITIES)
                            await websocket.send_json(_with_meta(_current_tel()))
                            continue
                        state["session_id"] = sid
                        await _start_session(sid, auto_play=(_missing_reason() is None))
                        continue

                    if msg.get("prediction_updated"):
                        if state["mode"] == "validation":
                            if state["session_id"] and pred_store["payload"] is not None:
                                await _start_session(state["session_id"], auto_play=True)
                            else:
                                await websocket.send_json(_with_meta(_current_tel()))
                        continue

                    if msg.get("reset"):
                        if state["mode"] == "realtime":
                            state["replay"] = None
                            if initial_state is None:
                                sim.reset(
                                    AircraftState.parked_on_ground(
                                        pitch_deg=float(np.rad2deg(sim.params.wing_incidence_rad))
                                    )
                                )
                            else:
                                sim.reset()
                            state["cmd"] = replace(default_cmd)
                            state["paused"] = False
                            state["time_scale"] = 1.0
                            state["tick_acc"] = 0.0
                            rec_traj.clear()
                            rec_cmds.clear()
                            await websocket.send_json(
                                _with_meta(_record_sample(sim, state["cmd"], rec_traj, rec_cmds))
                            )
                        elif state["session_id"] and _missing_reason() is None:
                            await _start_session(state["session_id"], auto_play=True)
                        else:
                            state["paused"] = True
                            await websocket.send_json(_with_meta(_current_tel()))
                        continue

                    if "time_scale" in msg:
                        parsed = _parse_time_scale(msg["time_scale"])
                        if parsed is not None:
                            state["time_scale"] = parsed
                        if set(msg.keys()) == {"time_scale"}:
                            await websocket.send_json(_with_meta(_current_tel()))
                            continue

                    if state["mode"] != "realtime":
                        if "paused" in msg:
                            want_paused = bool(msg["paused"])
                            if not want_paused and _missing_reason() is not None:
                                state["paused"] = True
                            elif not want_paused and state["replay"] is None and state["session_id"]:
                                await _start_session(state["session_id"], auto_play=True)
                            else:
                                state["paused"] = want_paused
                            continue
                        await websocket.send_json({"type": "error", "message": "Read-only mode"})
                        continue

                    if msg.get("save_session"):
                        raw_name = str(msg.get("name") or "").strip()
                        clean_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("_")
                        if clean_name in ("", ".", ".."):
                            clean_name = datetime.now().strftime("session_%Y%m%d_%H%M%S")
                        target_dir = sessions_root / clean_name
                        overwritten = target_dir.exists()
                        init_s = sim._initial_state
                        cfg = {
                            "params": _params_to_dict(sim.params),
                            "initial_state": {
                                "pos_ned": init_s.pos_ned.tolist(),
                                "vel_body": init_s.vel_body.tolist(),
                                "quat": init_s.quat.tolist(),
                                "omega": init_s.omega.tolist(),
                            },
                            "trim": msg.get("trim", {}),
                            "guide_path": msg.get("guide_path", {}),
                        }
                        out_dir = save_session(target_dir, rec_traj, rec_cmds, cfg)
                        await websocket.send_json(
                            {
                                "type": "session_saved",
                                "name": clean_name,
                                "path": str(out_dir),
                                "samples": len(rec_traj),
                                "overwritten": overwritten,
                            }
                        )
                        continue
                    if msg.get("reset_params"):
                        sim.params = replace(sim_params)
                        state["realtime_params"] = replace(sim.params)
                        await websocket.send_json(_with_meta(sim.telemetry()))
                        continue
                    if isinstance(msg.get("params"), dict):
                        sim.params = _apply_params_update(sim.params, msg["params"])
                        state["realtime_params"] = replace(sim.params)
                        await websocket.send_json(_with_meta(sim.telemetry()))
                        continue
                    if "paused" in msg:
                        state["paused"] = bool(msg["paused"])
                    if state["replay"] is None:
                        cur = state["cmd"]
                        state["cmd"] = ControlCommand(
                            thrust_pct=float(msg.get("thrust_pct", cur.thrust_pct)),
                            elevator_pct=float(msg.get("elevator_pct", cur.elevator_pct)),
                            rudder_pct=float(msg.get("rudder_pct", cur.rudder_pct)),
                            aileron_pct=float(msg.get("aileron_pct", cur.aileron_pct)),
                        ).clamped()
            except (WebSocketDisconnect, Exception):
                state["closed"] = True

        recv_task = asyncio.create_task(_receiver())
        try:
            substep_dt = 0.01667
            loop = asyncio.get_running_loop()
            next_frame_t = loop.time() + _FRAME_PERIOD
            while not state["closed"]:
                sleep_for = next_frame_t - loop.time()
                if sleep_for > 0.0:
                    await asyncio.sleep(sleep_for)
                    next_frame_t += _FRAME_PERIOD
                else:
                    await asyncio.sleep(0.0)
                    next_frame_t = loop.time() + _FRAME_PERIOD

                if state["closed"]:
                    break

                frame_samples: list[dict] = []
                if not state["paused"]:
                    state["tick_acc"] += state["time_scale"]
                    ticks_run = 0
                    while state["tick_acc"] >= 1.0 and ticks_run < _MAX_TICKS_PER_FRAME:
                        rep = state["replay"]
                        if rep is not None and rep["kind"] == "traj":
                            rep["sim_t"] = min(rep["sim_t"] + 2.0 * substep_dt, rep["end_t"])
                            tel = sample_trajectory_telemetry(rep["traj_data"], rep["sim_t"])
                            state["last_traj_tel"] = dict(tel)
                            state["tick_acc"] -= 1.0
                            ticks_run += 1
                            frame_samples.append(tel)
                            if rep["sim_t"] >= rep["end_t"]:
                                state["replay"] = None
                                state["paused"] = True
                                state["tick_acc"] = 0.0
                                state["time_scale"] = 1.0
                                break
                        else:
                            if rep is not None and rep["kind"] == "sim":
                                state["cmd"] = rep["controls"].at(sim.state.t)
                            sim.step(state["cmd"], dt=substep_dt)
                            sim.step(state["cmd"], dt=substep_dt)
                            tel = _record_sample(sim, state["cmd"], rec_traj, rec_cmds)
                            state["tick_acc"] -= 1.0
                            ticks_run += 1
                            frame_samples.append(tel)
                            if rep is not None and sim.state.t >= rep["end_t"]:
                                state["replay"] = None
                                state["paused"] = True
                                state["tick_acc"] = 0.0
                                state["time_scale"] = 1.0
                                break
                    tel = frame_samples[-1] if frame_samples else _current_tel()
                else:
                    tel = _current_tel()

                payload = _with_meta(tel)
                if len(frame_samples) > 1:
                    payload["samples"] = [
                        {
                            "t": s["t"],
                            "pos": s["pos"],
                            "vel": s["vel"],
                            "right": s["right"],
                            "yaw_deg": s["yaw_deg"],
                            "altitude": s["altitude"],
                            "pitch_deg": s["pitch_deg"],
                        }
                        for s in frame_samples[:-1]
                    ]
                await websocket.send_json(payload)
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            state["closed"] = True
            recv_task.cancel()

    return Starlette(
        routes=[
            Route("/", _index),
            Route("/api/bootstrap", _get_bootstrap, methods=["GET"]),
            Route("/api/params", _get_params),
            Route("/api/path", _post_path, methods=["POST"]),
            Route("/api/path/sample", _post_sample_path, methods=["POST"]),
            Route("/api/state", _get_state, methods=["GET"]),
            Route("/api/state", _post_state, methods=["POST"]),
            Route("/api/sessions", _get_sessions, methods=["GET"]),
            Route("/api/external/session", _post_external_session, methods=["POST"]),
            Route("/api/external/prediction", _post_external_prediction, methods=["POST"]),
            Route("/api/prediction", _get_prediction, methods=["GET"]),
            WebSocketRoute("/ws", _ws_endpoint),
        ]
    )


def launch_realtime_viewer(
    params: AircraftParams | None = None,
    initial_state: AircraftState | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    state_path: str | Path | None = None,
    sessions_dir: str | Path | None = None,
    initial_mode: str = "realtime",
    initial_session: str | Path | None = None,
    prediction_path: str | Path | None = None,
    prediction_session: str | None = None,
) -> None:
    """Start the Uvicorn server and optionally open the unified flight viewer in a browser."""
    app = create_app(
        params=params,
        initial_state=initial_state,
        state_path=state_path,
        sessions_dir=sessions_dir,
        initial_mode=initial_mode,
        initial_session=initial_session,
        prediction_path=prediction_path,
        prediction_session=prediction_session,
    )
    url = f"http://{host}:{port}"
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
