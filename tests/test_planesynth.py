"""Verification tests for PlaneSynth."""

from __future__ import annotations

import numpy as np
from starlette.testclient import TestClient

from planesynth import (
    AircraftParams,
    AircraftState,
    ControlCommand,
    ControlSchedule,
    FlightSimulator,
    build_plane_mesh,
    build_strip_geometry,
    create_app,
    interpolate_guide_path,
    interpolate_trajectory,
    load_session,
    plot_trajectory_3d,
    plot_trajectory_animated,
    save_session,
    simplify_path,
    simulate_trajectory,
)

SAMPLE_WAYPOINTS = {
    "t": [0, 1, 2, 3, 4],
    "x": [0, 20, 45, 55, 40],
    "y": [0, 5, 25, 55, 80],
    "z": [0, 5, 15, 20, 18],
    "roll_deg": [0, -25, -45, -35, 10],
    "yaw_deg": [0, 5, 15, 45, 90],
}


def test_curve_interpolation_orthonormal_basis() -> None:
    for method in ("pchip", "cubic"):
        traj = interpolate_trajectory(SAMPLE_WAYPOINTS, n_samples=60, method=method)
        assert traj.pos.shape == (60, 3)
        assert traj.forward.shape == (60, 3)
        assert traj.right.shape == (60, 3)
        assert traj.up.shape == (60, 3)
        assert np.allclose(np.linalg.norm(traj.forward, axis=1), 1.0, atol=1e-6)
        assert np.allclose(np.linalg.norm(traj.right, axis=1), 1.0, atol=1e-6)
        assert np.allclose(np.linalg.norm(traj.up, axis=1), 1.0, atol=1e-6)
        assert np.allclose(np.sum(traj.forward * traj.right, axis=1), 0.0, atol=1e-6)
        assert np.allclose(np.sum(traj.forward * traj.up, axis=1), 0.0, atol=1e-6)
        assert np.allclose(np.sum(traj.right * traj.up, axis=1), 0.0, atol=1e-6)


def test_guide_path_interpolation() -> None:
    assert interpolate_guide_path([[0, 0, 0]]).shape == (0, 3)
    assert interpolate_guide_path([[0, 0, 0], [0, 0, 0]]).shape == (0, 3)

    line = interpolate_guide_path([[0, 0, 0], [10, 20, 30]], n_samples=25)
    assert line.shape == (25, 3)
    assert np.allclose(line[0], [0, 0, 0])
    assert np.allclose(line[-1], [10, 20, 30])

    pts = [[0, 0, 0], [0, 0, 0], [100, 0, 10], [200, 80, 30], [150, 180, 40]]
    for method in ("pchip", "cubic"):
        curve = interpolate_guide_path(pts, n_samples=80, method=method)
        assert curve.shape == (80, 3)
        assert np.allclose(curve[0], pts[0])
        assert np.allclose(curve[-1], pts[-1])
        assert np.all(np.isfinite(curve))


def test_simplify_path() -> None:
    assert simplify_path([[0, 0, 0]]).shape == (0, 3)

    t = np.linspace(0.0, 100.0, 100)
    z_jitter = 10.0 + np.sin(t * 2.0) * 2.0
    noisy = np.column_stack([t, np.zeros_like(t), z_jitter])

    raw_sampled = simplify_path(noisy, n_points=10, smooth_passes=0)
    smoothed = simplify_path(noisy, n_points=10, smooth_passes=8)
    assert raw_sampled.shape == (10, 3)
    assert smoothed.shape == (10, 3)
    assert np.allclose(smoothed[0], noisy[0])
    assert np.allclose(smoothed[-1], noisy[-1])

    raw_len = float(np.sum(np.linalg.norm(np.diff(raw_sampled, axis=0), axis=1)))
    smooth_len = float(np.sum(np.linalg.norm(np.diff(smoothed, axis=0), axis=1)))
    assert smooth_len < raw_len


def test_geometry_strip_and_plane_mesh() -> None:
    traj = interpolate_trajectory(SAMPLE_WAYPOINTS, n_samples=40)
    geom = build_strip_geometry(traj, strip_width=5.0, yaw_stride=5)
    assert geom["strip_x"].shape == (40, 2)
    assert geom["strip_y"].shape == (40, 2)
    assert geom["strip_z"].shape == (40, 2)
    assert geom["pos"].shape == (40, 3)

    mesh = build_plane_mesh(traj.pos[0], traj.forward[0], traj.right[0], traj.up[0], scale=4.0)
    assert len(mesh["x"]) == 6
    assert len(mesh["i"]) == 4
    assert np.all(np.isfinite(mesh["x"]))
    assert np.all(np.isfinite(mesh["y"]))
    assert np.all(np.isfinite(mesh["z"]))


def test_physics_cruise_stability() -> None:
    params = AircraftParams()
    init = AircraftState.from_cruise(altitude=30.0, speed=25.0, heading_deg=90.0, pitch_deg=1.5)
    traj = simulate_trajectory(params, ControlCommand(thrust_pct=48.0), duration=5.0, dt=0.02, initial_state=init)

    assert np.all(np.isfinite(traj.pos))
    # Should stay near cruise altitude (30m) and speed (25 m/s) with minimal drift
    assert abs(traj.pos[-1, 2] - 30.0) < 5.0
    final_speed = np.linalg.norm(traj.vel[-1])
    assert abs(final_speed - 25.0) < 3.0
    # Moving mostly East (+X in ENU)
    assert traj.pos[-1, 0] > 100.0


def test_physics_control_surface_responses() -> None:
    params = AircraftParams()
    init = AircraftState.from_cruise(altitude=30.0, speed=25.0, heading_deg=90.0, pitch_deg=1.5)

    # +Elevator -> pitch up and climb
    sim_el = FlightSimulator(params, init)
    for _ in range(50):
        sim_el.step(ControlCommand(thrust_pct=55.0, elevator_pct=40.0), dt=0.02)
    assert sim_el.telemetry()["pitch_deg"] > 5.0

    # +Aileron -> roll right (> 0 deg)
    sim_ail = FlightSimulator(params, init)
    for _ in range(30):
        sim_ail.step(ControlCommand(thrust_pct=48.0, aileron_pct=40.0), dt=0.02)
    assert sim_ail.telemetry()["roll_deg"] > 10.0

    # +Rudder -> yaw right (heading increases from 90 deg)
    sim_rud = FlightSimulator(params, init)
    for _ in range(40):
        sim_rud.step(ControlCommand(thrust_pct=48.0, rudder_pct=50.0), dt=0.02)
    assert sim_rud.telemetry()["yaw_deg"] > 92.0

    # High thrust -> accelerates above 25 m/s
    sim_thr = FlightSimulator(params, init)
    for _ in range(100):
        sim_thr.step(ControlCommand(thrust_pct=100.0), dt=0.02)
    assert sim_thr.telemetry()["airspeed"] > 26.0


def test_ground_effect_and_surface_drag() -> None:
    params = AircraftParams()

    # Ground effect: low altitude (0.2 m) gives more upward lift acceleration than 30 m
    sim_low = FlightSimulator(
        params, AircraftState.from_cruise(altitude=0.2, speed=25.0, pitch_deg=1.5)
    )
    sim_high = FlightSimulator(
        params, AircraftState.from_cruise(altitude=30.0, speed=25.0, pitch_deg=1.5)
    )
    cmd = ControlCommand(thrust_pct=48.0)
    d_low = sim_low._derivatives(sim_low._pack(sim_low.state), cmd)
    d_high = sim_high._derivatives(sim_high._pack(sim_high.state), cmd)
    # In body Z (downward), stronger lift makes w_dot more negative
    assert d_low[5] < d_high[5]

    # Control surface drag: deflecting ailerons/rudder/elevator adds drag (-u_dot)
    sim_clean = FlightSimulator(params, AircraftState.from_cruise())
    sim_ctrl = FlightSimulator(params, AircraftState.from_cruise())
    d_clean = sim_clean._derivatives(sim_clean._pack(sim_clean.state), ControlCommand(thrust_pct=48.0))
    d_ail = sim_ctrl._derivatives(
        sim_ctrl._pack(sim_ctrl.state),
        ControlCommand(thrust_pct=48.0, aileron_pct=100.0, rudder_pct=100.0),
    )
    assert d_ail[3] < d_clean[3]


def test_parked_rolling_drag_and_takeoff() -> None:
    params = AircraftParams()
    parked = AircraftState.parked_on_ground()

    # Remains parked at 0% thrust and below static rolling friction threshold (10% = 2.5 N < 4.71 N)
    sim_parked = FlightSimulator(params, parked)
    for _ in range(50):
        sim_parked.step(ControlCommand(thrust_pct=10.0), dt=0.02)
    tel_parked = sim_parked.telemetry()
    assert np.isclose(tel_parked["altitude"], 0.0, atol=1e-6)
    assert tel_parked["airspeed"] < 0.05

    # Rolling drag decelerates a ground roll faster than zero rolling friction
    roll_state = AircraftState.from_cruise(altitude=0.0, speed=15.0, pitch_deg=0.0)
    sim_roll_fric = FlightSimulator(params, roll_state)
    sim_roll_free = FlightSimulator(AircraftParams(mu_rolling=0.0), roll_state)
    for _ in range(50):
        sim_roll_fric.step(ControlCommand(thrust_pct=0.0), dt=0.02)
        sim_roll_free.step(ControlCommand(thrust_pct=0.0), dt=0.02)
    assert sim_roll_fric.telemetry()["airspeed"] < sim_roll_free.telemetry()["airspeed"] - 0.2

    # Full thrust + nose-up elevator takes off from parked state
    sim_takeoff = FlightSimulator(params, parked)
    for i in range(600):
        elev = 35.0 if i > 300 else 0.0
        sim_takeoff.step(ControlCommand(thrust_pct=100.0, elevator_pct=elev), dt=0.02)
    assert sim_takeoff.telemetry()["altitude"] > 1.0


def test_control_schedule_interpolation() -> None:
    sched = ControlSchedule(
        t=[0.0, 2.0, 4.0],
        thrust_pct=[40.0, 80.0, 60.0],
        elevator_pct=[0.0, 20.0, -10.0],
        rudder_pct=[0.0, 0.0, 10.0],
        aileron_pct=[-10.0, 10.0, 10.0],
    )
    c_mid = sched.at(1.0)
    assert np.isclose(c_mid.thrust_pct, 60.0)
    assert np.isclose(c_mid.elevator_pct, 10.0)
    assert np.isclose(c_mid.aileron_pct, 0.0)
    c_before = sched.at(-5.0)
    assert np.isclose(c_before.thrust_pct, 40.0)
    c_after = sched.at(10.0)
    assert np.isclose(c_after.rudder_pct, 10.0)


def test_plotly_static_and_animated_figures() -> None:
    traj = interpolate_trajectory(SAMPLE_WAYPOINTS, n_samples=80)
    fig_static = plot_trajectory_3d(traj)
    assert len(fig_static.data) == 3

    fig_anim = plot_trajectory_animated(traj, max_frames=30)
    assert len(fig_anim.data) == 4
    assert fig_anim.data[3].type == "mesh3d"
    assert len(fig_anim.frames) <= 30
    assert len(fig_anim.frames) > 5
    assert fig_anim.frames[0].traces == (3,)
    assert len(fig_anim.layout.updatemenus) == 1
    assert len(fig_anim.layout.sliders) == 1


def test_realtime_app_http_and_ws() -> None:
    app = create_app()
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "Flight Sim" in resp.text
    assert "PlaneSynth" not in resp.text
    assert "btnHudPlaneConfig" in resp.text
    assert "/api/params" in resp.text
    assert "CHARGE_RATE" in resp.text
    assert "SPRING_RATE" in resp.text
    assert "data-trim-surface" in resp.text
    assert "trimElevator" in resp.text
    assert "btnTogglePath" in resp.text
    assert "pathPane" in resp.text
    assert "/api/path" in resp.text
    assert "btnSaveState" in resp.text
    assert "btnLoadState" in resp.text
    assert "/api/state" in resp.text
    assert "btnSampleTrail" in resp.text
    assert "inpSamplePoints" in resp.text
    assert "inpSampleSmooth" in resp.text
    assert "/api/path/sample" in resp.text
    assert "landingBadge" in resp.text
    assert "CL Dist" in resp.text
    assert "Skew" in resp.text
    assert "drawAltimeterBar" in resp.text
    assert "drawVerticalSpeedBar" in resp.text
    assert "drawAirspeedIndicator" in resp.text
    assert "computeStallSpeed" in resp.text
    assert "worldCamYaw" in resp.text
    assert "instrumentCanvas" in resp.text
    assert "hud-top-right" in resp.text
    assert "drawHorizonIndicator" in resp.text
    assert "drawHeadingIndicator" in resp.text
    assert "btnSaveSession" in resp.text
    assert "btnReplaySession" in resp.text
    assert "selSession" in resp.text

    sample_resp = client.post(
        "/api/path/sample",
        json={
            "points": [[float(i), 0.0, float(i % 3)] for i in range(40)],
            "n_points": 8,
            "smooth_passes": 3,
        },
    )
    assert sample_resp.status_code == 200
    sampled_pts = sample_resp.json()["points"]
    assert len(sampled_pts) == 8
    assert np.allclose(sampled_pts[0], [0.0, 0.0, 0.0])

    path_resp = client.post(
        "/api/path",
        json={"points": [[0, 0, 0], [100, 0, 15], [200, 50, 30]], "method": "pchip", "n_samples": 40},
    )
    assert path_resp.status_code == 200
    curve = path_resp.json()["curve"]
    assert len(curve) == 40
    assert np.allclose(curve[0], [0, 0, 0])
    assert np.allclose(curve[-1], [200, 50, 30])

    params_resp = client.get("/api/params")
    assert params_resp.status_code == 200
    pdata = params_resp.json()
    for key in (
        "mass",
        "max_thrust",
        "max_elevator_deg",
        "wing_incidence_deg",
        "cm_alpha",
        "cd_de",
        "ge_lift_gain",
        "mu_rolling",
    ):
        assert key in pdata

    with client.websocket_connect("/ws") as ws:
        init_tel = ws.receive_json()
        assert np.isclose(init_tel["t"], 0.0)
        assert np.isclose(init_tel["altitude"], 0.0)
        assert np.isclose(init_tel["airspeed"], 0.0)
        assert "pos" in init_tel and len(init_tel["pos"]) == 3

        ws.send_json({"params": {"max_thrust": 80.0, "mass": 10.0}})
        ws.send_json({"thrust_pct": 100.0, "elevator_pct": 0.0})
        next_tel = ws.receive_json()
        # Advance at least one simulation tick to observe higher acceleration
        for _ in range(3):
            next_tel = ws.receive_json()
            if next_tel["t"] > 0.0:
                break
        assert next_tel["t"] > 0.0
        assert np.isfinite(next_tel["airspeed"])

        ws.send_json({"reset_params": True})
        ws.send_json({"reset": True})
        # Drain until reset frame (t == 0.0)
        reset_tel = next_tel
        for _ in range(10):
            reset_tel = ws.receive_json()
            if reset_tel["t"] == 0.0:
                break
        assert reset_tel["t"] == 0.0


def test_realtime_save_and_load_state(tmp_path) -> None:
    state_file = tmp_path / "sim_state.json"
    app = create_app(state_path=state_file)
    client = TestClient(app)

    assert client.get("/api/state").status_code == 404

    saved_payload = {
        "params": {"mass": 14.5, "max_thrust": 38.0},
        "guide_path": {
            "points": [[0.0, 0.0, 2.0], [150.0, 50.0, 25.0]],
            "method": "cubic",
            "visible": True,
        },
        "trim": {"elevator": 6.0, "aileron": -2.0, "rudder": 4.0},
    }
    post_resp = client.post("/api/state", json=saved_payload)
    assert post_resp.status_code == 200
    assert post_resp.json()["ok"] is True
    assert state_file.exists()

    get_resp = client.get("/api/state")
    assert get_resp.status_code == 200
    assert get_resp.json() == saved_payload


def test_wing_incidence_ground_pitch() -> None:
    params = AircraftParams(wing_incidence_rad=float(np.deg2rad(5.0)))
    sim = FlightSimulator(params, AircraftState.parked_on_ground(pitch_deg=0.0))
    for _ in range(150):
        sim.step(ControlCommand(thrust_pct=0.0), dt=0.02)
    tel = sim.telemetry()
    assert np.isclose(tel["altitude"], 0.0, atol=1e-6)
    assert np.isclose(tel["pitch_deg"], 5.0, atol=0.2)

    app = create_app(params=params)
    client = TestClient(app)
    assert np.isclose(client.get("/api/params").json()["wing_incidence_deg"], 5.0)
    with client.websocket_connect("/ws") as ws:
        init_tel = ws.receive_json()
        assert np.isclose(init_tel["pitch_deg"], 5.0, atol=1e-4)

        ws.send_json({"params": {"wing_incidence_deg": 3.5}})
        ws.send_json({"reset": True})
        reset_tel = init_tel
        for _ in range(10):
            reset_tel = ws.receive_json()
            if reset_tel["t"] == 0.0 and np.isclose(reset_tel["pitch_deg"], 3.5, atol=1e-4):
                break
        assert reset_tel["t"] == 0.0
        assert np.isclose(reset_tel["pitch_deg"], 3.5, atol=1e-4)


def test_wing_cg_offset_pendulum_roll_stability() -> None:
    init = AircraftState.from_cruise(altitude=50.0, speed=25.0, roll_deg=25.0)
    cmd = ControlCommand(thrust_pct=48.0)

    def _roll_after(offset: float) -> float:
        sim = FlightSimulator(AircraftParams(wing_cg_offset=offset), init)
        for _ in range(50):
            sim.step(cmd, dt=0.02)
        return float(sim.telemetry()["roll_deg"])

    roll_high = _roll_after(0.15)
    roll_neutral = _roll_after(0.0)
    roll_low = _roll_after(-0.15)

    assert roll_high < roll_neutral < roll_low
    assert roll_high < 25.0

    app = create_app(params=AircraftParams(wing_cg_offset=0.15))
    client = TestClient(app)
    assert np.isclose(client.get("/api/params").json()["wing_cg_offset"], 0.15)
    assert "wingConfigPreset" in client.get("/").text
    assert "param_wing_cg_offset" in client.get("/").text


def test_save_and_load_session_files(tmp_path) -> None:
    traj_rows = [
        {
            "t": 0.0,
            "x": 0.0,
            "y": 0.0,
            "z": 30.0,
            "vx": 25.0,
            "vy": 0.0,
            "vz": 0.0,
            "roll_deg": 0.0,
            "pitch_deg": 1.5,
            "yaw_deg": 90.0,
            "qw": 1.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
        },
        {
            "t": 0.5,
            "x": 12.5,
            "y": 0.0,
            "z": 30.2,
            "vx": 25.0,
            "vy": 0.0,
            "vz": 0.4,
            "roll_deg": 5.0,
            "pitch_deg": 2.0,
            "yaw_deg": 91.0,
            "qw": 0.99,
            "qx": 0.04,
            "qy": 0.02,
            "qz": 0.01,
        },
    ]
    cmd_rows = [
        {"t": 0.0, "thrust_pct": 48.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
        {"t": 0.5, "thrust_pct": 60.0, "elevator_pct": 10.0, "aileron_pct": 5.0, "rudder_pct": 0.0},
    ]
    cfg = {
        "params": {"mass": 13.5, "max_thrust": 30.0, "wing_incidence_deg": 2.0},
        "trim": {"elevator": 4.0, "aileron": 0.0, "rudder": 0.0},
    }

    sess_dir = save_session(tmp_path / "run_1", traj_rows, cmd_rows, cfg)
    assert (sess_dir / "trajectory.csv").exists()
    assert (sess_dir / "commands.csv").exists()
    assert (sess_dir / "config.json").exists()

    loaded = load_session(sess_dir)
    assert np.isclose(loaded["params"].mass, 13.5)
    assert np.isclose(loaded["params"].max_thrust, 30.0)
    assert len(loaded["trajectory"]) == 2
    assert np.isclose(loaded["controls"].at(0.25).thrust_pct, 54.0)
    assert np.isclose(loaded["controls"].at(0.5).elevator_pct, 10.0)


def test_realtime_session_save_and_replay(tmp_path) -> None:
    app = create_app(sessions_dir=tmp_path)
    client = TestClient(app)

    assert client.get("/api/sessions").json()["sessions"] == []

    with client.websocket_connect("/ws") as ws:
        _ = ws.receive_json()
        ws.send_json({"thrust_pct": 100.0, "elevator_pct": 0.0})
        for _ in range(4):
            tel = ws.receive_json()
            if tel.get("t", 0.0) > 0.05:
                break

        ws.send_json({"save_session": True, "name": "demo_run", "trim": {"elevator": 4.0}})
        saved_msg = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "session_saved":
                saved_msg = m
                break
        assert saved_msg is not None
        assert saved_msg["name"] == "demo_run"
        assert saved_msg["samples"] >= 2
        assert (tmp_path / "demo_run" / "trajectory.csv").exists()
        assert (tmp_path / "demo_run" / "commands.csv").exists()
        assert (tmp_path / "demo_run" / "config.json").exists()

        assert "demo_run" in client.get("/api/sessions").json()["sessions"]

        ws.send_json({"replay_session": "demo_run"})
        loaded_msg = None
        replay_tels = []
        for _ in range(15):
            m = ws.receive_json()
            if m.get("type") == "session_loaded":
                loaded_msg = m
            elif loaded_msg is not None and "t" in m and m["t"] > 0.0:
                replay_tels.append(m)
                if m.get("cmd", {}).get("thrust_pct", 0.0) >= 99.0:
                    break
        assert loaded_msg is not None
        assert loaded_msg["name"] == "demo_run"
        assert replay_tels and replay_tels[-1]["t"] > 0.0
        assert "cmd" in replay_tels[-1]
        assert np.isclose(replay_tels[-1]["cmd"]["thrust_pct"], 100.0)
        assert "replaying" in replay_tels[-1]


def test_dynamic_thrust_polynomial() -> None:
    from planesynth.physics import compute_thrust

    p1 = AircraftParams(max_thrust=25.0, thrust_poly_deg=1.0, thrust_vel_coef=0.5)
    assert np.isclose(compute_thrust(1.0, 0.0, p1), 25.0)
    assert np.isclose(compute_thrust(1.0, 20.0, p1), 15.0)
    assert np.isclose(compute_thrust(0.4, 20.0, p1), 6.0)
    assert np.isclose(compute_thrust(1.0, 100.0, p1), 0.0)

    p2 = AircraftParams(max_thrust=30.0, thrust_poly_deg=2.0, thrust_vel_coef=0.02)
    assert np.isclose(compute_thrust(1.0, 0.0, p2), 30.0)
    assert np.isclose(compute_thrust(1.0, 10.0, p2), 28.0)
    assert np.isclose(compute_thrust(1.0, 50.0, p2), 0.0)


def test_piecewise_lift_curve() -> None:
    from planesynth.physics import compute_wing_cl

    p = AircraftParams()
    alpha_zero = -p.cl0 / p.cl_alpha
    pos_stall = p.alpha_stall_rad
    neg_stall = -pos_stall - 0.25 * alpha_zero
    pos_tabletop = 0.65 * pos_stall
    neg_tabletop = 0.65 * neg_stall

    # Linear region inside [neg_tabletop, pos_tabletop]
    for a in np.linspace(neg_tabletop, pos_tabletop, 9):
        assert np.isclose(compute_wing_cl(float(a), p), p.cl0 + p.cl_alpha * float(a))

    # Continuity at all four breakpoints
    eps = 1e-6
    for bp in (neg_stall, neg_tabletop, pos_tabletop, pos_stall):
        assert np.isclose(compute_wing_cl(bp - eps, p), compute_wing_cl(bp + eps, p), atol=1e-4)

    # Tabletop peak at pos_stall is below linear extrapolation
    linear_at_stall = p.cl0 + p.cl_alpha * pos_stall
    assert compute_wing_cl(pos_stall, p) < linear_at_stall

    # Steep post-stall descent near zero at +/- 40 deg
    assert abs(compute_wing_cl(float(np.deg2rad(40.0)), p)) < 0.05
    assert abs(compute_wing_cl(float(np.deg2rad(-40.0)), p)) < 0.05


def test_api_params_exposes_thrust_poly_fields() -> None:
    app = create_app()
    client = TestClient(app)
    resp = client.get("/api/params")
    assert resp.status_code == 200
    data = resp.json()
    assert "thrust_poly_deg" in data
    assert "thrust_vel_coef" in data


def test_sensors_quat_rotation_and_sign_continuity() -> None:
    from planesynth.sensors import (
        canonicalize_quaternions,
        quat_angular_rate,
        rotate_vector_by_quat,
    )

    q = np.array([[np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]], dtype=float)
    q_orig = q.copy()
    v_abf = np.array([[1.0, 0.0, 0.0]], dtype=float)
    v_ned = rotate_vector_by_quat(q, v_abf)
    assert np.allclose(v_ned, [[0.0, 1.0, 0.0]], atol=1e-6)
    v_back = rotate_vector_by_quat(q, v_ned, inverse=True)
    assert np.allclose(v_back, v_abf, atol=1e-6)
    # Must never mutate caller's quaternion
    assert np.array_equal(q, q_orig)

    # Sign-flip immunity
    t = np.linspace(0.0, 2.0, 61)
    yaw = 0.5 * t
    quats = np.column_stack([np.cos(0.5 * yaw), np.zeros_like(t), np.zeros_like(t), np.sin(0.5 * yaw)])
    quats_flipped = quats.copy()
    quats_flipped[20:40] *= -1.0
    q_clean = canonicalize_quaternions(quats_flipped)
    dq = np.gradient(q_clean, t, axis=0)
    omega = quat_angular_rate(q_clean, dq)
    assert np.allclose(omega[5:-5, 2], 0.5, atol=1e-3)


def test_sensors_stationary_lever_arm_and_clipping(tmp_path) -> None:
    from planesynth import (
        GPSConfig,
        IMUConfig,
        SensorSuiteConfig,
        generate_sensor_data,
        save_sensor_data,
    )

    # Stationary aircraft facing East (yaw = +90 deg) at non-zero start time t in [10, 12]
    n = 61
    t = np.linspace(10.0, 12.0, n)
    q_east = [float(np.cos(np.pi / 4)), 0.0, 0.0, float(np.sin(np.pi / 4))]
    traj_rows = [
        {
            "t": float(ti),
            "x": 5.0,
            "y": 10.0,
            "z": 20.0,
            "vx": 0.0,
            "vy": 0.0,
            "vz": 0.0,
            "roll_deg": 0.0,
            "pitch_deg": 0.0,
            "yaw_deg": 90.0,
            "qw": q_east[0],
            "qx": q_east[1],
            "qy": q_east[2],
            "qz": q_east[3],
        }
        for ti in t
    ]
    zero_imu = IMUConfig(
        rate_nom_hz=50.0,
        odr_accuracy=0.0,
        alignment_tol_rad=0.0,
        acc_gain_tol=0.0,
        acc_rms_noise=0.0,
        acc_zero_offset_tol=0.0,
        acc_bias_rw=0.0,
        acc_cxsens_tol=0.0,
        gyr_gain_tol=0.0,
        gyr_rms_noise=0.0,
        gyr_zero_offset_tol=0.0,
        gyr_bias_rw=0.0,
        gyr_cxsens_tol=0.0,
        gyr_gsens=0.0,
    )
    zero_gps = GPSConfig(
        pos_abf=(1.0, 0.0, 0.0),
        rate_hz=1.0,
        typical_latency_s=0.0,
        latency_tol_s=0.0,
        horiz_pos_std=0.0,
        vert_pos_std=0.0,
        vel_std=0.0,
        output_frame="ned",
    )
    cfg = SensorSuiteConfig(imu=zero_imu, gps=zero_gps, gravity=9.81, seed=42)
    ds = generate_sensor_data({"trajectory": traj_rows}, config=cfg)

    # Timestamps stay inside [10, 12]
    assert ds.imu_t[0] >= 10.0 and ds.imu_t[-1] <= 12.0
    assert ds.gps_valid_t[0] >= 10.0 and ds.gps_valid_t[-1] <= 12.0
    # Stationary specific force = [0, 0, -g]
    assert np.allclose(ds.acc_abf, [0.0, 0.0, -9.81], atol=1e-4)
    assert np.allclose(ds.gyr_abf, [0.0, 0.0, 0.0], atol=1e-4)
    # Facing East (+Y_ned), body +1m forward shifts GPS East by +1m -> NED [10, 5+1, -20]
    assert np.allclose(ds.gps_pos, [10.0, 6.0, -20.0], atol=1e-4)

    # Reproducibility & CSV/JSON export
    noisy_cfg = SensorSuiteConfig(
        imu=IMUConfig(rate_nom_hz=50.0, gyr_full_scale=0.05),
        gps=GPSConfig(rate_hz=1.0),
        seed=123,
    )
    ds1 = generate_sensor_data({"trajectory": traj_rows}, config=noisy_cfg)
    ds2 = generate_sensor_data({"trajectory": traj_rows}, config=noisy_cfg)
    assert np.array_equal(ds1.acc_abf, ds2.acc_abf)
    assert np.array_equal(ds1.gyr_abf, ds2.gyr_abf)
    assert np.max(np.abs(ds1.gyr_abf)) <= 0.05 + 1e-12
    # Turn-on bias is actually applied (non-zero mean offset)
    assert not np.allclose(ds1.realization.acc_zero_offset, 0.0)

    csv_path, meta_path = save_sensor_data(ds1, tmp_path / "sensors.csv")
    assert csv_path.is_file() and meta_path.is_file()
    header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert "n,e,d,vn,ve,vd" in header


def test_prediction_loader_and_metrics(tmp_path) -> None:
    from planesynth import (
        evaluate_prediction_metrics,
        load_trajectory_prediction,
        prediction_to_payload,
    )

    # NED CSV with full covariance
    ned_csv = tmp_path / "pred_ned.csv"
    ned_csv.write_text(
        "# frame: ned\n"
        "t,n,e,d,cov_nn,cov_ee,cov_dd,cov_ne,cov_nd,cov_ed\n"
        "0.0,10.0,20.0,-30.0,4.0,9.0,16.0,0.5,-0.2,0.3\n"
        "1.0,12.0,25.0,-32.0,4.0,9.0,16.0,0.5,-0.2,0.3\n",
        encoding="utf-8",
    )
    pred = load_trajectory_prediction(ned_csv)
    assert pred.source_frame == "ned"
    # NED (10, 20, -30) -> ENU (20, 10, 30)
    assert np.allclose(pred.pos_enu[0], [20.0, 10.0, 30.0])
    # P_enu = T P_ned T^T: xx=ee=9, yy=nn=4, zz=dd=16, xy=ne=0.5, xz=-ed=-0.3, yz=-nd=0.2
    expected_cov = np.array([[9.0, 0.5, -0.3], [0.5, 4.0, 0.2], [-0.3, 0.2, 16.0]])
    assert np.allclose(pred.cov_enu[0], expected_cov, atol=1e-6)

    payload = prediction_to_payload(pred)
    assert len(payload["t"]) == 2
    assert len(payload["cov"][0]) == 6

    # Exact match -> 0 RMSE and 100% within 1-sigma
    metrics = evaluate_prediction_metrics(pred.t, pred.pos_enu, pred)
    assert np.isclose(metrics["rmse_3d"], 0.0, atol=1e-9)
    assert np.isclose(metrics["pct_within_1sigma"], 100.0)

    # JSON format with diagonal std
    json_path = tmp_path / "pred.json"
    json_path.write_text(
        '{"frame":"enu","t":[0.0,1.0],"pos":[[0,0,0],[1,2,3]],"std":[[1,2,3],[1,2,3]]}',
        encoding="utf-8",
    )
    pred_j = load_trajectory_prediction(json_path)
    assert np.allclose(np.diag(pred_j.cov_enu[0]), [1.0, 4.0, 9.0])


def test_named_session_saving_and_prediction_view_only_mode(tmp_path) -> None:
    # Create a valid saved session
    sess_dir = tmp_path / "sessions"
    save_session(
        sess_dir / "flight_alpha",
        trajectory_rows=[
            {"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
            {"t": 0.2, "x": 1.0, "y": 0.0, "z": 0.0, "vx": 5.0, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
        ],
        command_rows=[
            {"t": 0.0, "thrust_pct": 80.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
            {"t": 0.2, "thrust_pct": 80.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
        ],
        config={"params": {"mass": 12.0}},
    )
    pred_csv = tmp_path / "pred.csv"
    pred_csv.write_text(
        "t,x,y,z,std_x,std_y,std_z\n"
        "0.0,0.1,0.0,0.0,1.0,1.0,1.0\n"
        "0.2,1.2,0.1,0.0,1.2,1.2,1.2\n",
        encoding="utf-8",
    )

    # Normal mode: prediction inactive, UI has inpSessionName
    app_normal = create_app(sessions_dir=sess_dir)
    c_norm = TestClient(app_normal)
    assert "inpSessionName" in c_norm.get("/").text
    norm_pred = c_norm.get("/api/prediction").json()
    assert norm_pred["active"] is False
    assert norm_pred["mode"] == "realtime"

    # Validation mode with pre-selected (unlocked) session
    save_session(
        sess_dir / "flight_beta",
        trajectory_rows=[
            {"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
            {"t": 0.2, "x": 0.5, "y": 0.0, "z": 0.0, "vx": 2.5, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
        ],
        command_rows=[
            {"t": 0.0, "thrust_pct": 50.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
            {"t": 0.2, "thrust_pct": 50.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
        ],
        config={"params": {"mass": 15.0}},
    )
    app_pred = create_app(
        sessions_dir=sess_dir,
        initial_mode="validation",
        prediction_path=pred_csv,
        initial_session="flight_alpha",
    )
    c_pred = TestClient(app_pred)
    pdata = c_pred.get("/api/prediction").json()
    assert pdata["active"] is True
    assert pdata["view_only"] is True
    assert pdata["selected_session"] == "flight_alpha"
    assert pdata["locked_session"] is None
    assert len(pdata["prediction"]["t"]) == 2
    assert c_pred.post("/api/state", json={"params": {}}).status_code == 403

    with c_pred.websocket_connect("/ws") as ws:
        # Auto-loads pre-selected session immediately
        m1 = ws.receive_json()
        assert m1.get("type") == "session_loaded"
        assert m1.get("name") == "flight_alpha"
        tel0 = ws.receive_json()
        assert tel0["view_only"] is True
        assert tel0["mode"] == "validation"
        assert tel0["replaying"] is True
        assert tel0["missing_reason"] is None

        # Mutating actions are rejected in view-only mode
        ws.send_json({"params": {"mass": 99.0}})
        err_msg = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "error":
                err_msg = m
                break
        assert err_msg is not None

        # Reset restarts current session instead of erroring
        ws.send_json({"reset": True})
        restarted = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "session_loaded":
                restarted = m
                break
        assert restarted is not None and restarted["name"] == "flight_alpha"

        # Switching to another session is allowed (no lock)
        ws.send_json({"select_session": "flight_beta"})
        switched = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "session_loaded" and m.get("name") == "flight_beta":
                switched = m
                break
        assert switched is not None

        # Pause is allowed
        ws.send_json({"paused": True})
        paused_seen = False
        for _ in range(10):
            m = ws.receive_json()
            if m.get("paused") is True:
                paused_seen = True
                break
        assert paused_seen

    # Validation mode without session starts paused with missing_reason
    app_pred_free = create_app(sessions_dir=sess_dir, prediction_path=pred_csv)
    c_free = TestClient(app_pred_free)
    assert c_free.get("/api/prediction").json()["locked_session"] is None
    with c_free.websocket_connect("/ws") as ws:
        tel0 = ws.receive_json()
        assert tel0["view_only"] is True
        assert tel0["paused"] is True
        assert tel0["missing_reason"] == "Select a session"
        ws.send_json({"replay_session": "flight_alpha"})
        loaded = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "session_loaded":
                loaded = m
                break
        assert loaded is not None and loaded["name"] == "flight_alpha"

    # Replay mode without session starts paused with missing_reason
    app_rep_empty = create_app(sessions_dir=sess_dir, initial_mode="replay")
    with TestClient(app_rep_empty).websocket_connect("/ws") as ws:
        tel0 = ws.receive_json()
        assert tel0["mode"] == "replay"
        assert tel0["view_only"] is True
        assert tel0["paused"] is True
        assert tel0["missing_reason"] == "Select a session to replay"


def test_cli_trajectory_prediction_parser() -> None:
    from main import build_parser

    parser = build_parser()
    a0 = parser.parse_args(["--mode", "realtime"])
    assert a0.mode == "realtime"
    assert a0.replay is None
    assert a0.validation is None

    a1 = parser.parse_args(["--mode", "realtime", "--replay"])
    assert a1.replay == ""

    a2 = parser.parse_args(["--mode", "realtime", "--replay", "my_session"])
    assert a2.replay == "my_session"

    a3 = parser.parse_args(["--mode", "realtime", "--validation"])
    assert a3.validation == []

    a4 = parser.parse_args(["--mode", "realtime", "--validation", "pred.csv"])
    assert a4.validation == ["pred.csv"]

    a5 = parser.parse_args(["--mode", "realtime", "--validation", "pred.csv", "my_session"])
    assert a5.validation == ["pred.csv", "my_session"]


def test_unified_mode_switching_and_external_uploads(tmp_path) -> None:
    sess_dir = tmp_path / "sessions"
    save_session(
        sess_dir / "saved_one",
        trajectory_rows=[
            {"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
            {"t": 0.2, "x": 1.0, "y": 0.0, "z": 0.0, "vx": 5.0, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
        ],
        command_rows=[
            {"t": 0.0, "thrust_pct": 60.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
            {"t": 0.2, "thrust_pct": 60.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
        ],
        config={"params": {"mass": 18.5}},
    )

    state_file = tmp_path / "sim_state.json"
    app = create_app(sessions_dir=sess_dir, state_path=state_file)
    client = TestClient(app)

    # External trajectory-only CSV (no params, no attitude, no aero)
    ext_csv = (
        "t,x,y,z\n"
        "10.0,0.0,0.0,5.0\n"
        "10.2,2.0,0.0,5.2\n"
        "10.4,4.0,0.5,5.5\n"
    )
    up_sess = client.post(
        "/api/external/session",
        json={"name": "ext_traj.csv", "files": {"ext_traj.csv": ext_csv}},
    )
    assert up_sess.status_code == 200
    ext_body = up_sess.json()
    assert ext_body["ok"] is True
    assert ext_body["capabilities"] == {
        "has_params": False,
        "has_attitude": False,
        "has_aero": False,
        "has_commands": False,
    }
    ext_id = ext_body["id"]

    # External prediction upload
    pred_csv = (
        "t,x,y,z,std_x,std_y,std_z\n"
        "10.0,0.1,0.0,5.0,1.0,1.0,1.0\n"
        "10.4,3.8,0.4,5.4,1.2,1.2,1.2\n"
    )
    up_pred = client.post(
        "/api/external/prediction",
        json={"filename": "ext_pred.csv", "content": pred_csv},
    )
    assert up_pred.status_code == 200
    assert up_pred.json()["ok"] is True
    assert up_pred.json()["file"] == "ext_pred.csv"

    with client.websocket_connect("/ws") as ws:
        tel0 = ws.receive_json()
        assert tel0["mode"] == "realtime"
        # Edit realtime mass
        ws.send_json({"params": {"mass": 22.0}})
        # Switch to replay
        ws.send_json({"set_mode": "replay"})
        mode_msg = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "mode_changed":
                mode_msg = m
                break
        assert mode_msg is not None and mode_msg["mode"] == "replay"
        assert client.post("/api/state", json={"params": {}}).status_code == 403

        # Load external trajectory-only session in replay mode
        ws.send_json({"select_session": ext_id})
        loaded = None
        ext_tel = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "session_loaded":
                loaded = m
            elif loaded is not None and "t" in m:
                ext_tel = m
                break
        assert loaded is not None and loaded["capabilities"]["has_params"] is False
        assert ext_tel is not None and np.isclose(ext_tel["t"], 10.0)

        # Switch to validation with both session and prediction present
        ws.send_json({"set_mode": "validation"})
        val_loaded = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "session_loaded" and m.get("mode") == "validation":
                val_loaded = m
                break
        assert val_loaded is not None and val_loaded["missing_reason"] is None

        # Load saved session (with commands) and verify has_commands is True
        ws.send_json({"select_session": "saved_one"})
        saved_loaded = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "session_loaded" and m.get("name") == "saved_one":
                saved_loaded = m
                break
        assert saved_loaded is not None and saved_loaded["capabilities"]["has_commands"] is True

        # Switch back to realtime: restores edited mass=22.0 and re-enables state saving
        ws.send_json({"set_mode": "realtime"})
        rt_msg = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "mode_changed" and m.get("mode") == "realtime":
                rt_msg = m
                break
        assert rt_msg is not None
        assert np.isclose(rt_msg["params"]["mass"], 22.0)
        assert client.post("/api/state", json={"params": {"mass": 22.0}}).status_code == 200


def test_time_scale_validation_and_ws_controls(tmp_path) -> None:
    from planesynth.realtime import _parse_time_scale

    # Validation and clamping
    for invalid in (True, False, None, "bad", float("nan"), float("inf"), float("-inf"), 0, 0.0, -1.5):
        assert _parse_time_scale(invalid) is None
    assert _parse_time_scale(0.05) == 0.25
    assert _parse_time_scale(20.0) == 8.0
    for preset in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        assert _parse_time_scale(preset) == preset

    # Create a short saved session (0.2s) for replay tests
    sess_dir = tmp_path / "sessions"
    save_session(
        sess_dir / "short_run",
        trajectory_rows=[
            {"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
            {"t": 0.2, "x": 1.0, "y": 0.0, "z": 0.0, "vx": 5.0, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
        ],
        command_rows=[
            {"t": 0.0, "thrust_pct": 80.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
            {"t": 0.2, "thrust_pct": 80.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
        ],
        config={"params": {"mass": 12.0}},
    )
    pred_csv = tmp_path / "pred.csv"
    pred_csv.write_text(
        "t,x,y,z,std_x,std_y,std_z\n"
        "0.0,0.1,0.0,0.0,1.0,1.0,1.0\n"
        "0.2,1.2,0.1,0.0,1.2,1.2,1.2\n",
        encoding="utf-8",
    )

    # HTML smoke checks
    app_norm = create_app(sessions_dir=sess_dir)
    c_norm = TestClient(app_norm)
    html = c_norm.get("/").text
    assert "speed-bar" in html
    assert "data-speed" in html
    assert "speedBadge" in html
    assert "PlaneSynth" not in html

    # Realtime WS: set 4x, observe samples, reset back to 1x
    with c_norm.websocket_connect("/ws") as ws:
        init_tel = ws.receive_json()
        assert np.isclose(init_tel["time_scale"], 1.0)

        ws.send_json({"time_scale": 4.0})
        saw_4x = False
        saw_samples = False
        for _ in range(10):
            m = ws.receive_json()
            if "t" in m and np.isclose(m.get("time_scale", 0.0), 4.0):
                saw_4x = True
                if isinstance(m.get("samples"), list) and len(m["samples"]) >= 1:
                    saw_samples = True
                    break
        assert saw_4x
        assert saw_samples

        ws.send_json({"reset": True})
        reset_ok = False
        for _ in range(10):
            m = ws.receive_json()
            if m.get("t") == 0.0 and np.isclose(m.get("time_scale", 0.0), 1.0):
                reset_ok = True
                break
        assert reset_ok

    # Prediction (view-only) WS: time_scale allowed, replay resets to 1x, natural end resets to 1x
    app_pred = create_app(
        sessions_dir=sess_dir,
        prediction_path=pred_csv,
        prediction_session="short_run",
    )
    c_pred = TestClient(app_pred)
    with c_pred.websocket_connect("/ws") as ws:
        loaded = ws.receive_json()
        assert loaded.get("type") == "session_loaded"
        assert np.isclose(loaded.get("time_scale", 0.0), 1.0)
        tel0 = ws.receive_json()
        assert np.isclose(tel0["time_scale"], 1.0)

        ws.send_json({"time_scale": 2.0})
        saw_2x = False
        saw_end_reset = False
        for _ in range(30):
            m = ws.receive_json()
            assert m.get("type") != "error"
            if "t" in m and np.isclose(m.get("time_scale", 0.0), 2.0):
                saw_2x = True
            if saw_2x and m.get("replaying") is False and m.get("paused") is True:
                assert np.isclose(m.get("time_scale", 0.0), 1.0)
                saw_end_reset = True
                break
        assert saw_2x
        assert saw_end_reset

        # Starting a new replay while at non-1x speed resets back to 1x
        ws.send_json({"time_scale": 4.0})
        for _ in range(10):
            m = ws.receive_json()
            if "t" in m and np.isclose(m.get("time_scale", 0.0), 4.0):
                break
        ws.send_json({"replay_session": "short_run"})
        reloaded = None
        for _ in range(10):
            m = ws.receive_json()
            if m.get("type") == "session_loaded":
                reloaded = m
                break
        assert reloaded is not None
        assert np.isclose(reloaded.get("time_scale", 0.0), 1.0)


def test_time_scale_physics_and_prediction_determinism(tmp_path) -> None:
    from planesynth.prediction import evaluate_prediction_metrics, load_trajectory_prediction

    sess_dir = tmp_path / "sessions"
    save_session(
        sess_dir / "det_run",
        trajectory_rows=[
            {"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
            {"t": 0.4, "x": 2.0, "y": 0.0, "z": 0.0, "vx": 10.0, "vy": 0.0, "vz": 0.0,
             "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 90.0, "qw": 0.7071, "qx": 0.0, "qy": 0.0, "qz": 0.7071},
        ],
        command_rows=[
            {"t": 0.0, "thrust_pct": 85.0, "elevator_pct": 0.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
            {"t": 0.2, "thrust_pct": 90.0, "elevator_pct": 5.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
            {"t": 0.4, "thrust_pct": 70.0, "elevator_pct": -2.0, "aileron_pct": 0.0, "rudder_pct": 0.0},
        ],
        config={"params": {"mass": 12.0}},
    )
    pred_csv = tmp_path / "pred_det.csv"
    pred_csv.write_text(
        "t,x,y,z,std_x,std_y,std_z\n"
        "0.0,0.05,0.0,0.0,0.8,0.8,0.8\n"
        "0.2,0.4,0.05,0.0,1.0,1.0,1.0\n"
        "0.4,1.2,0.1,0.0,1.2,1.2,1.2\n",
        encoding="utf-8",
    )
    pred = load_trajectory_prediction(pred_csv)

    def _run_replay_at(speed: float) -> tuple[np.ndarray, np.ndarray]:
        app = create_app(
            sessions_dir=sess_dir,
            prediction_path=pred_csv,
            prediction_session="det_run",
        )
        client = TestClient(app)
        ts: list[float] = []
        positions: list[list[float]] = []
        last_t = -1.0
        with client.websocket_connect("/ws") as ws:
            _ = ws.receive_json()  # session_loaded
            tel0 = ws.receive_json()
            ts.append(float(tel0["t"]))
            positions.append(list(tel0["pos"]))
            last_t = float(tel0["t"])

            ws.send_json({"time_scale": speed})
            for _ in range(120):
                m = ws.receive_json()
                if "t" not in m:
                    continue
                for s in m.get("samples", []) + [m]:
                    st = float(s["t"])
                    if st > last_t + 1e-6:
                        ts.append(st)
                        positions.append(list(s["pos"]))
                        last_t = st
                if m.get("replaying") is False and m.get("paused") is True:
                    break
        return np.asarray(ts, dtype=float), np.asarray(positions, dtype=float)

    runs = {spd: _run_replay_at(spd) for spd in (0.5, 1.0, 4.0)}
    t_ref, p_ref = runs[1.0]
    m_ref = evaluate_prediction_metrics(t_ref, p_ref, pred)

    for spd in (0.5, 4.0):
        t_cur, p_cur = runs[spd]
        assert len(t_cur) == len(t_ref)
        assert np.allclose(t_cur, t_ref, atol=1e-9)
        assert np.allclose(p_cur, p_ref, atol=1e-9)
        m_cur = evaluate_prediction_metrics(t_cur, p_cur, pred)
        assert m_cur["samples"] == m_ref["samples"]
        assert np.isclose(m_cur["rmse_3d"], m_ref["rmse_3d"], atol=1e-12)
        assert np.isclose(m_cur["pct_within_2sigma"], m_ref["pct_within_2sigma"], atol=1e-12)


def test_physics_vertical_pitch_no_singularity() -> None:
    def _check_vertical_sweep(pitch_rate_rad_s: float, target_sign: float) -> None:
        sim = FlightSimulator(
            AircraftParams(),
            AircraftState.from_cruise(altitude=120.0, speed=35.0, heading_deg=90.0, pitch_deg=0.0),
        )
        # Pitch steadily through +90 deg or -90 deg via quaternion integration
        dt = 0.01
        prev_fwd = np.asarray(sim.telemetry()["forward"], dtype=float)
        prev_right = np.asarray(sim.telemetry()["right"], dtype=float)
        prev_up = np.asarray(sim.telemetry()["up"], dtype=float)
        reached_vertical = False
        overshot_vertical = False

        for _ in range(250):
            sim.state.omega = np.array([0.0, pitch_rate_rad_s, 0.0], dtype=float)
            sim.step(ControlCommand(thrust_pct=60.0), dt=dt)
            tel = sim.telemetry()
            fwd = np.asarray(tel["forward"], dtype=float)
            right = np.asarray(tel["right"], dtype=float)
            up = np.asarray(tel["up"], dtype=float)

            for vec in (fwd, right, up):
                assert np.all(np.isfinite(vec))
                assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-6)
            assert np.isclose(np.dot(fwd, right), 0.0, atol=1e-6)
            assert np.isclose(np.dot(fwd, up), 0.0, atol=1e-6)
            assert np.isclose(np.dot(right, up), 0.0, atol=1e-6)

            assert np.linalg.norm(fwd - prev_fwd) < 0.08
            assert np.linalg.norm(right - prev_right) < 0.08
            assert np.linalg.norm(up - prev_up) < 0.08

            if target_sign * fwd[2] > 0.99:
                reached_vertical = True
            if reached_vertical and fwd[0] < -0.1:
                overshot_vertical = True

            prev_fwd, prev_right, prev_up = fwd, right, up

        assert reached_vertical
        assert overshot_vertical

    _check_vertical_sweep(pitch_rate_rad_s=1.2, target_sign=1.0)
    _check_vertical_sweep(pitch_rate_rad_s=-1.2, target_sign=-1.0)


def test_follow_camera_vertical_continuity() -> None:
    import shutil
    import subprocess

    app = create_app()
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "stepFollowYaw" in html
    assert "updateFollowHeadingYaw" in html

    node = shutil.which("node")
    assert node is not None, "node is required to run JS follow camera continuity tests"

    start = html.index("  function wrapAnglePi(")
    end = html.index("  function updateFollowHeadingYaw(")
    snippet = html[start:end]

    js_harness = snippet + r"""
const dt = 1 / 60;
const MAX_YAW_RATE = 2.4;

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

function runSequence(seq) {
  let yaw = null;
  let turnDir = 1;
  const out = [];
  for (const s of seq) {
    const r = stepFollowYaw(yaw, turnDir, s.forward, s.right, s.dt ?? dt);
    yaw = r.yaw;
    turnDir = r.turnDir;
    out.push({ yaw, turnDir });
  }
  return out;
}

function pitchForward(pitchDeg, fy = 0) {
  const rad = pitchDeg * Math.PI / 180;
  return [Math.cos(rad), fy, Math.sin(rad)];
}

// 1. Vertical up overshoot & return (0 -> 95 -> 85 -> 0) with ±1e-4 lateral perturbation
{
  const pitches = [];
  for (let p = 0; p <= 95; p += 1) pitches.push(p);
  for (let p = 94; p >= 85; p -= 1) pitches.push(p);
  for (let p = 86; p <= 95; p += 1) pitches.push(p);
  for (let p = 94; p >= 0; p -= 1) pitches.push(p);
  const seq = pitches.map((p, i) => ({
    forward: pitchForward(p, (i % 2 === 0 ? 1e-4 : -1e-4)),
    right: [0, -1, 0],
  }));
  const res = runSequence(seq);
  let maxStep = 0;
  let maxExcursion = 0;
  for (let i = 0; i < res.length; i++) {
    maxExcursion = Math.max(maxExcursion, Math.abs(wrapAnglePi(res[i].yaw)));
    if (i > 0) {
      maxStep = Math.max(maxStep, Math.abs(wrapAnglePi(res[i].yaw - res[i - 1].yaw)));
    }
  }
  assert(maxStep < 0.05, `vertical up maxStep too large: ${maxStep}`);
  assert(maxExcursion < 0.05, `vertical up maxExcursion too large: ${maxExcursion}`);
}

// 2. Vertical down overshoot & return (0 -> -95 -> -85 -> 0) with ±1e-4 lateral perturbation
{
  const pitches = [];
  for (let p = 0; p >= -95; p -= 1) pitches.push(p);
  for (let p = -94; p <= -85; p += 1) pitches.push(p);
  for (let p = -86; p >= -95; p -= 1) pitches.push(p);
  for (let p = -94; p <= 0; p += 1) pitches.push(p);
  const seq = pitches.map((p, i) => ({
    forward: pitchForward(p, (i % 2 === 0 ? 1e-4 : -1e-4)),
    right: [0, -1, 0],
  }));
  const res = runSequence(seq);
  let maxStep = 0;
  let maxExcursion = 0;
  for (let i = 0; i < res.length; i++) {
    maxExcursion = Math.max(maxExcursion, Math.abs(wrapAnglePi(res[i].yaw)));
    if (i > 0) {
      maxStep = Math.max(maxStep, Math.abs(wrapAnglePi(res[i].yaw - res[i - 1].yaw)));
    }
  }
  assert(maxStep < 0.05, `vertical down maxStep too large: ${maxStep}`);
  assert(maxExcursion < 0.05, `vertical down maxExcursion too large: ${maxExcursion}`);
}

// 3. 180-deg heading reversal through vertical (Split-S / Immelmann) with exact fy = 0
{
  const seq = [];
  for (let p = 0; p <= 180; p += 1.5) {
    seq.push({ forward: pitchForward(p, 0), right: [0, -1, 0] });
  }
  for (let i = 0; i < 180; i++) {
    seq.push({ forward: pitchForward(180, 0), right: [0, -1, 0] });
  }
  const res = runSequence(seq);
  let sign = 0;
  for (let i = 1; i < res.length; i++) {
    const d = wrapAnglePi(res[i].yaw - res[i - 1].yaw);
    assert(Math.abs(d) <= MAX_YAW_RATE * dt + 1e-6, `reversal step exceeded cap: ${d}`);
    if (Math.abs(d) > 1e-6) {
      const s = d > 0 ? 1 : -1;
      if (sign === 0) sign = s;
      else assert(s === sign, `reversal jittered direction at step ${i}: ${d}`);
    }
  }
  const finalErr = Math.abs(wrapAnglePi(res[res.length - 1].yaw - Math.PI));
  assert(finalErr < 0.05, `reversal did not converge to PI: err=${finalErr}`);
}

// 4. Normal level 360-deg turn
{
  const seq = [];
  for (let i = 0; i <= 240; i++) {
    const ang = (i / 240) * Math.PI * 2;
    seq.push({ forward: [Math.cos(ang), Math.sin(ang), 0], right: [Math.sin(ang), -Math.cos(ang), 0] });
  }
  for (let i = 0; i < 60; i++) {
    seq.push({ forward: [1, 0, 0], right: [0, -1, 0] });
  }
  const res = runSequence(seq);
  for (let i = 1; i < res.length; i++) {
    const d = Math.abs(wrapAnglePi(res[i].yaw - res[i - 1].yaw));
    assert(d <= MAX_YAW_RATE * dt + 1e-6, `turn step too large at ${i}: ${d}`);
  }
  const finalErr = Math.abs(wrapAnglePi(res[res.length - 1].yaw));
  assert(finalErr < 0.05, `turn did not converge to final heading: err=${finalErr}`);
}

// 5. Paused (dt = 0): initializes on first sample and holds strictly constant thereafter
{
  const seq = [
    { forward: [0, 1, 0], right: [1, 0, 0], dt: 0 },
    { forward: [1, 0, 0], right: [0, -1, 0], dt: 0 },
    { forward: [-1, 0, 0], right: [0, 1, 0], dt: 0 },
  ];
  const res = runSequence(seq);
  const initExpected = Math.PI / 2;
  assert(Math.abs(wrapAnglePi(res[0].yaw - initExpected)) < 1e-9, `paused init wrong: ${res[0].yaw}`);
  assert(res[1].yaw === res[0].yaw && res[2].yaw === res[0].yaw, "paused yaw drifted");
}

console.log("OK");
"""
    proc = subprocess.run([node, "-e", js_harness], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"JS harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_minimap_helpers_and_markup() -> None:
    import re
    import shutil
    import subprocess

    app = create_app()
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text

    for token in (
        "minimapCanvas",
        "btnMinimapZoomIn",
        "btnMinimapZoomOut",
        "btnMinimapOrient",
        "drawMinimap",
        "worldToMinimap",
        "horizontalCovEllipse2D",
    ):
        assert token in html
    assert "PlaneSynth" not in html

    # Verify minimap section is visible in all modes (not restricted to sim-only or pred-only)
    m = re.search(r'<div class="([^"]*minimap-section[^"]*)"', html)
    assert m is not None
    classes = set(m.group(1).split())
    assert "sim-only" not in classes
    assert "pred-only" not in classes

    node = shutil.which("node")
    assert node is not None, "node is required to run JS minimap helper tests"

    start = html.index("  function clampMinimapSpan(")
    end = html.index("  function syncMinimapUI(")
    snippet = html[start:end]

    js_harness = (
        """
const MINIMAP_MIN_SPAN = 30;
const MINIMAP_MAX_SPAN = 5000;
const MINIMAP_DEFAULT_SPAN = 250;
"""
        + snippet
        + r"""
function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}
function near(a, b, tol = 1e-6) {
  return Math.abs(a - b) <= tol;
}

// clampMinimapSpan
assert(clampMinimapSpan(5) === 30, "clamp min failed");
assert(clampMinimapSpan(99999) === 5000, "clamp max failed");
assert(clampMinimapSpan(NaN) === 250, "clamp NaN failed");
assert(clampMinimapSpan(Infinity) === 250, "clamp Infinity failed");
assert(clampMinimapSpan(400) === 400, "clamp passthrough failed");

// worldToMinimap: center
{
  const [sx, sy] = worldToMinimap(10, 20, 10, 20, 200, 100, 0);
  assert(near(sx, 100) && near(sy, 100), `center wrong: ${sx}, ${sy}`);
}
// worldToMinimap: North-Up (+X East right, +Y North up)
{
  const [ex, ey] = worldToMinimap(25, 0, 0, 0, 200, 100, 0);
  assert(near(ex, 150) && near(ey, 100), `east wrong: ${ex}, ${ey}`);
  const [nx, ny] = worldToMinimap(0, 25, 0, 0, 200, 100, 0);
  assert(near(nx, 100) && near(ny, 50), `north wrong: ${nx}, ${ny}`);
}
// worldToMinimap: Track-Up facing East (headingRad = PI/2, mapRot = -PI/2)
{
  const rot = -Math.PI / 2;
  const [ax, ay] = worldToMinimap(25, 0, 0, 0, 200, 100, rot); // ahead (East) -> straight up
  assert(near(ax, 100) && near(ay, 50), `track-up ahead wrong: ${ax}, ${ay}`);
  const [rx, ry] = worldToMinimap(0, -25, 0, 0, 200, 100, rot); // right (South) -> screen right
  assert(near(rx, 150) && near(ry, 100), `track-up right wrong: ${rx}, ${ry}`);
  const [lx, ly] = worldToMinimap(0, 25, 0, 0, 200, 100, rot); // left (North) -> screen left
  assert(near(lx, 50) && near(ly, 100), `track-up north wrong: ${lx}, ${ly}`);
}

// chooseMinimapGridStep
{
  const spans = [30, 250, 1000, 5000];
  let prev = 0;
  for (const sp of spans) {
    const st = chooseMinimapGridStep(sp, 300);
    assert(st >= prev, `grid step not monotonic: ${st} < ${prev}`);
    if (sp < 5000) {
      assert(st * (300 / sp) >= 32, `grid step too dense for span ${sp}: ${st}`);
    }
    prev = st;
  }
}

// chooseMinimapScaleBar
{
  const sbM = chooseMinimapScaleBar(250, 300);
  assert(sbM.px > 0 && Number.isFinite(sbM.px), "scale bar px invalid");
  assert(sbM.label.endsWith(" m"), `expected meter label, got ${sbM.label}`);
  const sbKm = chooseMinimapScaleBar(5000, 300);
  assert(sbKm.px > 0 && Number.isFinite(sbKm.px), "km scale bar px invalid");
  assert(sbKm.label.endsWith(" km"), `expected km label, got ${sbKm.label}`);
}

// horizontalCovEllipse2D
{
  const iso = horizontalCovEllipse2D([4, 4, 9, 0, 0, 0], 2);
  assert(near(iso.rMajor, 4) && near(iso.rMinor, 4), `isotropic ellipse wrong: ${JSON.stringify(iso)}`);
  const corr = horizontalCovEllipse2D([2, 2, 1, 1, 0, 0], 1);
  assert(near(corr.rMajor, Math.sqrt(3)) && near(corr.rMinor, 1), `corr radii wrong: ${JSON.stringify(corr)}`);
  assert(near(corr.canvasAngle, -Math.PI / 4), `corr angle wrong: ${corr.canvasAngle}`);
}

console.log("OK");
"""
    )
    proc = subprocess.run([node, "-e", js_harness], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"JS minimap harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_altimeter_helpers_and_instrument_layout() -> None:
    import re
    import shutil
    import subprocess

    app = create_app()
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text

    for token in (
        "drawAltimeterBar",
        "altimeterScaleAtIndex",
        "chooseAltimeterScaleIndex",
        "altimeterTickStep",
        "formatAltimeterTick",
        "formatAltimeterReadout",
        "stepAltimeterDisplayScale",
    ):
        assert token in html
    assert "PlaneSynth" not in html

    # Verify left-to-right instrument ordering in drawInstruments
    fn_start = html.index("  function drawInstruments(")
    fn_end = html.index("  let lastFrameTime =", fn_start)
    draw_fn = html[fn_start:fn_end]

    def _x_pos(call_name: str) -> float:
        m = re.search(rf"{call_name}\(\s*instCtx\s*,\s*([0-9.]+)", draw_fn)
        assert m is not None, f"Missing call to {call_name} in drawInstruments"
        return float(m.group(1))

    alt_x = _x_pos("drawAltimeterBar")
    horizon_x = _x_pos("drawHorizonIndicator")
    heading_x = _x_pos("drawHeadingIndicator")
    airspeed_x = _x_pos("drawAirspeedIndicator")
    vs_x = _x_pos("drawVerticalSpeedBar")
    assert alt_x < horizon_x < heading_x < airspeed_x < vs_x, (
        f"Unexpected instrument order: alt={alt_x}, horizon={horizon_x}, "
        f"heading={heading_x}, airspeed={airspeed_x}, vs={vs_x}"
    )
    assert re.search(r'drawVerticalSpeedBar\([^)]*"right"\s*\)', draw_fn) is not None

    node = shutil.which("node")
    assert node is not None, "node is required to run JS altimeter helper tests"

    start = html.index("  function altimeterScaleAtIndex(")
    end = html.index("  function drawAltimeterBar(")
    snippet = html[start:end]

    js_harness = (
        snippet
        + r"""
function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}
function near(a, b, tol = 1e-6) {
  return Math.abs(a - b) <= tol;
}

// altimeterScaleAtIndex 1-2-5 progression starting at 5 m
const expectedScales = [5, 10, 20, 50, 100, 200, 500, 1000, 2000];
for (let i = 0; i < expectedScales.length; i++) {
  assert(altimeterScaleAtIndex(i) === expectedScales[i], `scale[${i}] wrong: ${altimeterScaleAtIndex(i)}`);
}
assert(altimeterScaleAtIndex(-5) === 5, "negative index should clamp to 5");
assert(altimeterScaleAtIndex(NaN) === 5, "NaN index should clamp to 5");

// chooseAltimeterScaleIndex initial selection
assert(chooseAltimeterScaleIndex(0, null) === 0, "0m init should select 5m");
assert(chooseAltimeterScaleIndex(4.0, null) === 0, "4m init should select 5m");
assert(chooseAltimeterScaleIndex(4.5, null) === 1, "4.5m init should select 10m");
assert(chooseAltimeterScaleIndex(30, null) === 3, "30m init should select 50m");
assert(chooseAltimeterScaleIndex(-10, null) === 0, "negative alt should clamp to 0 -> 5m");
assert(chooseAltimeterScaleIndex(NaN, null) === 0, "NaN alt should clamp to 0 -> 5m");

// Hysteresis deadbands
assert(chooseAltimeterScaleIndex(4.4, 0) === 0, "4.4m at idx 0 should hold 5m");
assert(chooseAltimeterScaleIndex(4.6, 0) === 1, "4.6m at idx 0 should zoom out to 10m");
assert(chooseAltimeterScaleIndex(4.2, 1) === 1, "4.2m at idx 1 should hold 10m in deadband");
assert(chooseAltimeterScaleIndex(3.8, 1) === 0, "3.8m at idx 1 should zoom in to 5m for landing");
assert(chooseAltimeterScaleIndex(8.5, 1) === 1, "8.5m at idx 1 should hold 10m");
assert(chooseAltimeterScaleIndex(9.2, 1) === 2, "9.2m at idx 1 should zoom out to 20m");
assert(chooseAltimeterScaleIndex(8.2, 2) === 2, "8.2m at idx 2 should hold 20m in deadband");
assert(chooseAltimeterScaleIndex(7.5, 2) === 1, "7.5m at idx 2 should zoom in to 10m");

// altimeterTickStep (4 intervals for 20/200/2000, 5 for others)
assert(altimeterTickStep(5) === 1, "step(5) wrong");
assert(altimeterTickStep(10) === 2, "step(10) wrong");
assert(altimeterTickStep(20) === 5, "step(20) wrong");
assert(altimeterTickStep(50) === 10, "step(50) wrong");
assert(altimeterTickStep(100) === 20, "step(100) wrong");
assert(altimeterTickStep(200) === 50, "step(200) wrong");
assert(altimeterTickStep(500) === 100, "step(500) wrong");
assert(altimeterTickStep(1000) === 200, "step(1000) wrong");
assert(altimeterTickStep(2000) === 500, "step(2000) wrong");

// formatAltimeterTick
assert(formatAltimeterTick(0) === "0", "tick 0 wrong");
assert(formatAltimeterTick(5) === "5", "tick 5 wrong");
assert(formatAltimeterTick(500) === "500", "tick 500 wrong");
assert(formatAltimeterTick(1000) === "1k", "tick 1000 wrong");
assert(formatAltimeterTick(1500) === "1.5k", "tick 1500 wrong");
assert(formatAltimeterTick(2000) === "2k", "tick 2000 wrong");

// formatAltimeterReadout
assert(formatAltimeterReadout(-2) === "ALT 0.0m", "negative readout wrong");
assert(formatAltimeterReadout(3.4) === "ALT 3.4m", "low alt readout wrong");
assert(formatAltimeterReadout(99.9) === "ALT 99.9m", "sub-100 readout wrong");
assert(formatAltimeterReadout(123.4) === "ALT 123m", "cruise readout wrong");
assert(formatAltimeterReadout(1250) === "ALT 1.25k", "km readout wrong");

// stepAltimeterDisplayScale smooth convergence and large-jump snap
{
  assert(stepAltimeterDisplayScale(null, 10, 0.016) === 10, "null display should snap");
  assert(stepAltimeterDisplayScale(5, 50, 0.016) === 50, "large jump (>3x) should snap");
  assert(stepAltimeterDisplayScale(50, 5, 0.016) === 5, "large drop (<1/3x) should snap");
  let d = 5;
  for (let i = 0; i < 40; i++) {
    const next = stepAltimeterDisplayScale(d, 10, 0.033);
    assert(next >= d && next <= 10, `non-monotonic upward step: ${d} -> ${next}`);
    d = next;
  }
  assert(near(d, 10, 0.01), `did not converge upward: ${d}`);
  for (let i = 0; i < 40; i++) {
    const next = stepAltimeterDisplayScale(d, 5, 0.033);
    assert(next <= d && next >= 5, `non-monotonic downward step: ${d} -> ${next}`);
    d = next;
  }
  assert(near(d, 5, 0.01), `did not converge downward: ${d}`);
}

console.log("OK");
"""
    )
    proc = subprocess.run([node, "-e", js_harness], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"JS altimeter harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_high_thrust_adaptive_substepping_no_overflow() -> None:
    import warnings

    for thrust in (2000.0, 10000.0, 50000.0):
        sim = FlightSimulator(AircraftParams(max_thrust=thrust), AircraftState.parked_on_ground())
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for _ in range(400):
                sim.step(ControlCommand(thrust_pct=100.0), dt=0.01667)
            tel = sim.telemetry()
        assert all(np.isfinite(tel[k]) for k in ("airspeed", "altitude", "roll_deg", "pitch_deg", "yaw_deg"))
        assert all(np.all(np.isfinite(tel[k])) for k in ("pos", "vel", "forward", "right", "up"))
        assert tel["airspeed"] > 200.0
        assert tel["airspeed"] <= sim.max_speed + 1e-6
        assert tel["altitude"] >= 0.0
        assert sim.last_substeps > 1


def test_extreme_thrust_and_invalid_inputs_guardrail() -> None:
    import warnings
    from planesynth.physics import compute_thrust

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for thrust in (1e9, 1e300):
            sim = FlightSimulator(AircraftParams(max_thrust=thrust), AircraftState.parked_on_ground())
            for _ in range(50):
                sim.step(ControlCommand(thrust_pct=100.0), dt=0.02)
            assert np.all(np.isfinite(sim.state.pos_ned))
            assert np.all(np.isfinite(sim.state.vel_body))
            assert np.all(np.isfinite(sim.state.quat))
            assert np.all(np.isfinite(sim.state.omega))
            assert sim.guardrail_active is True
            assert np.linalg.norm(sim.state.vel_body) <= sim.max_speed + 1e-6
            assert np.linalg.norm(sim.state.omega) <= sim.max_omega + 1e-6

        p_pos = AircraftParams(max_thrust=100.0, thrust_poly_deg=5.0, thrust_vel_coef=1.0)
        p_neg = AircraftParams(max_thrust=100.0, thrust_poly_deg=5.0, thrust_vel_coef=-1.0)
        t_pos = compute_thrust(1.0, 1e100, p_pos)
        t_neg = compute_thrust(1.0, 1e100, p_neg)
        assert np.isfinite(t_pos) and t_pos == 0.0
        assert np.isfinite(t_neg) and t_neg > 0.0

    clamped = ControlCommand(thrust_pct=float("nan"), elevator_pct=float("inf")).clamped()
    assert clamped.thrust_pct == 0.0
    assert clamped.elevator_pct == 100.0


def test_normal_flight_uses_single_substep() -> None:
    sim = FlightSimulator(AircraftParams(), AircraftState.from_cruise())
    sim.step(ControlCommand(thrust_pct=48.0), dt=0.02)
    assert sim.last_substeps == 1
    assert sim.guardrail_active is False


