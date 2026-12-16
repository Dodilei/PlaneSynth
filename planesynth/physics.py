"""Direct 6-DOF rigid-body aircraft physics solver."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .models import (
    AircraftParams,
    AircraftState,
    ControlCommand,
    ControlSchedule,
    Trajectory,
    _euler_to_quat,
)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions [qw, qx, qy, qz]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qw, qx, qy, qz] to body-to-NED rotation matrix."""
    qw, qx, qy, qz = q
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qw * qz),
                2.0 * (qx * qz + qw * qy),
            ],
            [
                2.0 * (qx * qy + qw * qz),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qw * qx),
            ],
            [
                2.0 * (qx * qz - qw * qy),
                2.0 * (qy * qz + qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=float,
    )


def quat_to_euler_deg(q: np.ndarray) -> tuple[float, float, float]:
    """Convert [qw, qx, qy, qz] to (roll_deg, pitch_deg, yaw_deg) in aerospace ZYX order."""
    qw, qx, qy, qz = q
    roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return (
        float(np.rad2deg(roll)),
        float(np.rad2deg(pitch)),
        float(np.rad2deg(yaw) % 360.0),
    )


def ned_to_enu(vec_ned: np.ndarray) -> np.ndarray:
    """Convert a 3-vector from NED (North, East, Down) to ENU (East, North, Up)."""
    return np.array([vec_ned[1], vec_ned[0], -vec_ned[2]], dtype=float)


def euler_to_quat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Convert ZYX Euler angles to [qw, qx, qy, qz]."""
    return _euler_to_quat(roll_rad, pitch_rad, yaw_rad)


def compute_thrust(throttle: float, speed: float, params: AircraftParams) -> float:
    """Compute velocity-dependent thrust: throttle * max(0, T0 - a * v^n)."""
    v = max(float(speed), 0.0)
    available = max(0.0, float(params.max_thrust) - float(params.thrust_vel_coef) * (v ** float(params.thrust_poly_deg)))
    return float(throttle * available)


def compute_wing_cl(alpha: float, params: AircraftParams) -> float:
    """Compute C1-smooth piecewise wing lift coefficient with tabletop and post-stall drop."""
    if abs(params.cl_alpha) < 1e-6:
        return float(params.cl0)

    alpha_zero = -float(params.cl0) / float(params.cl_alpha)
    pos_stall = max(float(params.alpha_stall_rad), 1e-3)
    neg_stall = -pos_stall - 0.25 * alpha_zero
    pos_tabletop = 0.65 * pos_stall
    neg_tabletop = 0.65 * neg_stall

    if neg_tabletop <= alpha <= pos_tabletop:
        return float(params.cl0 + params.cl_alpha * alpha)

    if pos_tabletop < alpha <= pos_stall:
        delta = pos_stall - pos_tabletop
        u = (alpha - pos_tabletop) / delta
        cl_pt = params.cl0 + params.cl_alpha * pos_tabletop
        return float(cl_pt + params.cl_alpha * delta * (u - 0.5 * u * u))

    if neg_stall <= alpha < neg_tabletop:
        delta = neg_tabletop - neg_stall
        u = (neg_tabletop - alpha) / delta
        cl_nt = params.cl0 + params.cl_alpha * neg_tabletop
        return float(cl_nt - params.cl_alpha * delta * (u - 0.5 * u * u))

    if alpha > pos_stall:
        cl_max = (params.cl0 + params.cl_alpha * pos_tabletop) + 0.5 * params.cl_alpha * (pos_stall - pos_tabletop)
        w = 0.45 * pos_stall
        d = alpha - pos_stall
        return float(cl_max * np.exp(-((d / w) ** 2)))

    cl_min = (params.cl0 + params.cl_alpha * neg_tabletop) - 0.5 * params.cl_alpha * (neg_tabletop - neg_stall)
    w = 0.45 * abs(neg_stall)
    d = neg_stall - alpha
    return float(cl_min * np.exp(-((d / w) ** 2)))


class FlightSimulator:
    """Interactive RK4 6-DOF flight physics simulator."""

    def __init__(
        self,
        params: AircraftParams | None = None,
        initial_state: AircraftState | None = None,
    ) -> None:
        self.params = params or AircraftParams()
        self._initial_state = initial_state or AircraftState.from_cruise()
        self.state = self._clone_state(self._initial_state)

    @staticmethod
    def _clone_state(state: AircraftState) -> AircraftState:
        return AircraftState(
            t=float(state.t),
            pos_ned=np.array(state.pos_ned, dtype=float, copy=True),
            vel_body=np.array(state.vel_body, dtype=float, copy=True),
            quat=np.array(state.quat, dtype=float, copy=True),
            omega=np.array(state.omega, dtype=float, copy=True),
        )

    def reset(self, initial_state: AircraftState | None = None) -> AircraftState:
        """Reset simulator to initial_state (or the constructor's initial state)."""
        if initial_state is not None:
            self._initial_state = self._clone_state(initial_state)
        self.state = self._clone_state(self._initial_state)
        return self.state

    def _pack(self, s: AircraftState) -> np.ndarray:
        return np.concatenate([s.pos_ned, s.vel_body, s.quat, s.omega])

    def _unpack(self, y: np.ndarray, t: float) -> AircraftState:
        q = y[6:10]
        q_norm = np.linalg.norm(q)
        q = q / q_norm if q_norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])
        return AircraftState(
            t=t,
            pos_ned=y[0:3].copy(),
            vel_body=y[3:6].copy(),
            quat=q,
            omega=y[10:13].copy(),
        )

    def _aero_angles(self, vel_body: np.ndarray) -> tuple[float, float, float]:
        u, v, w = vel_body
        speed = float(np.linalg.norm(vel_body))
        if speed < 1e-3:
            return max(speed, 1e-3), 0.0, 0.0
        alpha = float(np.arctan2(w, max(u, 1e-3)))
        beta = float(np.arcsin(np.clip(v / speed, -1.0, 1.0)))
        return speed, alpha, beta

    def _ground_effect_factors(self, h_agl: float) -> tuple[float, float]:
        """Return (cl_factor, k_induced_factor) for height above ground h_agl."""
        p = self.params
        b = max(p.wingspan, 1e-3)
        h_eff = max(h_agl, 0.0) + 0.15
        ratio = 16.0 * h_eff / b
        phi_drag = (ratio * ratio) / (1.0 + ratio * ratio)
        k_factor = 1.0 - float(np.clip(p.ge_drag_reduction, 0.0, 1.0)) * (1.0 - phi_drag)
        cl_factor = 1.0 + max(p.ge_lift_gain, 0.0) * float(np.exp(-3.0 * max(h_agl, 0.0) / b))
        return cl_factor, k_factor

    def _ground_reaction(
        self,
        pos_ned: np.ndarray,
        rot: np.ndarray,
        q: np.ndarray,
        vel_body: np.ndarray,
        omega: np.ndarray,
        f_aero: np.ndarray,
        f_thrust: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute landing-gear normal force, rolling drag, lateral grip, and gear moments."""
        p = self.params
        vel_ned = rot @ vel_body
        h_agl = -float(pos_ned[2])
        if h_agl > 1e-3 or vel_ned[2] < -1e-3:
            return np.zeros(3, dtype=float), np.zeros(3, dtype=float)

        f_non_grav_ned = rot @ (f_aero + f_thrust)
        normal = max(0.0, float(f_non_grav_ned[2]) + p.mass * p.g)
        if normal <= 0.0:
            return np.zeros(3, dtype=float), np.zeros(3, dtype=float)

        v_n, v_e = float(vel_ned[0]), float(vel_ned[1])
        v_horiz = float(np.hypot(v_n, v_e))
        f_n, f_e = float(f_non_grav_ned[0]), float(f_non_grav_ned[1])
        f_horiz = float(np.hypot(f_n, f_e))
        f_roll_max = max(p.mu_rolling, 0.0) * normal

        if v_horiz < 0.05 and f_horiz <= f_roll_max:
            f_ground_ned = np.array(
                [-f_n - 10.0 * p.mass * v_n, -f_e - 10.0 * p.mass * v_e, -normal],
                dtype=float,
            )
        else:
            if v_horiz >= 1e-4:
                dir_n, dir_e = v_n / v_horiz, v_e / v_horiz
                f_roll = f_roll_max * float(np.tanh(v_horiz / 0.15))
            else:
                dir_n, dir_e = f_n / max(f_horiz, 1e-9), f_e / max(f_horiz, 1e-9)
                f_roll = f_roll_max
            f_ground_ned = np.array([-f_roll * dir_n, -f_roll * dir_e, -normal], dtype=float)

        f_ground_body = rot.T @ f_ground_ned
        f_ground_body[1] += -0.8 * normal * float(np.tanh(vel_body[1] / 0.25))

        weight_frac = min(1.0, normal / max(p.mass * p.g, 1e-6))
        roll_deg, pitch_deg, _ = quat_to_euler_deg(q)
        roll_rad = float(np.deg2rad(roll_deg))
        pitch_rad = float(np.deg2rad(pitch_deg))
        mx_gear = (-40.0 * roll_rad - 8.0 * float(omega[0])) * weight_frac
        pitch_err = pitch_rad - p.wing_incidence_rad
        if pitch_err < 0.0:
            my_gear = (-60.0 * pitch_err - 10.0 * float(omega[1])) * weight_frac
        else:
            my_gear = (-12.0 * pitch_err - 6.0 * float(omega[1])) * weight_frac
        m_gear = np.array([mx_gear, my_gear, 0.0], dtype=float)
        return f_ground_body, m_gear

    def _derivatives(self, y: np.ndarray, cmd: ControlCommand) -> np.ndarray:
        p = self.params
        pos_ned = y[0:3]
        vel_body = y[3:6]
        q = y[6:10]
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        omega = y[10:13]
        roll_rate, pitch_rate, yaw_rate = omega

        speed, alpha, beta = self._aero_angles(vel_body)
        q_bar = 0.5 * p.rho * speed * speed

        p_hat = roll_rate * p.wingspan / (2.0 * speed)
        q_hat = pitch_rate * p.mean_chord / (2.0 * speed)
        r_hat = yaw_rate * p.wingspan / (2.0 * speed)

        de = (cmd.elevator_pct / 100.0) * p.max_elevator_rad
        da = (cmd.aileron_pct / 100.0) * p.max_aileron_rad
        dr = (cmd.rudder_pct / 100.0) * p.max_rudder_rad
        throttle = cmd.thrust_pct / 100.0

        cl_ge, k_ge = self._ground_effect_factors(h_agl=-float(pos_ned[2]))

        cl_wing = compute_wing_cl(alpha, p)
        cl = (cl_wing + p.cl_q * q_hat + p.cl_de * de) * cl_ge
        cd_ctrl = p.cd_de * (de * de) + p.cd_da * (da * da) + p.cd_dr * (dr * dr)
        cd = p.cd0 + (p.k_induced * k_ge) * (cl * cl) + p.cd_beta * abs(beta) + cd_ctrl
        cy = p.cy_beta * beta + p.cy_dr * dr

        c_roll = p.cl_beta * beta + p.cl_p * p_hat + p.cl_r * r_hat + p.cl_da * da + p.cl_dr * dr
        c_pitch = p.cm0 + p.cm_alpha * alpha + p.cm_q * q_hat + p.cm_de * de
        c_yaw = p.cn_beta * beta + p.cn_p * p_hat + p.cn_r * r_hat + p.cn_da * da + p.cn_dr * dr

        lift = q_bar * p.wing_area * cl
        drag = q_bar * p.wing_area * cd
        side = q_bar * p.wing_area * cy

        ca, sa = np.cos(alpha), np.sin(alpha)
        f_aero = np.array(
            [
                -drag * ca + lift * sa,
                side,
                -drag * sa - lift * ca,
            ],
            dtype=float,
        )
        thrust = compute_thrust(throttle, speed, p)
        f_thrust = np.array([thrust, 0.0, 0.0], dtype=float)

        rot = quat_to_dcm(q)
        f_grav = rot.T @ np.array([0.0, 0.0, p.mass * p.g], dtype=float)
        f_ground, m_ground = self._ground_reaction(
            pos_ned, rot, q, vel_body, omega, f_aero, f_thrust
        )
        f_body = f_aero + f_thrust + f_grav + f_ground

        m_pendulum_x = -p.wing_cg_offset * float(f_grav[1])
        moments = (
            np.array(
                [
                    q_bar * p.wing_area * p.wingspan * c_roll + m_pendulum_x,
                    q_bar * p.wing_area * p.mean_chord * c_pitch,
                    q_bar * p.wing_area * p.wingspan * c_yaw,
                ],
                dtype=float,
            )
            + m_ground
        )
        inertia = np.array([p.ix, p.iy, p.iz], dtype=float)

        pos_dot = rot @ vel_body
        vel_dot = f_body / p.mass - np.cross(omega, vel_body)
        quat_dot = 0.5 * quat_multiply(q, np.array([0.0, roll_rate, pitch_rate, yaw_rate]))
        omega_dot = (moments - np.cross(omega, inertia * omega)) / inertia

        return np.concatenate([pos_dot, vel_dot, quat_dot, omega_dot])

    def step(self, cmd: ControlCommand, dt: float = 0.02) -> AircraftState:
        """Advance simulation by dt seconds using RK4 integration."""
        c = cmd.clamped()
        y0 = self._pack(self.state)

        k1 = self._derivatives(y0, c)
        k2 = self._derivatives(y0 + 0.5 * dt * k1, c)
        k3 = self._derivatives(y0 + 0.5 * dt * k2, c)
        k4 = self._derivatives(y0 + dt * k3, c)

        y_next = y0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        next_state = self._unpack(y_next, self.state.t + dt)

        # Prevent sinking below ground plane (NED z_down <= 0 -> altitude >= 0)
        if next_state.pos_ned[2] > 0.0:
            next_state.pos_ned[2] = 0.0
            rot = quat_to_dcm(next_state.quat)
            vel_ned = rot @ next_state.vel_body
            if vel_ned[2] > 0.0:
                vel_ned[2] = 0.0
                next_state.vel_body = rot.T @ vel_ned

        self.state = next_state
        return self.state

    def telemetry(self) -> dict:
        """Return current aircraft state and axes in ENU coordinates."""
        s = self.state
        rot = quat_to_dcm(s.quat)
        vel_ned = rot @ s.vel_body
        forward = ned_to_enu(rot[:, 0])
        right = ned_to_enu(rot[:, 1])
        up = ned_to_enu(-rot[:, 2])
        pos = ned_to_enu(s.pos_ned)
        vel = ned_to_enu(vel_ned)

        _, alpha, beta = self._aero_angles(s.vel_body)
        speed = float(np.linalg.norm(s.vel_body))
        roll_deg, pitch_deg, yaw_deg = quat_to_euler_deg(s.quat)

        return {
            "t": float(s.t),
            "pos": pos.tolist(),
            "vel": vel.tolist(),
            "forward": forward.tolist(),
            "right": right.tolist(),
            "up": up.tolist(),
            "airspeed": float(speed),
            "altitude": float(pos[2]),
            "roll_deg": roll_deg,
            "pitch_deg": pitch_deg,
            "yaw_deg": yaw_deg,
            "alpha_deg": float(np.rad2deg(alpha)),
            "beta_deg": float(np.rad2deg(beta)),
        }


def simulate_trajectory(
    params: AircraftParams,
    controls: ControlCommand | ControlSchedule | Callable[[float], ControlCommand],
    duration: float,
    dt: float = 0.02,
    initial_state: AircraftState | None = None,
) -> Trajectory:
    """Simulate a full trajectory over [0, duration] and return a Trajectory in ENU."""
    sim = FlightSimulator(params=params, initial_state=initial_state)
    n_steps = max(1, int(np.round(duration / dt)))

    if isinstance(controls, ControlCommand):
        control_fn: Callable[[float], ControlCommand] = lambda _t: controls
    elif isinstance(controls, ControlSchedule):
        control_fn = controls.at
    else:
        control_fn = controls

    t_arr = np.zeros(n_steps + 1, dtype=float)
    pos = np.zeros((n_steps + 1, 3), dtype=float)
    vel = np.zeros((n_steps + 1, 3), dtype=float)
    forward = np.zeros((n_steps + 1, 3), dtype=float)
    right = np.zeros((n_steps + 1, 3), dtype=float)
    up = np.zeros((n_steps + 1, 3), dtype=float)
    roll_deg = np.zeros(n_steps + 1, dtype=float)
    pitch_deg = np.zeros(n_steps + 1, dtype=float)
    yaw_deg = np.zeros(n_steps + 1, dtype=float)
    beta_deg = np.zeros(n_steps + 1, dtype=float)

    def _record(idx: int) -> None:
        tel = sim.telemetry()
        t_arr[idx] = tel["t"]
        pos[idx] = tel["pos"]
        vel[idx] = tel["vel"]
        forward[idx] = tel["forward"]
        right[idx] = tel["right"]
        up[idx] = tel["up"]
        roll_deg[idx] = tel["roll_deg"]
        pitch_deg[idx] = tel["pitch_deg"]
        yaw_deg[idx] = tel["yaw_deg"]
        beta_deg[idx] = tel["beta_deg"]

    _record(0)
    for i in range(n_steps):
        cmd = control_fn(sim.state.t)
        sim.step(cmd, dt=dt)
        _record(i + 1)

    return Trajectory(
        t=t_arr,
        pos=pos,
        vel=vel,
        forward=forward,
        right=right,
        up=up,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        yaw_offset_deg=beta_deg,
    )
