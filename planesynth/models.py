"""Shared dataclasses and configuration models for PlaneSynth."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Trajectory:
    """Sampled 3D aircraft trajectory in ENU coordinates (X East, Y North, Z Up)."""

    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    roll_deg: np.ndarray
    pitch_deg: np.ndarray
    yaw_deg: np.ndarray
    yaw_offset_deg: np.ndarray


@dataclass
class AircraftParams:
    """Direct aerodynamic, thrust, mass, inertia, and stability parameters."""

    # Mass & reference geometry
    mass: float = 12.0
    wing_area: float = 0.65
    wingspan: float = 2.4
    mean_chord: float = 0.28
    wing_incidence_rad: float = 0.0
    wing_cg_offset: float = 0.0  # Vertical wing-above-CG offset (m): >0 high, 0 neutral, <0 low
    ix: float = 0.85
    iy: float = 1.15
    iz: float = 1.75
    rho: float = 1.225
    g: float = 9.81

    # Propulsion
    max_thrust: float = 25.0
    thrust_poly_deg: float = 2.0
    thrust_vel_coef: float = 0.0

    # Control surface deflection limits (radians)
    max_elevator_rad: float = float(np.deg2rad(20.0))
    max_aileron_rad: float = float(np.deg2rad(20.0))
    max_rudder_rad: float = float(np.deg2rad(25.0))

    # Lift & drag coefficients
    cl0: float = 0.35
    cl_alpha: float = 4.8
    cl_q: float = 3.5
    cl_de: float = 0.35
    alpha_stall_rad: float = float(np.deg2rad(18.0))

    cd0: float = 0.035
    k_induced: float = 0.06
    cd_beta: float = 0.3
    cd_de: float = 0.25
    cd_da: float = 0.20
    cd_dr: float = 0.18

    # Ground effect & runway rolling drag
    ge_lift_gain: float = 0.15
    ge_drag_reduction: float = 1.0
    mu_rolling: float = 0.04

    # Sideforce coefficients
    cy_beta: float = -0.35
    cy_dr: float = 0.15

    # Pitching moment coefficients (+elevator -> nose up)
    cm0: float = 0.0205
    cm_alpha: float = -0.8
    cm_q: float = -12.0
    cm_de: float = 0.9

    # Rolling moment coefficients (+aileron -> roll right)
    cl_beta: float = -0.10
    cl_p: float = -0.45
    cl_r: float = 0.12
    cl_da: float = 0.22
    cl_dr: float = 0.01

    # Yawing moment coefficients (+rudder -> yaw right)
    cn_beta: float = 0.12
    cn_p: float = -0.03
    cn_r: float = -0.18
    cn_da: float = -0.01
    cn_dr: float = 0.10


@dataclass
class ControlCommand:
    """Normalized pilot control inputs in percentage."""

    thrust_pct: float = 48.0
    elevator_pct: float = 0.0
    rudder_pct: float = 0.0
    aileron_pct: float = 0.0

    def clamped(self) -> ControlCommand:
        """Return a copy clamped to valid percentage ranges."""
        def _clamp(val: float, lo: float, hi: float) -> float:
            clean = np.nan_to_num(float(val), nan=0.0, posinf=hi, neginf=lo)
            return float(np.clip(clean, lo, hi))

        return ControlCommand(
            thrust_pct=_clamp(self.thrust_pct, 0.0, 100.0),
            elevator_pct=_clamp(self.elevator_pct, -100.0, 100.0),
            rudder_pct=_clamp(self.rudder_pct, -100.0, 100.0),
            aileron_pct=_clamp(self.aileron_pct, -100.0, 100.0),
        )


@dataclass
class ControlSchedule:
    """Time-keyed piecewise-linear schedule of pilot control percentages."""

    t: np.ndarray
    thrust_pct: np.ndarray
    elevator_pct: np.ndarray
    rudder_pct: np.ndarray
    aileron_pct: np.ndarray

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=float)
        self.thrust_pct = np.asarray(self.thrust_pct, dtype=float)
        self.elevator_pct = np.asarray(self.elevator_pct, dtype=float)
        self.rudder_pct = np.asarray(self.rudder_pct, dtype=float)
        self.aileron_pct = np.asarray(self.aileron_pct, dtype=float)
        if self.t.ndim != 1 or len(self.t) == 0:
            raise ValueError("ControlSchedule.t must be a non-empty 1D array.")
        if np.any(np.diff(self.t) < 0):
            raise ValueError("ControlSchedule.t must be non-decreasing.")

    def at(self, t: float) -> ControlCommand:
        """Evaluate linearly interpolated control command at time t."""
        return ControlCommand(
            thrust_pct=float(np.interp(t, self.t, self.thrust_pct)),
            elevator_pct=float(np.interp(t, self.t, self.elevator_pct)),
            rudder_pct=float(np.interp(t, self.t, self.rudder_pct)),
            aileron_pct=float(np.interp(t, self.t, self.aileron_pct)),
        ).clamped()


def _euler_to_quat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Convert ZYX aerospace Euler angles (roll, pitch, yaw) to [qw, qx, qy, qz]."""
    cr, sr = np.cos(roll_rad * 0.5), np.sin(roll_rad * 0.5)
    cp, sp = np.cos(pitch_rad * 0.5), np.sin(pitch_rad * 0.5)
    cy, sy = np.cos(yaw_rad * 0.5), np.sin(yaw_rad * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    q = np.array([qw, qx, qy, qz], dtype=float)
    return q / np.linalg.norm(q)


@dataclass
class AircraftState:
    """Full 6-DOF rigid-body aircraft state in NED coordinates."""

    t: float = 0.0
    pos_ned: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -30.0]))
    vel_body: np.ndarray = field(default_factory=lambda: np.array([25.0, 0.0, 0.0]))
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def from_cruise(
        cls,
        altitude: float = 30.0,
        speed: float = 25.0,
        heading_deg: float = 90.0,
        pitch_deg: float = 1.5,
        roll_deg: float = 0.0,
    ) -> AircraftState:
        """Create a trimmed cruise state at the given altitude, speed, and attitude."""
        roll_rad = float(np.deg2rad(roll_deg))
        pitch_rad = float(np.deg2rad(pitch_deg))
        yaw_rad = float(np.deg2rad(heading_deg))
        vel_body = np.array(
            [speed * np.cos(pitch_rad), 0.0, speed * np.sin(pitch_rad)],
            dtype=float,
        )
        return cls(
            t=0.0,
            pos_ned=np.array([0.0, 0.0, -float(altitude)], dtype=float),
            vel_body=vel_body,
            quat=_euler_to_quat(roll_rad, pitch_rad, yaw_rad),
            omega=np.zeros(3, dtype=float),
        )

    @classmethod
    def parked_on_ground(
        cls,
        x_east: float = 0.0,
        y_north: float = 0.0,
        heading_deg: float = 90.0,
        pitch_deg: float = 0.0,
    ) -> AircraftState:
        """Create a stationary state parked on the ground (altitude = 0 m)."""
        return cls(
            t=0.0,
            pos_ned=np.array([float(y_north), float(x_east), 0.0], dtype=float),
            vel_body=np.zeros(3, dtype=float),
            quat=_euler_to_quat(0.0, float(np.deg2rad(pitch_deg)), float(np.deg2rad(heading_deg))),
            omega=np.zeros(3, dtype=float),
        )
