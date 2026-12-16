"""PlaneSynth: 3D trajectory generation, 6-DOF flight physics, and interactive visualization."""

from .curves import interpolate_guide_path, interpolate_trajectory, simplify_path
from .geometry import build_plane_mesh, build_strip_geometry
from .io import load_session, save_session
from .models import (
    AircraftParams,
    AircraftState,
    ControlCommand,
    ControlSchedule,
    Trajectory,
)
from .physics import FlightSimulator, simulate_trajectory
from .plotting import plot_trajectory_3d, plot_trajectory_animated
from .prediction import (
    TrajectoryPrediction,
    evaluate_prediction_metrics,
    load_trajectory_prediction,
    prediction_to_payload,
)
from .realtime import create_app, launch_realtime_viewer
from .sensors import (
    GPSConfig,
    IMUConfig,
    SensorDataset,
    SensorRealization,
    SensorSuiteConfig,
    generate_sensor_data,
    save_sensor_data,
)

__all__ = [
    "Trajectory",
    "AircraftParams",
    "AircraftState",
    "ControlCommand",
    "ControlSchedule",
    "interpolate_guide_path",
    "interpolate_trajectory",
    "simplify_path",
    "FlightSimulator",
    "simulate_trajectory",
    "build_strip_geometry",
    "build_plane_mesh",
    "plot_trajectory_3d",
    "plot_trajectory_animated",
    "create_app",
    "launch_realtime_viewer",
    "save_session",
    "load_session",
    "IMUConfig",
    "GPSConfig",
    "SensorSuiteConfig",
    "SensorRealization",
    "SensorDataset",
    "generate_sensor_data",
    "save_sensor_data",
    "TrajectoryPrediction",
    "load_trajectory_prediction",
    "prediction_to_payload",
    "evaluate_prediction_metrics",
]
