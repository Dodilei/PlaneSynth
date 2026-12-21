# PlaneSynth — Project Knowledge Base

## Overview
6-DOF fixed-wing flight simulator, synthetic IMU/GPS sensor generator, and unified 3-mode 3D web viewer (`Realtime`, `Replay`, `Validation`) for developing and validating state-estimation / Kalman filter algorithms against ground-truth flight physics.

## Coordinate Frames & Conventions
- **Physics & quaternions (`[qw, qx, qy, qz]`):** body-to-NED (North, East, Down), aerospace ZYX Euler angles.
- **3D visualization & recorded `trajectory.csv`:** ENU (`x`=East, `y`=North, `z`=Up).
- **Predictions (`.csv`/`.json`):** ENU or NED input, normalized to ENU with symmetrized SPD 3×3 covariances (`_ensure_spd`).

## Module Map (`planesynth/`)
- `models.py`: `Trajectory`, `AircraftParams`, `AircraftState`, `ControlCommand`, `ControlSchedule`.
- `physics.py`: `FlightSimulator`, `simulate_trajectory`, `compute_wing_cl` (C1 piecewise lift/stall), `compute_thrust` (velocity-dependent polynomial), ground effect, wing-CG vertical offset, rolling drag, quaternion integration (singularity-free at vertical pitch).
- `curves.py`: `interpolate_trajectory`, `interpolate_guide_path`, `simplify_path` (PCHIP / cubic).
- `geometry.py`, `plotting.py`: `build_plane_mesh`, `build_strip_geometry`, `plot_trajectory_3d`, `plot_trajectory_animated` (Plotly).
- `io.py`: `save_session`, `load_session`, `load_session_from_files`, `load_session_any`, `sample_trajectory_telemetry` (full sim sessions with `config.json`/`commands.csv`/`trajectory.csv`, plus external trajectory-only CSVs).
- `sensors.py`: `generate_sensor_data`, `save_sensor_data`, `IMUConfig` (400 Hz default; lever arm, misalignment, gain/cross-axis, bias RW, g-sensitivity), `GPSConfig` (1 Hz default; latency, Gauss-Markov drift, high-G lock loss) → `sensors.csv` + `sensor_meta.json`.
- `prediction.py`: `TrajectoryPrediction`, `load_trajectory_prediction`, `load_trajectory_prediction_from_text`, `prediction_to_payload`, `evaluate_prediction_metrics` (RMSE, max error, mean NEES, 1σ/2σ/3σ containment).
- `realtime.py`, `static/realtime.html`: Starlette + WebSocket backend and single-file dark-theme 3D viewer.
  - **Unified 3 modes:** `realtime`, `replay`, `validation` (switchable in-UI).
  - **Deterministic speed scaling:** `time_scale` (`0.25×`–`8×`), fixed substep `0.01667 s`, max 8 ticks/frame.
  - **HUD:** 5-instrument bottom strip (left-to-right: 1-2-5 hysteresis auto-scaling Altimeter bar, Attitude/Horizon, Heading, Airspeed, Vertical Speed bar), pause/hold-to-reset button, top-right toolbar (singularity-free Follow/Free camera, Trajectory & Path, Plane Config, Sim/Playback Config), and 2D Top-View Minimap (zoomable, North-Up / Track-Up, 2D horizontal covariance ellipse in Validation mode).
  - **Endpoints:** `/`, `/api/bootstrap`, `/api/params`, `/api/path`, `/api/path/sample`, `/api/state` (GET/POST), `/api/sessions`, `/api/external/session`, `/api/external/prediction`, `/api/prediction`, `/ws`.

## CLI (`main.py`)
- `--mode {curve,curve-anim,sim,sim-anim,realtime,sensors}` (default `sim-anim`), `--no-show`.
- `--replay [SESSION]`: open Replay mode, optionally pre-selecting a saved session name or external folder/CSV path.
- `--validation [PRED_FILE [SESSION]]`: open Validation mode with 0–2 args (saved or external session).
- `--mode sensors --session <name_or_csv> [--output <path>] [--seed <int>]`.

## Workspace Layout
- `.data/` (untracked): `sim_state.json`, `sensor_data.csv`, `.data/sessions/<name>/`.
- `.docs/`: screenshots (`planesynth_scrsht.png`, `planesynth_scrsht_val.png`), `prediction_format.md`.
- `.output/`, `.standalone/` (untracked): generated outputs and standalone exploratory scripts/notebooks.

## Testing & Invariants
- `python -m pytest` (`tests/test_planesynth.py`); requires `node` on `PATH` for JS helper tests.
- UI branding invariant enforced by `tests/test_planesynth.py`: HTML uses `"Plane Synth"` (with space), not `"PlaneSynth"`.
