<div align="center">

# PlaneSynth
### 6-DOF Flight Simulation, Synthetic Sensor Suite & 3D Trajectory Prediction Viewer

[Leia em Português (pt-BR)](README.pt-BR.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Starlette](https://img.shields.io/badge/Starlette-WebSockets-2F855A)](https://www.starlette.io/)
[![Plotly](https://img.shields.io/badge/Plotly-3D%20Viz-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![Workflow](https://img.shields.io/badge/Workflow-Antigravity-purple)]()

[![Domain](https://img.shields.io/badge/Domain-Flight%20Dynamics%20%26%20Sensor%20Simulation-orange)]()

This repository provides a 6-DOF fixed-wing flight simulator, a synthetic IMU/GPS sensor generator, and a unified 3D web viewer for live flight simulation, session replay, and trajectory prediction validation with covariance bounds. It is built as a testbed for developing, debugging, and visually validating state-estimation and Kalman filter algorithms against ground-truth flight physics.

</div>

---

<div align="center">

## Visual Gallery

<!-- FIGURE 1 BLOCK -->
<p></p>
<div align="center" style="margin-bottom: 50px;">
  <p style="margin: 0 0 5px 0; line-height: 1.2;">
    Figure 1: Real-time 6-DOF flight simulator UI with live controls, flight instruments, and telemetry.<br>
  </p>
  <img src=".docs/planesynth_scrsht.png" alt="PlaneSynth 6-DOF Flight Simulator UI" width="85%" style="margin-top: 5px;">
</div>

<!-- FIGURE 2 BLOCK -->
<p></p>
<div align="center" style="margin-bottom: 30px;">
  <p style="margin: 0 0 5px 0; line-height: 1.2;">
    Figure 2: Trajectory prediction mode showing the 3D covariance tube, error vector, and live consistency metrics.<br>
  </p>
  <img src=".docs/planesynth_scrsht_val.png" alt="PlaneSynth Trajectory Prediction Viewer" width="85%" style="margin-top: 5px;">
</div>

</div>

---

## Project Architecture

The codebase is organized into a modular simulation and sensor core (`planesynth/`) paired with a real-time browser interface and a CLI entry point (`main.py`).

### Simulation & Trajectory Core (`planesynth/`)
- **6-DOF Flight Physics (`physics.py`):** `FlightSimulator` and `simulate_trajectory` integrate rigid-body aircraft dynamics with quaternion attitude propagation, piecewise lift curves (`compute_wing_cl`), polynomial thrust (`compute_thrust`), ground effect, and rolling drag.
- **Curve & Guide-Path Interpolation (`curves.py`):** `interpolate_trajectory`, `interpolate_guide_path`, and `simplify_path` build smooth reference trajectories and Frenet/orthonormal frames from waypoints using PCHIP or cubic splines.
- **Synthetic Sensor Suite (`sensors.py`):** `generate_sensor_data` and `save_sensor_data` synthesize realistic IMU (400 Hz default accelerometer + gyroscope with lever-arm offset, axis misalignment, gain/cross-axis errors, bias random walk, and g-sensitivity) and GPS (1 Hz default position/velocity with latency, Gauss-Markov drift, and high-G lock loss) datasets into `sensors.csv` and `sensor_meta.json`.
- **Prediction Loader & Metrics (`prediction.py`):** `load_trajectory_prediction`, `load_trajectory_prediction_from_text`, `prediction_to_payload`, and `evaluate_prediction_metrics` parse estimated trajectories (`.csv` or `.json`, from disk or browser upload), normalize `NED`/`ENU` coordinate frames, enforce SPD 3×3 covariances, and compute position RMSE, max error, mean NEES, and 1σ/2σ/3σ containment metrics against ground truth.
- **Models & Session I/O (`models.py`, `io.py`):** Shared dataclasses (`AircraftParams`, `AircraftState`, `ControlCommand`, `ControlSchedule`, `Trajectory`) and session persistence (`save_session`, `load_session`, `load_session_from_files`, `load_session_any`, `sample_trajectory_telemetry`) supporting both full simulation sessions and external trajectory-only CSV files.

### Visualization & Real-Time Interface (`realtime.py`, `plotting.py`, `geometry.py`)
- **Real-Time 3D Web App (`realtime.py`, `static/realtime.html`):** `create_app` and `launch_realtime_viewer` serve a Starlette + WebSocket backend driving a unified dark-themed 3D browser viewer with three in-UI switchable modes (**Realtime**, **Replay**, and **Validation**). Features include live flight control and parameter tuning, deterministic simulation speed scaling (`0.25×`–`8×`), singularity-free Follow/Free 3D camera, a 5-instrument HUD strip (auto-scaling altimeter bar, attitude indicator, heading indicator, airspeed indicator, and vertical speed bar), a zoomable 2D Top-View Minimap (North-Up / Track-Up with horizontal covariance ellipse in Validation mode), session recording/replay, and browser-based external session and prediction uploads.
- **Static & Animated Plots (`plotting.py`, `geometry.py`):** `plot_trajectory_3d` and `plot_trajectory_animated` generate interactive Plotly 3D figures using aircraft and ribbon meshes from `build_plane_mesh` and `build_strip_geometry`.

---

## Getting Started

1. **Create & Activate a Virtual Environment** (Python 3.10+):
   ```bash
   python -m venv .venv
   # Windows (PowerShell): .\.venv\Scripts\Activate.ps1
   # Windows (CMD):        .venv\Scripts\activate.bat
   # macOS / Linux:        source .venv/bin/activate
   ```
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Optional Data Directory**: If you received a `.data/` folder separately (containing `sensor_data.csv` and recorded sessions under `.data/sessions/`), place it in the project root. The viewer discovers sessions in `.data/sessions/` automatically.
4. **Launch the Unified 3D Web Viewer**:
   ```bash
   python main.py --mode realtime
   ```
   Starts in live 6-DOF flight mode; switch to **Replay** or **Validation** anytime inside the Sim Config panel.
5. **Replay a Session**:
   ```bash
   python main.py --replay                     # Open Replay mode and choose a session in the UI
   python main.py --replay <session_name>      # Pre-select a saved session in .data/sessions/
   python main.py --replay path/to/traj.csv    # Replay an external session folder or trajectory CSV
   ```
6. **Validate a Kalman Filter / Trajectory Prediction**:
   ```bash
   python main.py --validation                                         # Open Validation mode and load files in the UI
   python main.py --validation path/to/prediction.csv                  # Pre-load a prediction file
   python main.py --validation path/to/prediction.csv <session_name>   # Pre-load prediction + saved/external session
   ```
7. **Generate Synthetic IMU & GPS Sensors**:
   ```bash
   python main.py --mode sensors --session <session_name> --seed 42
   ```
   Saves `sensors.csv` and `sensor_meta.json` inside the session directory (or `.output/sensors.csv` for standalone CSV inputs; override with `--output`).
8. **Other Visualization Modes**:
   ```bash
   python main.py --mode sim        # Static 6-DOF Plotly trajectory
   python main.py --mode sim-anim   # Animated 6-DOF Plotly trajectory (default)
   python main.py --mode curve      # Static interpolated waypoint curve
   python main.py --mode curve-anim # Animated interpolated waypoint curve
   ```
   Pass `--no-show` to build without opening a browser window.

---

## Prediction File Format

`--validation` (and the in-browser prediction uploader) accepts `.csv` or `.json` files in either **ENU** (`x, y, z`) or **NED** (`n, e, d`) coordinates. See [`.docs/prediction_format.md`](.docs/prediction_format.md) for the full column reference table.

- **CSV required columns:** `t`, position (`x, y, z` or `n, e, d`), and uncertainty — either full covariance (`cov_xx, cov_yy, cov_zz, cov_xy, cov_xz, cov_yz` / `cov_nn..cov_ed`) or diagonal std (`std_x, std_y, std_z` / `std_n, std_e, std_d`).
- **CSV optional columns:** velocity (`vx, vy, vz` or `vn, ve, vd`), attitude (`qw, qx, qy, qz` or `roll_deg, pitch_deg, yaw_deg`), and a `# frame: ned` / `# frame: enu` header comment (or `frame` column). Without an explicit frame, `n, e, d` defaults to `ned` and `x, y, z` defaults to `enu`.
- **JSON format:** an object with `"t"`, `"pos"` `(N, 3)`, and `"cov"` `(N, 3, 3)` or `"std"` `(N, 3)`, plus optional `"frame"`, `"vel"`, and `"quat"`.

## Running Tests

```bash
python -m pytest
```
Note: Frontend JavaScript helper tests in `tests/test_planesynth.py` require Node.js (`node`) on `PATH`.
