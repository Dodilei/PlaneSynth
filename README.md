<div align="center">

# PlaneSynth
### 6-DOF Flight Simulation, Synthetic Sensor Suite & 3D Trajectory Prediction Viewer

[Leia em Português (pt-BR)](README.pt-BR.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Starlette](https://img.shields.io/badge/Starlette-WebSockets-2F855A)](https://www.starlette.io/)
[![Plotly](https://img.shields.io/badge/Plotly-3D%20Viz-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![Workflow](https://img.shields.io/badge/Workflow-Antigravity-purple)]()

[![Domain](https://img.shields.io/badge/Domain-Flight%20Dynamics%20%26%20Sensor%20Simulation-orange)]()

This repository provides a 6-DOF fixed-wing flight simulator, a synthetic IMU/GPS sensor generator, and an interactive 3D web viewer for replaying recorded flights alongside estimated trajectories and covariance bounds. It is built as a testbed for developing, debugging, and visually validating state-estimation and Kalman filter algorithms against ground-truth flight physics.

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
  <img src=".docs/planesynth_ssht.png" alt="PlaneSynth 6-DOF Flight Simulator UI" width="85%" style="margin-top: 5px;">
</div>

<!-- FIGURE 2 BLOCK -->
<p></p>
<div align="center" style="margin-bottom: 30px;">
  <p style="margin: 0 0 5px 0; line-height: 1.2;">
    Figure 2: Trajectory prediction mode showing the 3D covariance tube, error vector, and live consistency metrics.<br>
  </p>
  <img src=".docs/predictionview_ssht.png" alt="PlaneSynth Trajectory Prediction Viewer" width="85%" style="margin-top: 5px;">
</div>

</div>

---

## Project Architecture

The codebase is organized into a modular simulation and sensor core (`planesynth/`) paired with a real-time browser interface and a CLI entry point (`main.py`).

### Simulation & Trajectory Core (`planesynth/`)
- **6-DOF Flight Physics (`physics.py`):** `FlightSimulator` and `simulate_trajectory` integrate rigid-body aircraft dynamics with quaternion attitude propagation, piecewise lift curves (`compute_wing_cl`), polynomial thrust (`compute_thrust`), ground effect, and rolling drag.
- **Curve & Guide-Path Interpolation (`curves.py`):** `interpolate_trajectory`, `interpolate_guide_path`, and `simplify_path` build smooth reference trajectories and Frenet/orthonormal frames from waypoints using PCHIP or cubic splines.
- **Synthetic Sensor Suite (`sensors.py`):** `generate_sensor_data` and `save_sensor_data` synthesize realistic IMU (400 Hz default accelerometer + gyroscope with lever-arm offset, axis misalignment, gain/cross-axis errors, bias random walk, and g-sensitivity) and GPS (1 Hz default position/velocity with latency, Gauss-Markov drift, and high-G lock loss) datasets into `sensors.csv` and `sensor_meta.json`.
- **Prediction Loader & Metrics (`prediction.py`):** `load_trajectory_prediction`, `prediction_to_payload`, and `evaluate_prediction_metrics` parse estimated trajectories (`.csv` or `.json`), normalize `NED`/`ENU` coordinate frames, enforce SPD 3×3 covariances, and compute position/velocity error statistics against ground truth.
- **Models & Session I/O (`models.py`, `io.py`):** Shared dataclasses (`AircraftParams`, `AircraftState`, `ControlCommand`, `ControlSchedule`, `Trajectory`) and session persistence (`save_session`, `load_session`).

### Visualization & Real-Time Interface (`realtime.py`, `plotting.py`, `geometry.py`)
- **Real-Time 3D Web App (`realtime.py`, `static/realtime.html`):** `create_app` and `launch_realtime_viewer` serve a Starlette + WebSocket backend driving an interactive dark-themed 3D browser viewer for live flight control, parameter tuning, session recording/replay, and read-only trajectory prediction inspection.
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
4. **Launch the Interactive 6-DOF Simulator**:
   ```bash
   python main.py --mode realtime
   ```
5. **View a Kalman Filter / Trajectory Prediction**:
   ```bash
   # Replay any session alongside your prediction
   python main.py --trajectory-prediction path/to/prediction.csv

   # Lock playback to a specific session in .data/sessions/
   python main.py --trajectory-prediction path/to/prediction.csv synth_session
   ```
6. **Generate Synthetic IMU & GPS Sensors**:
   ```bash
   python main.py --mode sensors --session synth_session --seed 42
   ```
   Saves `sensors.csv` and `sensor_meta.json` inside the session directory (or `.output/sensors.csv` for standalone CSV inputs; override with `--output`).
7. **Other Visualization Modes**:
   ```bash
   python main.py --mode sim        # Static 6-DOF Plotly trajectory
   python main.py --mode sim-anim   # Animated 6-DOF Plotly trajectory (default)
   python main.py --mode curve      # Static interpolated waypoint curve
   python main.py --mode curve-anim # Animated interpolated waypoint curve
   ```
   Pass `--no-show` to build without opening a browser window.

---

## Prediction File Format

`--trajectory-prediction` accepts `.csv` or `.json` files in either **ENU** (`x, y, z`) or **NED** (`n, e, d`) coordinates.

- **CSV required columns:** `t`, position (`x, y, z` or `n, e, d`), and uncertainty — either full covariance (`cov_xx, cov_yy, cov_zz, cov_xy, cov_xz, cov_yz` / `cov_nn..cov_ed`) or diagonal std (`std_x, std_y, std_z` / `std_n, std_e, std_d`).
- **CSV optional columns:** velocity (`vx, vy, vz` or `vn, ve, vd`), attitude (`qw, qx, qy, qz` or `roll_deg, pitch_deg, yaw_deg`), and a `# frame: ned` / `# frame: enu` header comment (or `frame` column). Without an explicit frame, `n, e, d` defaults to `ned` and `x, y, z` defaults to `enu`.
- **JSON format:** an object with `"t"`, `"pos"` `(N, 3)`, and `"cov"` `(N, 3, 3)` or `"std"` `(N, 3)`, plus optional `"frame"`, `"vel"`, and `"quat"`.

## Running Tests

```bash
python -m pytest
```

## Next Steps

1. Develop the state estimator / Kalman filter against the synthetic IMU and GPS streams (`sensors.csv`).
2. Export filter estimates in the CSV or JSON prediction format and inspect 3D trajectory accuracy and covariance ellipsoids via `--trajectory-prediction`.
