| Category | Columns | Required? | Description |
| --- | --- | --- | --- |
| Time | `t` | Yes | Simulation time in seconds (monotonic non-decreasing). |
| Position center | `x, y, z` (ENU) or `n, e, d` (NED) | Yes | Predicted aircraft position center in meters. Using `n, e, d` auto-detects NED; `x, y, z` defaults to ENU unless overridden by a header comment `# frame: ned` or a `frame` column. |
| Uncertainty (Full 3×3 covariance — Recommended) | `cov_xx, cov_yy, cov_zz, cov_xy, cov_xz, cov_yz` (or `cov_nn, cov_ee, cov_dd, cov_ne, cov_nd, cov_ed` for NED) | Either full cov or diagonal std | Upper triangle of symmetric 3×3 position covariance PposP_{\\text{pos}}Ppos​ in m2\\text{m}^2m2. Captures correlated / tilted uncertainty ellipsoids from an EKF/UKF. |
| Uncertainty (Diagonal std — Minimal) | `std_x, std_y, std_z` (or `std_n, std_e, std_d`) | Alternative to `cov_*` | 1σ standard deviations in meters (`P_pos = diag(std^2)`). If both `cov_*` and `std_*` are present, `cov_*` takes precedence. |
| Velocity (Optional) | `vx, vy, vz` (or `vn, ve, vd`) | Optional | Predicted velocity (m/s) for velocity error comparison. |
| Attitude (Optional) | `qw, qx, qy, qz` (body-to-NED) or `roll_deg, pitch_deg, yaw_deg` | Optional | Enables rendering a translucent ghost predicted aircraft and attitude error readout. |