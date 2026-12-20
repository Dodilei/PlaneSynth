"""Clean entry point for configuring trajectories, running physics simulations, and viewing results."""

from __future__ import annotations

import argparse
from pathlib import Path

from planesynth import (
    AircraftParams,
    AircraftState,
    ControlSchedule,
    SensorSuiteConfig,
    generate_sensor_data,
    interpolate_trajectory,
    launch_realtime_viewer,
    plot_trajectory_3d,
    plot_trajectory_animated,
    save_sensor_data,
    simulate_trajectory,
)

SAMPLE_WAYPOINTS = {
    "t": [0, 1, 2, 3, 4, 5],
    "x": [0, 20, 45, 55, 40, 15],
    "y": [0, 5, 25, 55, 80, 90],
    "z": [0, 5, 15, 20, 18, 25],
    "roll_deg": [0, -25, -45, -35, 10, 0],
    "yaw_deg": [0, 5, 15, 45, 90, 10],
}

SAMPLE_CONTROLS = ControlSchedule(
    t=[0.0, 2.0, 3.0, 5.5, 6.5, 9.0, 10.5, 14.0],
    thrust_pct=[48.0, 48.0, 62.0, 62.0, 72.0, 72.0, 52.0, 52.0],
    elevator_pct=[0.0, 0.0, 8.0, 8.0, 22.0, 15.0, 0.0, 0.0],
    aileron_pct=[0.0, 0.0, 18.0, 0.0, -16.0, 0.0, 0.0, 0.0],
    rudder_pct=[0.0, 0.0, 4.0, 0.0, -3.0, 0.0, 0.0, 0.0],
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PlaneSynth trajectory & flight viewer")
    parser.add_argument(
        "--mode",
        choices=["curve", "curve-anim", "sim", "sim-anim", "realtime", "sensors"],
        default="sim-anim",
        help="Visualization, simulation, or sensor generation mode (default: sim-anim)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Build the trajectory/figure without opening a browser window",
    )
    parser.add_argument(
        "--replay",
        nargs="?",
        const="",
        default=None,
        metavar="SESSION",
        help=(
            "Start the realtime viewer in Replay mode, optionally pre-selecting a saved "
            "session name or external session folder/CSV path."
        ),
    )
    parser.add_argument(
        "--validation",
        nargs="*",
        default=None,
        metavar=("PRED_FILE", "SESSION"),
        help=(
            "Start the realtime viewer in Validation mode, optionally pre-selecting "
            "PRED_FILE and SESSION."
        ),
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Session name or trajectory CSV path (used with --mode sensors)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path for synthetic sensors (default: inside session dir or .output/sensors.csv)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for synthetic sensor generation",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    params = AircraftParams()

    if args.replay is not None and args.validation is not None:
        parser.error("Cannot specify both --replay and --validation.")

    if (args.replay is not None or args.validation is not None) and args.mode not in ("realtime", "sim-anim"):
        parser.error("--replay and --validation are only supported with --mode realtime.")

    def _resolve_session_arg(raw: str | None) -> str | None:
        if raw is None or not raw.strip():
            return None
        val = raw.strip()
        saved_dir = Path(".data") / "sessions" / val
        if saved_dir.is_dir():
            return val
        literal = Path(val)
        if literal.exists():
            return str(literal)
        parser.error(f"Session or trajectory file not found: {val}")
        return None

    if args.replay is not None:
        session_arg = _resolve_session_arg(args.replay)
        launch_realtime_viewer(
            params=params,
            initial_state=AircraftState.parked_on_ground(),
            open_browser=not args.no_show,
            initial_mode="replay",
            initial_session=session_arg,
        )
        return

    if args.validation is not None:
        if len(args.validation) > 2:
            parser.error("--validation accepts 0, 1, or 2 arguments: [PRED_FILE [SESSION]]")
        pred_file = Path(args.validation[0]) if len(args.validation) >= 1 else None
        if pred_file is not None and not pred_file.is_file():
            parser.error(f"Trajectory prediction file not found: {pred_file}")
        val_session = _resolve_session_arg(args.validation[1]) if len(args.validation) == 2 else None
        launch_realtime_viewer(
            params=params,
            initial_state=AircraftState.parked_on_ground(),
            open_browser=not args.no_show,
            initial_mode="validation",
            initial_session=val_session,
            prediction_path=pred_file,
        )
        return

    if args.mode == "sensors":
        if not args.session:
            parser.error("--mode sensors requires --session <session_name_or_trajectory_csv>")
        src = Path(args.session)
        if not src.exists():
            candidate = Path(".data") / "sessions" / args.session
            if candidate.exists():
                src = candidate
            else:
                parser.error(f"Session or trajectory file not found: {args.session}")
        cfg = SensorSuiteConfig(seed=args.seed)
        dataset = generate_sensor_data(src, config=cfg)
        if args.output:
            out_csv = Path(args.output)
        elif src.is_dir():
            out_csv = src / "sensors.csv"
        else:
            out_csv = Path(".output") / "sensors.csv"
        csv_path, meta_path = save_sensor_data(dataset, out_csv)
        print(f"Saved synthetic sensors: {csv_path} (metadata: {meta_path})")
        return

    if args.mode == "realtime":
        launch_realtime_viewer(
            params=params,
            initial_state=AircraftState.parked_on_ground(),
            open_browser=not args.no_show,
        )
        return

    initial_state = AircraftState.from_cruise()

    if args.mode in ("curve", "curve-anim"):
        traj = interpolate_trajectory(SAMPLE_WAYPOINTS, n_samples=250, method="pchip")
        if args.mode == "curve":
            fig = plot_trajectory_3d(traj, strip_width=6.0, yaw_stride=5, title="Curve Trajectory")
        else:
            fig = plot_trajectory_animated(
                traj, strip_width=6.0, yaw_stride=5, title="Animated Curve Trajectory"
            )
    else:
        traj = simulate_trajectory(
            params=params,
            controls=SAMPLE_CONTROLS,
            duration=14.0,
            dt=0.02,
            initial_state=initial_state,
        )
        if args.mode == "sim":
            fig = plot_trajectory_3d(
                traj, strip_width=6.0, yaw_stride=12, title="Simulated 6-DOF Trajectory"
            )
        else:
            fig = plot_trajectory_animated(
                traj, strip_width=6.0, yaw_stride=12, title="Animated 6-DOF Flight Trajectory"
            )

    if not args.no_show:
        fig.show()


if __name__ == "__main__":
    main()
