"""Compare a local Ax client with a timed, hypothetical grid scan."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import cycle, product
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ax.api.client import Client
from ax.api.configs import RangeParameterConfig
from ax.core.observation import ObservationFeatures
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from beamline_bayesian_playground.m4_mirror_scan_simulation.agent import (
    EXPLORATION_BETA,
    INITIALIZATION_TRIALS,
    RX_BOUNDS,
    TY_BOUNDS,
    configure_exploration,
)
from beamline_bayesian_playground.m4_mirror_scan_simulation.compare_ax_scan import (
    fit_model,
)
from beamline_bayesian_playground.m4_mirror_scan_simulation.simulation_devices import (
    SIMULATION_SCANS,
    GridInterpolator,
    read_spec_data,
)

METRIC = "beam_focus_evalkuator"
MOVE_TIME = 16.0


@dataclass(frozen=True)
class ScanSpace:
    ty: tuple[float, float]
    rx: tuple[float, float]


DEFAULT_SPACE = ScanSpace(TY_BOUNDS, RX_BOUNDS)


def scan_space(grid: pd.DataFrame) -> ScanSpace:
    ty = grid.index.get_level_values("M4S:Ty").to_numpy(dtype=float)
    rx = grid.index.get_level_values("M4S:Rx").to_numpy(dtype=float)
    return ScanSpace((float(ty.min()), float(ty.max())), (float(rx.min()), float(rx.max())))


def display_time_unit(duration: float) -> tuple[float, str]:
    if duration >= 3600:
        return 3600, "h"
    if duration >= 60:
        return 60, "min"
    return 1, "s"


class ScanClock:
    """Advance simulated time during motion/readout only, not Ax computation."""

    def __init__(self, scale_time: float) -> None:
        self.scale_time = scale_time
        self._elapsed = 0.0
        self._started: float | None = None
        self._duration = 0.0
        self._lock = Lock()

    @property
    def elapsed(self) -> float:
        with self._lock:
            if self._started is None:
                return self._elapsed
            return self._elapsed + min(
                (time.monotonic() - self._started) * self.scale_time, self._duration
            )

    def advance(self, seconds: float, stop: Event) -> bool:
        with self._lock:
            started = time.monotonic()
            self._started = started
            self._duration = seconds
        interrupted = stop.wait(seconds / self.scale_time)
        with self._lock:
            self._elapsed += (
                min((time.monotonic() - started) * self.scale_time, seconds)
                if interrupted
                else seconds
            )
            self._started = None
        return not interrupted


def create_client(acquisition: str, space: ScanSpace = DEFAULT_SPACE) -> Client:
    client = Client()
    client.configure_experiment(
        name="live_scan_comparison",
        parameters=[
            RangeParameterConfig(name="m4_ty", bounds=space.ty, parameter_type="float"),
            RangeParameterConfig(name="m4_rx", bounds=space.rx, parameter_type="float"),
        ],
    )
    client.configure_optimization(objective=f"-{METRIC}")
    if acquisition == "explore":
        configure_exploration(client)
    return client


def coordinate_mesh(
    size: int | tuple[int, int], *, cell_centers: bool = False, space: ScanSpace = DEFAULT_SPACE
) -> tuple[np.ndarray, np.ndarray]:
    """Return Ty/Rx meshes with Ty along rows and Rx along columns."""
    shape = (size, size) if isinstance(size, int) else size
    ty_fractions, rx_fractions = (
        (np.arange(count) + 0.5) / count if cell_centers else np.linspace(0, 1, count)
        for count in shape
    )
    rx, ty = np.meshgrid(
        space.rx[0] + rx_fractions * (space.rx[1] - space.rx[0]),
        space.ty[0] + ty_fractions * (space.ty[1] - space.ty[0]),
    )
    return ty, rx


def reference_minimum(grid: pd.DataFrame, space: ScanSpace = DEFAULT_SPACE) -> float:
    """Find an exact interpolated minimum when a measured global minimum is in bounds."""
    values = grid.iloc[:, 0]
    minimum = float(values.min())
    minima = grid.loc[values == minimum]
    ty = minima.index.get_level_values("M4S:Ty").to_numpy(dtype=float)
    rx = minima.index.get_level_values("M4S:Rx").to_numpy(dtype=float)
    inside = (ty >= space.ty[0]) & (ty <= space.ty[1]) & (rx >= space.rx[0]) & (rx <= space.rx[1])
    # Interpolation and boundary clamping are convex combinations of measured values.
    if not inside.any():
        raise ValueError(
            "No global measured minimum is inside the search bounds; "
            "cannot establish the exact interpolated reference minimum"
        )
    return minimum


def device_surface(interpolator: GridInterpolator, ty: np.ndarray, rx: np.ndarray) -> np.ndarray:
    return np.array(
        [
            interpolator.interpolate(float(x), float(y))
            for y, x in zip(ty.flat, rx.flat, strict=True)
        ]
    ).reshape(ty.shape)


def predict_surface(client: Client, ty: np.ndarray, rx: np.ndarray) -> np.ndarray:
    adapter = fit_model(client)
    means, _ = adapter.predict(
        observation_features=[
            ObservationFeatures(parameters={"m4_ty": float(y), "m4_rx": float(x)})
            for y, x in zip(ty.flat, rx.flat, strict=True)
        ]
    )
    prediction = np.asarray(means[METRIC], dtype=float).reshape(ty.shape)
    if not np.isfinite(prediction).all():
        raise ValueError("The agent returned non-finite FWHM predictions")
    return prediction


@dataclass
class AgentMeasurement:
    ty: float
    rx: float
    value: float
    elapsed: float
    prediction: np.ndarray


def run_agent(
    client: Client,
    interpolator: GridInterpolator,
    ty: np.ndarray,
    rx: np.ndarray,
    clock: ScanClock,
    duration: float,
    stop: Event,
    measurements: Queue[AgentMeasurement],
) -> None:
    while not stop.is_set() and clock.elapsed < duration:
        trials = client.get_next_trials(max_trials=1)
        if len(trials) != 1:
            raise RuntimeError("The agent did not generate exactly one trial")
        trial, parameters = next(iter(trials.items()))
        y, x = float(parameters["m4_ty"]), float(parameters["m4_rx"])
        if not np.isfinite([y, x]).all():
            raise ValueError("The simulated motor positions must be finite")
        remaining = duration - clock.elapsed
        if remaining <= 0 or not clock.advance(min(MOVE_TIME, remaining), stop):
            return
        if MOVE_TIME >= remaining or clock.elapsed >= duration:
            return
        value = interpolator.interpolate(x, y)
        if not np.isfinite([y, x, value]).all():
            raise ValueError("The simulated positions and FWHM must be finite")
        elapsed = clock.elapsed
        client.complete_trial(trial_index=trial, raw_data={METRIC: value})
        prediction = predict_surface(client, ty, rx)
        measurements.put(AgentMeasurement(y, x, value, elapsed, prediction))


class ComparisonPlot:
    def __init__(
        self,
        truth: np.ndarray,
        grid_size: int | tuple[int, int],
        minimum: float,
        *,
        space: ScanSpace = DEFAULT_SPACE,
        duration: float = 0,
        acquisition: str = "explore",
        device_name: str = "Local Ax client",
        figure: Figure | None = None,
    ) -> None:
        with plt.rc_context({"toolbar": "None"}):
            self.figure = (
                figure if figure is not None else plt.figure(figsize=(16, 9), layout="constrained")
            )
        self.figure.clear()
        self.simulator_title = self.figure.suptitle(
            "Bluesky-Adaptive Simulator", fontsize=36, fontweight="bold"
        )
        self.time_divisor, self.time_unit = display_time_unit(duration)
        self.display_time_factor = 1 / self.time_divisor
        panels = self.figure.subplot_mosaic(
            [
                ["header", "header", "header"],
                ["agent", "grid", "truth"],
                ["history", "history", "history"],
            ],
            gridspec_kw={"height_ratios": [0.5, 1, 0.65]},
        )
        header = panels["header"]
        header.set_axis_off()
        if acquisition == "explore":
            mode = "Exploratory Mode"
            options = (
                f"fast GP; init budget={INITIALIZATION_TRIALS} (center + Sobol);\n"
                f"qUpperConfidenceBound, beta={EXPLORATION_BETA:g};\n"
                "repeat 1 Bayesian + 2 Sobol trials;\n"
                "minimize vertical FWHM"
            )
        else:
            mode = "Optimization Mode"
            options = (
                "Ax defaults: fast GP; init budget=5;\n"
                "center + Sobol; automatic acquisition:\n"
                "qLogNoisyExpectedImprovement;\n"
                "Bayesian trials only; minimize vertical FWHM"
            )
        self.mode_label = header.text(0, 1, mode, ha="left", va="top", fontsize=32)
        self.mode_options = header.annotate(
            f"({options})",
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, -40),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=16,
        )
        self.device_label = header.text(1, 1, device_name, ha="right", va="top", fontsize=24)
        self.title = header.annotate(
            "",
            xy=(1, 1),
            xycoords="axes fraction",
            xytext=(0, -32),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=20,
        )
        self.axes = [panels[name] for name in ("agent", "grid", "truth")]
        for axis in self.axes[1:]:
            axis.sharex(self.axes[0])
            axis.sharey(self.axes[0])
            axis.tick_params(labelleft=False)
        shape = (grid_size, grid_size) if isinstance(grid_size, int) else grid_size
        self.grid = np.full(shape, np.nan)
        self.images = []
        for index, (axis, values) in enumerate(
            zip(self.axes, (np.full_like(truth, np.nan), self.grid, truth), strict=True)
        ):
            rx_step = (space.rx[1] - space.rx[0]) / (values.shape[1] - 1)
            ty_step = (space.ty[1] - space.ty[0]) / (values.shape[0] - 1)
            # Center cells on evaluated coordinates, including the endpoints.
            extent = (
                space.rx[0] - rx_step / 2,
                space.rx[1] + rx_step / 2,
                space.ty[0] - ty_step / 2,
                space.ty[1] + ty_step / 2,
            )
            if index == 1:
                extent = (*space.rx, *space.ty)
            image = axis.imshow(
                values,
                origin="lower",
                extent=extent,
                aspect="auto",
                interpolation="nearest" if index == 1 else "bilinear",
                interpolation_stage="data",
                cmap="viridis",
                vmin=float(truth.min()),
                vmax=float(truth.max()),
            )
            self.images.append(image)
        for axis in self.axes:
            axis.set_xlabel("M4S:Rx", fontsize=18)
            axis.tick_params(labelsize=14)
            axis.set_xlim(space.rx)
            axis.set_ylim(space.ty)
        self.axes[0].xaxis.set_major_locator(MaxNLocator(4))
        self.axes[0].yaxis.set_major_locator(MaxNLocator(5))
        self.axes[0].set_ylabel("M4S:Ty", fontsize=18)
        self.axes[0].set_title("Agent prediction\nWaiting for data", fontsize=22)
        self.axes[1].set_title(
            f"Simulated grid\n0/{self.grid.size} points\nBlank = unmeasured", fontsize=22
        )
        self.axes[2].set_title(
            f"Actual space\nInterpolated output\nMin = {minimum:.4g}", fontsize=22
        )
        (self.agent_points,) = self.axes[0].plot(
            [], [], "w.", markersize=4, label="Measured points"
        )
        self.axes[0].legend(loc="upper right", fontsize=18)
        colorbar = self.figure.colorbar(self.images[2], ax=list(self.axes))
        colorbar.set_label("Vertical FWHM (pixels)", fontsize=18)
        colorbar.ax.tick_params(labelsize=14)
        self.history_axis = panels["history"]
        (self.agent_history,) = self.history_axis.step([], [], where="post", label="Ax best so far")
        self.minimum_line = self.history_axis.axhline(
            minimum, color="red", label=f"Actual min = {minimum:.6g}"
        )
        self.agent_times: list[float] = []
        self.agent_best: list[float] = []
        self.history_axis.set_title("Best-so-far FWHM - lower is better", fontsize=22)
        self.history_axis.set_xlabel(f"Elapsed time ({self.time_unit})", fontsize=18)
        self.history_axis.set_ylabel("Vertical FWHM (pixels)", fontsize=18)
        self.history_axis.tick_params(labelsize=14)
        self.history_axis.xaxis.set_major_locator(MaxNLocator(6))
        self.history_axis.grid(alpha=0.25)
        self.history_axis.legend(
            loc="upper right",
            fontsize=18,
            ncols=2,
            columnspacing=1,
            handlelength=1.5,
            handletextpad=0.5,
        )

    def update_agent(
        self,
        prediction: np.ndarray,
        samples: list[tuple[float, float]],
        best: float,
        rmse: float,
        elapsed: float,
    ) -> None:
        self.images[0].set_data(prediction)
        self.agent_points.set_data([rx for ty, rx in samples], [ty for ty, rx in samples])
        self.axes[0].set_title(
            f"Agent: {len(samples)} points\nBest so far = {best:.4g}\nPrediction RMSE = {rmse:.4g}",
            fontsize=22,
        )
        self.agent_times.append(elapsed)
        self.agent_best.append(best)

    def update_grid(self, index: int, value: float) -> None:
        self.grid.flat[index] = value
        self.images[1].set_data(np.ma.masked_invalid(self.grid))
        self.axes[1].set_title(
            f"Simulated grid\n{index + 1}/{self.grid.size} points\n"
            f"Best so far = {np.nanmin(self.grid):.4g}",
            fontsize=22,
        )

    def update_elapsed(self, elapsed: float) -> None:
        if self.agent_times:
            self.agent_history.set_data(
                np.array([*self.agent_times, max(elapsed, self.agent_times[-1])])
                * self.display_time_factor,
                [*self.agent_best, self.agent_best[-1]],
            )
        self.history_axis.relim()
        self.history_axis.autoscale_view()
        self.history_axis.set_xlim(0, max(elapsed, 0.01) * self.display_time_factor)


def run_comparison(
    interpolator: GridInterpolator,
    *,
    client: Client,
    minimum: float,
    grid_size: int | tuple[int, int],
    resolution: int,
    scale_time: float,
    pause: float,
    space: ScanSpace = DEFAULT_SPACE,
    device_name: str = "Local Ax client",
    acquisition: str = "explore",
    figure: Figure | None = None,
) -> Figure:
    ty, rx = coordinate_mesh(resolution, space=space)
    truth = device_surface(interpolator, ty, rx)
    grid_ty, grid_rx = coordinate_mesh(grid_size, cell_centers=True, space=space)
    total_points = grid_ty.size
    grid_times = np.arange(1, total_points + 1) * MOVE_TIME
    duration = float(grid_times[-1])
    divisor, unit = display_time_unit(duration)
    print(f"Simulated grid duration: {duration / divisor:.2f}{unit}", flush=True)
    plot = ComparisonPlot(
        truth,
        grid_size,
        minimum,
        space=space,
        duration=duration,
        acquisition=acquisition,
        device_name=device_name,
        figure=figure,
    )
    samples: list[tuple[float, float]] = []
    best = float("inf")
    grid_count = 0
    plt.show(block=False)
    plt.pause(pause)

    stop = Event()
    measurements: Queue[AgentMeasurement] = Queue()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="comparison-agent")
    clock = ScanClock(scale_time)
    worker = executor.submit(
        run_agent,
        client,
        interpolator,
        ty,
        rx,
        clock,
        duration,
        stop,
        measurements,
    )
    try:
        while True:
            if not plt.fignum_exists(plot.figure.number):
                raise InterruptedError("Comparison window closed before the scans completed")
            if worker.done():
                worker.result()
                elapsed = duration
            else:
                elapsed = min(clock.elapsed, duration)
            due = int(np.searchsorted(grid_times, elapsed, side="right"))
            while grid_count < due:
                y, x = float(grid_ty.flat[grid_count]), float(grid_rx.flat[grid_count])
                value = interpolator.interpolate(x, y)
                plot.update_grid(grid_count, value)
                grid_count += 1
            if grid_count == total_points:
                stop.set()
            try:
                measurement = measurements.get_nowait()
            except Empty:
                measurement = None
            if measurement is not None:
                samples.append((measurement.ty, measurement.rx))
                best = min(best, measurement.value)
                rmse = float(np.sqrt(np.mean((measurement.prediction - truth) ** 2)))
                plot.update_agent(measurement.prediction, samples, best, rmse, measurement.elapsed)
                print(
                    f"Agent measurement {len(samples)} at "
                    f"{measurement.elapsed * plot.display_time_factor:.1f}{plot.time_unit}: "
                    f"best={best:.6g}; simulated grid {grid_count}/{total_points}",
                    flush=True,
                )
            plot.update_elapsed(elapsed)
            plot.title.set_text(
                f"{elapsed * plot.display_time_factor:.1f}/"
                f"{duration * plot.display_time_factor:.1f} "
                f"{plot.time_unit} | {scale_time:g}x speed"
            )
            if worker.done():
                worker.result()
                if measurements.empty() and grid_count == total_points:
                    break
            plot.figure.canvas.draw_idle()
            plt.pause(pause)
    finally:
        stop.set()
        executor.shutdown(wait=True, cancel_futures=True)

    return plot.figure


def wait_for_next_scan(figure: Figure) -> None:
    deadline = time.monotonic() + 5
    while (remaining := deadline - time.monotonic()) > 0:
        if not plt.fignum_exists(figure.number):
            raise InterruptedError("Comparison window closed between scans")
        plt.pause(min(0.1, remaining))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid-size",
        type=int,
        nargs="+",
        default=[10, 20],
        help="Grid points along Ty and Rx (default: 10 20); one value makes a square grid",
    )
    parser.add_argument(
        "--resolution", type=int, default=60, help="Prediction/truth points per axis"
    )
    parser.add_argument(
        "--scan",
        type=Path,
        help="Repeat one custom S1 scan instead of cycling through the simulation devices",
    )
    parser.add_argument(
        "--acquisition",
        choices=("both", "explore", "default"),
        default="both",
        help="Cycle both strategies (default), or select exploration or Ax's default optimization",
    )
    parser.add_argument(
        "--scale-time",
        type=float,
        default=1.0,
        help="Accelerate simulated motion/readout (20 means 20 times faster); not model fitting",
    )
    parser.add_argument("--pause", type=float, default=0.05, help="Live redraw pause in seconds")
    args = parser.parse_args(argv)
    if len(args.grid_size) not in (1, 2):
        parser.error("--grid-size requires one value or two values (Ty Rx)")
    if min(args.grid_size) < 2 or args.resolution < 2:
        parser.error("--grid-size and --resolution must be at least 2")
    grid_size = (args.grid_size[0], args.grid_size[-1])
    if not np.isfinite(args.pause) or args.pause <= 0:
        parser.error("--pause must be finite and positive")
    if not np.isfinite(args.scale_time) or args.scale_time <= 0:
        parser.error("--scale-time must be finite and positive")

    scans = (
        {args.scan.stem: (args.scan, "S1Xfw", "S1Yfw")}
        if args.scan is not None
        else {
            name: scan for name, scan in SIMULATION_SCANS.items() if name != "mocked_bpm_ue48_09_26"
        }
    )
    acquisitions = ("explore", "default") if args.acquisition == "both" else (args.acquisition,)
    figure = None
    try:
        for run, ((device_name, (path, x_signal, y_signal)), acquisition) in enumerate(
            cycle(product(scans.items(), acquisitions)), start=1
        ):
            _, y_grid = read_spec_data(path, x_signal, y_signal)
            space = scan_space(y_grid)
            print(
                f"Run {run}: {device_name} ({acquisition}); "
                f"move/measurement: {MOVE_TIME:g}s ({args.scale_time:g}x playback)",
                flush=True,
            )
            figure = run_comparison(
                GridInterpolator(y_grid),
                client=create_client(acquisition, space),
                minimum=reference_minimum(y_grid, space),
                grid_size=grid_size,
                resolution=args.resolution,
                scale_time=args.scale_time,
                pause=args.pause,
                space=space,
                device_name=device_name,
                acquisition=acquisition,
                figure=figure,
            )
            print("Scan complete; starting the next device in 5 seconds.", flush=True)
            wait_for_next_scan(figure)
    except (KeyboardInterrupt, InterruptedError) as exc:
        print(f"Stopped scan comparison: {exc or 'interrupted'}", flush=True)
    finally:
        if figure is not None:
            plt.close(figure)


if __name__ == "__main__":
    main()
