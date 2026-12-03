"""Repeat M4 agent scans and plot best-so-far FWHM per Ax client."""

import argparse
import base64
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from ax.api.client import Client
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from plotly.colors import qualitative

from beamline_bayesian_playground.m4_mirror_scan_simulation.evaluator import BeamFocusEvaluator

FONT_FILE = Path(__file__).with_name("fonts") / "SourceSans3-Regular.ttf"
FONT_SIZE_PX = 24  # 18 pt at the CSS reference resolution of 96 dpi.


def write_svg(plotted: pd.DataFrame, median: pd.Series, output: Path, encoded_font: str) -> None:
    fontManager.addfont(FONT_FILE)
    with mpl.rc_context(
        {
            "font.family": "Source Sans 3",
            "font.size": 18,
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.titlesize": 18,
            "figure.titlesize": 18,
            "svg.fonttype": "none",
        }
    ):
        figure = Figure(figsize=(14, 7.5), layout="constrained")
        FigureCanvasSVG(figure)
        axis = figure.subplots()
        for client, data in plotted.groupby("client", sort=True):
            axis.step(
                data["iteration"],
                data["best_fwhm_y"],
                where="post",
                color=qualitative.Plotly[(client - 1) % len(qualitative.Plotly)],
                alpha=0.55,
                linewidth=1.4,
            )
        axis.step(median.index, median, where="post", color="black", linewidth=2.8)
        axis.set(
            title="Best-so-far FWHM (lower is better)",
            xlabel="Iteration",
            ylabel="Vertical FWHM [pixel units]",
            xlim=(1, int(median.index.max())),
        )
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        figure.suptitle(
            f"M4 mirror optimization: {plotted['client'].nunique()} independent Ax clients "
            f"(first {len(median)} iterations)\n"
            "mocked_bpm_ue48_12_11_26 | current exploration strategy"
        )
        buffer = StringIO()
        figure.savefig(buffer, format="svg")
    svg = buffer.getvalue()
    font_css = (
        "@font-face { font-family: 'Source Sans 3'; "
        f"src: url(data:font/ttf;base64,{encoded_font}) format('truetype'); "
        "font-style: normal; font-weight: 400; }"
    )
    if "</style>" not in svg:
        raise ValueError("SVG output is missing the expected style element")
    output.write_text(svg.replace("</style>", f"{font_css}</style>", 1), encoding="utf-8")


def load_trajectory(snapshot: Path, iterations: int | None = None) -> pd.DataFrame:
    data = Client.load_from_json_file(str(snapshot)).summarize().sort_values("trial_index")
    if iterations is None:
        iterations = len(data)
    if iterations < 1:
        raise ValueError(f"{snapshot}: expected at least one completed trial")
    if len(data) != iterations or not data["trial_status"].eq("COMPLETED").all():
        raise ValueError(f"{snapshot}: expected exactly {iterations} completed trials")
    if data["trial_index"].tolist() != list(range(iterations)):
        raise ValueError(f"{snapshot}: expected consecutive trial indices starting at zero")
    data = data.rename(columns={BeamFocusEvaluator.OUTCOME_NAME: "fwhm_y"})
    if not np.isfinite(data["fwhm_y"].to_numpy(dtype=float)).all():
        raise ValueError(f"{snapshot}: non-finite FWHM measurements")
    data["iteration"] = data["trial_index"] + 1
    data["best_fwhm_y"] = data["fwhm_y"].cummin()
    return data


def plot_trajectories(
    output_dir: Path, iterations: int, repeats: int, include_runs: Path | None = None
) -> None:
    figure = go.Figure()
    trajectories = []
    directories: list[tuple[Path, int | None]] = []
    if include_runs is not None:
        if include_runs.resolve() == output_dir.resolve():
            raise ValueError("Included runs must be separate from the output directory")
        directories.extend(
            (directory, None)
            for directory in sorted(include_runs.glob("client_*"))
            if directory.is_dir()
        )
        if not directories:
            raise ValueError(f"{include_runs}: no client directories found")
    directories.extend(
        (output_dir / f"client_{repeat:02d}", iterations)
        for repeat in range(1, repeats + 1)
    )
    for repeat, (directory, expected_iterations) in enumerate(directories, start=1):
        snapshots = sorted(directory.glob("*.json"))
        if len(snapshots) != 1:
            raise ValueError(f"{directory}: expected one snapshot, found {len(snapshots)}")
        data = load_trajectory(snapshots[0], expected_iterations)
        data["client"] = repeat
        data["snapshot"] = str(snapshots[0])
        trajectories.append(data)
    combined = pd.concat(trajectories, ignore_index=True)
    shared_iterations = int(combined.groupby("client").size().min())
    plotted = combined.loc[combined["iteration"] <= shared_iterations]
    for repeat, data in plotted.groupby("client", sort=True):
        color = qualitative.Plotly[(repeat - 1) % len(qualitative.Plotly)]
        figure.add_trace(
            go.Scatter(
                x=data["iteration"],
                y=data["best_fwhm_y"],
                mode="lines",
                name=f"Ax client {repeat}",
                line={"color": color, "width": 1.5, "shape": "hv"},
                opacity=0.55,
                customdata=data[["m4_ty", "m4_rx", "fwhm_y"]],
                hovertemplate=(
                    "Iteration %{x}<br>FWHM: %{y:.4f}"
                    "<br>m4_ty: %{customdata[0]:.3f}<br>m4_rx: %{customdata[1]:.3f}"
                    "<br>Measured FWHM: %{customdata[2]:.4f}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    median = plotted.groupby("iteration")["best_fwhm_y"].median()
    figure.add_trace(
        go.Scatter(
            x=median.index,
            y=median,
            name=f"Median best-so-far (all {len(trajectories)} clients)",
            line={"color": "black", "width": 3, "shape": "hv"},
        ),
    )
    font = {"family": "Source Sans 3", "size": FONT_SIZE_PX, "color": "black"}
    figure.update_xaxes(
        title={"text": "Iteration", "font": font},
        tickfont=font,
        range=[1, shared_iterations],
    )
    figure.update_yaxes(title={"text": "Vertical FWHM [pixel units]", "font": font}, tickfont=font)
    figure.update_layout(
        title={
            "text": (
                f"M4 mirror optimization - {len(trajectories)} Ax clients "
                f"(first {shared_iterations} iterations)"
                "<br>mocked_bpm_ue48_12_11_26 | best-so-far vertical FWHM "
                "(lower is better)"
            ),
            "font": font,
        },
        font=font,
        hoverlabel={"font": font},
        template="plotly_white",
        width=1400,
        height=750,
        showlegend=False,
        margin={"t": 130, "b": 95, "l": 120},
    )
    combined.to_csv(output_dir / "trajectories.csv", index=False)
    encoded_font = base64.b64encode(FONT_FILE.read_bytes()).decode("ascii")
    font_css = (
        "<style>@font-face { font-family: 'Source Sans 3'; "
        f"src: url(data:font/ttf;base64,{encoded_font}) format('truetype'); "
        "font-style: normal; font-weight: 400; } "
        ".js-plotly-plot text { font-family: 'Source Sans 3', sans-serif !important; }</style>"
    )
    html = figure.to_html(include_plotlyjs=True)
    html = html.replace("</head>", f"{font_css}</head>", 1)
    (output_dir / "fwhm_trajectories.html").write_text(html, encoding="utf-8")
    write_svg(plotted, median, output_dir / "fwhm_trajectories.svg", encoded_font)
    print(combined.groupby("client")["fwhm_y"].agg(["count", "first", "min", "last"]))
    print(f"Wrote {output_dir / 'fwhm_trajectories.html'}", flush=True)
    print(f"Wrote {output_dir / 'fwhm_trajectories.svg'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=Path("fwhm_trajectory_runs"))
    parser.add_argument("--acquisition", choices=("explore", "default"), default="explore")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--include-runs",
        type=Path,
        help="Also plot saved clients from this directory, up to the shared iteration count",
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 1:
        parser.error("--iterations and --repeats must be positive")
    if not args.plot_only:
        for repeat in range(1, args.repeats + 1):
            directory = args.output_dir / f"client_{repeat:02d}"
            if directory.exists():
                parser.error(f"{directory} already exists; choose a fresh --output-dir")
        for repeat in range(1, args.repeats + 1):
            directory = args.output_dir / f"client_{repeat:02d}"
            directory.mkdir(parents=True)
            print(f"Running Ax client {repeat}/{args.repeats}", flush=True)
            with (directory / "agent.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable, "-u", "-m",
                        "beamline_bayesian_playground.m4_mirror_scan_simulation.agent",
                        "--iterations", str(args.iterations),
                        "--output-dir", str(directory),
                        "--acquisition", args.acquisition,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                    check=True,
                )
    plot_trajectories(args.output_dir, args.iterations, args.repeats, args.include_runs)


if __name__ == "__main__":
    main()
