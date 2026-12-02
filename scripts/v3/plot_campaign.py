#!/usr/bin/env python3
"""Plot screened Pareto candidates from a completed, validated campaign report.

Reads only campaign_report.json; never reads or rewrites source-run artifacts.
Writes PNG and editable SVG into a new or empty directory outside source runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


COLORS = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "D": "#CC79A7"}
MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D"}
MIB = 1024**2


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _number(value: Any, label: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"invalid {label}")
    return float(value)


def read_report(path: str | Path) -> dict[str, Any]:
    """Check the report contract and plotted values without opening source runs."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(report, dict) and report.get("format_version") == 3,
             "expected a v3 campaign_report.json from summarize_campaign.py")
    _require(report.get("status") == "complete_order_policy_grid",
             "plotting requires a completed order/policy campaign report")
    _require(not report.get("incomplete_runs") and not report.get("rejected_completed_runs"),
             "campaign report still contains incomplete or rejected runs")
    runs = report.get("runs", [])
    _require(bool(runs), "campaign report has no validated runs")
    for run in runs:
        label = str(run["run_id"])
        _require(run.get("validation") == "passed", f"{label}: run validation did not pass")
        order, steps = run["order"], run["steps"]
        _require(bool(order) and len(steps) == len(order), f"{label}: incomplete admission steps")
        for index, step in enumerate(steps):
            prefix = f"{label}/step{index}"
            _require(step["index"] == index and step["scene_id"] == order[index],
                     f"{prefix}: admission order mismatch")
            screen = step.get("selected_screen", {})
            _require(screen.get("evaluation_stage") == "screen" and screen.get("subset") is True
                     and screen.get("subset_size") == 2048, f"{prefix}: expected dev subset2048 screen")
            points = step.get("frontier", [])
            _require(bool(points) and len(points) == step["frontier_size"] <= step["candidate_count"],
                     f"{prefix}: inconsistent frontier size")
            ids = [point["candidate_id"] for point in points]
            _require(len(ids) == len(set(ids)), f"{prefix}: duplicated frontier candidate")
            selected = [point for point in points if point.get("selected") is True]
            _require(len(selected) == 1 and selected[0]["candidate_id"] == step["selected_candidate_id"],
                     f"{prefix}: selected candidate mismatch")
            for point in points:
                _require(point["family"] in COLORS, f"{prefix}: unknown candidate family")
                vector = point["vector"]
                size = _number(vector["deployment_bytes"], f"{prefix}/deployment_bytes")
                score = _number(vector["macro_f1"], f"{prefix}/macro_f1")
                _require(size >= 0 and size.is_integer(), f"{prefix}: deployment bytes must be a nonnegative integer")
                _require(0 <= score <= 1, f"{prefix}: Macro F1 must lie in [0, 1]")
    return report


def _render(report: Mapping[str, Any], output: Path, dpi: int) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    runs = report["runs"]
    nrows, ncols = len(runs), max(len(run["steps"]) for run in runs)
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
             "axes.spines.top": False, "axes.spines.right": False,
             "svg.fonttype": "none", "axes.axisbelow": True}
    with plt.rc_context(style):
        fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                                 figsize=(4.4 * ncols + 1.1, 3.1 * nrows + 2.0))
        fig.subplots_adjust(left=.085, right=.985, bottom=.12, top=.87, wspace=.25, hspace=.46)
        try:
            for row, run in enumerate(runs):
                for col, step in enumerate(run["steps"]):
                    ax = axes[row, col]
                    points = step["frontier"]
                    for family in COLORS:
                        members = [point for point in points if point["family"] == family]
                        if members:
                            ax.scatter([point["vector"]["deployment_bytes"] / MIB for point in members],
                                       [point["vector"]["macro_f1"] for point in members],
                                       c=COLORS[family], marker=MARKERS[family], s=52,
                                       edgecolors="white", linewidths=.5, zorder=3)
                    chosen = next(point for point in points if point["selected"])
                    ax.scatter(chosen["vector"]["deployment_bytes"] / MIB, chosen["vector"]["macro_f1"],
                               c=COLORS[chosen["family"]], marker="*", s=185,
                               edgecolors="black", linewidths=1.1, zorder=5)
                    overlaps = Counter((point["vector"]["deployment_bytes"], point["vector"]["macro_f1"])
                                       for point in points)
                    for (size, score), count in overlaps.items():
                        if count > 1:
                            ax.annotate(f"×{count}", (size / MIB, score), xytext=(7, 8),
                                        textcoords="offset points", fontsize=8, zorder=6)
                    ax.set_title(f"Step {step['index'] + 1}: +{step['scene_id']}\n"
                                 f"Frontier: {len(points)} / {step['candidate_count']} candidates", loc="left", pad=10)
                    xs = [point["vector"]["deployment_bytes"] / MIB for point in points]
                    padding = max((max(xs) - min(xs)) * .09, max(xs) * .03, .03)
                    ax.set_xlim(max(0, min(xs) - padding), max(xs) + padding)
                    ax.set_ylim(-.025, 1.025)
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
                    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                    ax.grid(axis="y", color="#dddddd", linewidth=.6)
                for col in range(len(run["steps"]), ncols):
                    axes[row, col].set_visible(False)
                box = axes[row, 0].get_position()
                fig.text(.014, (box.y0 + box.y1) / 2,
                         f"{run['run_id']}\n{run['policy']}; seed {run['seed']}",
                         va="center", ha="center", rotation=90, fontsize=10)
            handles = [Line2D([], [], linestyle="none", marker=MARKERS[family], color=COLORS[family],
                              markersize=7, label=f"Family {family}") for family in COLORS]
            handles.append(Line2D([], [], linestyle="none", marker="*", markerfacecolor="white",
                                  markeredgecolor="black", markersize=12, label="Selected"))
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .985),
                       ncol=5, frameon=False)
            fig.supxlabel("Whole-system deployment (MiB; 1 MiB = 1,048,576 actual file bytes)", y=.075, fontsize=11)
            fig.supylabel("Macro F1 across seen scenes (screen)", x=.05, fontsize=11)
            fig.text(.53, .025,
                     "Uniform deterministic dev subset: up to 2,048 examples per seen scene. All non-dominated candidates are shown.\n"
                     "This is a 2-D projection of the full selection vector; no interpolation. X scales vary by panel; ×N denotes coincident points.\n"
                     "Selected full-dev rechecks and Independent routing-subset scores are not plotted together.",
                     ha="center", va="center", fontsize=9, linespacing=1.5)
            paths = {extension: output / f"pareto_panels.{extension}" for extension in ("png", "svg")}
            for path in paths.values():
                fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=.15)
            return {extension: str(path) for extension, path in paths.items()}
        finally:
            plt.close(fig)


def plot_campaign(report_path: str | Path, output_dir: str | Path, *, dpi: int = 300) -> dict[str, str]:
    """Export only validated report points, preserving every source artifact."""
    _require(isinstance(dpi, int) and dpi >= 72, "dpi must be an integer of at least 72")
    report_path, output = Path(report_path).resolve(), Path(output_dir).resolve()
    report = read_report(report_path)
    for run in report["runs"]:
        sources = [run["source"], *(step["source"] for step in run["steps"])]
        for source in sources:
            _require(not output.is_relative_to(Path(source).resolve()), "plot output must be outside source-run directories")
    if output.exists():
        _require(output.is_dir() and not any(output.iterdir()), f"plot output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    # Keep matplotlib's font cache out of source runs and restricted home paths.
    previous = os.environ.get("MPLCONFIGDIR")
    with tempfile.TemporaryDirectory(prefix="v3-plot-matplotlib-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        try:
            return _render(report, output, dpi)
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = previous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="completed validated campaign_report.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="new or empty directory outside source runs")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default: 300)")
    args = parser.parse_args()
    try:
        paths = plot_campaign(args.report, args.output_dir, dpi=args.dpi)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        parser.exit(1, f"plot_campaign: {error}\n")
    print(json.dumps(paths, ensure_ascii=False))


if __name__ == "__main__":
    main()
