"""Charts for benchmark results, readable on screen and in print.

Every test or training run can turn its saved results into figures, so a
result is seen as well as read. The charts follow one style: thin marks,
light grids, two colours from a validated categorical palette, and a
second cue (line style or hatching) so they still read in black and white.

Only public-dataset results go into docs/figures; charts about the case
collection stay in outputs/, like everything else about it.

Commands that draw charts open them at the end in the computer's own
image viewer (offline), unless they are run with --no-show.
"""

import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.photo_description_eval import (
    describe_rate,
)


# Categorical slots 1 and 2, and the chart ink, of the validated palette.
FIRST = "#2a78d6"
SECOND = "#eb6834"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# IEEE column widths, in inches.
SINGLE_COLUMN = 3.5
DOUBLE_COLUMN = 7.16

DPI = 300


def use_style() -> None:
    """One look for every chart."""

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": SECONDARY_INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": SECONDARY_INK,
            "ytick.color": SECONDARY_INK,
            "text.color": INK,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def roc_points(
    scores: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """False-alarm and catch rates at every threshold, from (0, 0) to (1, 1).

    A photo counts as flagged when its score is at or above the threshold;
    tied scores move together, so ties draw a diagonal step.
    """

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]

    # The last photo of each run of tied scores.
    ends = np.flatnonzero(np.diff(scores) != 0)
    ends = np.append(ends, scores.size - 1)

    caught = np.cumsum(labels)[ends]
    false_alarms = np.cumsum(~labels)[ends]

    return (
        np.concatenate([[0.0], false_alarms / max(1, (~labels).sum())]),
        np.concatenate([[0.0], caught / max(1, labels.sum())]),
    )


def percent(
    rate: float,
) -> str:
    """'15%', or '0.7%' below 10%, so small rates are not rounded away."""

    if rate == 0:
        return "0%"

    return f"{rate:.1%}" if rate < 0.1 else f"{rate:.0%}"


def rule_point(
    scores: np.ndarray,
    labels: np.ndarray,
    level: float,
) -> tuple[float, float]:
    """False-alarm and catch rates of one decision rule (score >= level)."""

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    flagged = scores >= level

    return float(flagged[~labels].mean()), float(flagged[labels].mean())


def interval_bars(
    axis,
    rows: list[tuple[str, list[tuple[int, int]]]],
    series: list[str],
) -> None:
    """Horizontal bars of rates with 95% intervals, one group per row.

    rows: (group name, [(count, total) for each series]).
    """

    colours = (FIRST, SECOND)
    hatches = ("", "////")
    height = 0.36
    positions = np.arange(len(rows))[::-1]

    for index, name in enumerate(series):
        # Bars of one row are centred on its label.
        offset = ((len(series) - 1) / 2 - index) * height

        for position, (_, counts) in zip(positions, rows):
            count, total = counts[index]

            if not total:
                continue

            rate = describe_rate(count, total)
            y = position + offset

            axis.barh(
                y,
                rate["rate"],
                height=height - 0.04,
                color=colours[index],
                hatch=hatches[index],
                edgecolor="white",
                linewidth=0,
                label=name if position == positions[0] else None,
            )
            axis.errorbar(
                rate["rate"],
                y,
                xerr=[[rate["rate"] - rate["ci_low"]], [rate["ci_high"] - rate["rate"]]],
                color=INK,
                linewidth=0.8,
                capsize=2,
            )
            axis.text(
                rate["ci_high"] + 0.015,
                y,
                f"{percent(rate['rate'])}  ({count} of {total})",
                va="center",
                fontsize=7,
                color=SECONDARY_INK,
            )

    axis.set_yticks(positions, [name for name, _ in rows])
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)


def open_figures(
    paths: list[Path],
    opener=None,
) -> None:
    """Show saved charts in the default image viewer; a failure only prints why."""

    if opener is None:
        if sys.platform == "win32":
            opener = os.startfile
        else:
            command = "open" if sys.platform == "darwin" else "xdg-open"
            opener = lambda path: subprocess.run([command, str(path)], check=False)

    for path in paths:
        try:
            opener(path)

        except OSError as error:
            print(f"Could not open {path}: {error}")


def save(
    figure,
    path: Path,
) -> Path:
    """Write the chart as a PNG and close it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)

    return path
