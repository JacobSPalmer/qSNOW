"""Matplotlib figures comparing profiling sweeps across code distance.

`profiling.py` draws one sweep's LER *distribution* per distance. This module compares
whole sweeps against each other as distance grows: the median LER, the suppression
factor Λ per +2 step and fitted overall, and the time each sweep took. The numbers come
from `qsnow.experiments.profiling.analysis`, which `scaling_summary` tabulates.

Every figure takes `series`, a `{(style_key, color_key): ProfileRunSet}` map: colour
follows `color_key` and line style (or hatching) `style_key`, so two factors of a study
(a seam regime and a layout, say) read off one figure. An optional `reference` run set
is drawn in black.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Tuple, Union

import numpy as np

from qsnow.experiments.profiling.analysis import (
    SeriesKey,
    runtime_frame,
    series_frames,
    step_suppression,
    try_lambda_fit,
)
from qsnow.experiments.profiling.runs import RUNTIME_PHASES, ProfileRun, ProfileRunSet
from qsnow.helpers.paths import PathLike

from ._figures import finish_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "GuideLine",
    "lambda_fit_plot",
    "lambda_step_plot",
    "median_ler_plot",
    "runtime_plot",
]

GuideLine = Tuple[float, str, str]
"""A dashed reference line: `(position, label, color)`.

An empty label draws the line alone.
"""

_SERIES_STYLES = [
    {"ls": "-", "marker": "o"},
    {"ls": "--", "marker": "s"},
    {"ls": ":", "marker": "^"},
    {"ls": "-.", "marker": "D"},
]
_TEXT, _TEXT2, _GRID = "#191919", "#555555", "#DDDDDD"
_BAND = "#EFEFEF"
_REFERENCE_INK = "#000000"
# Okabe & Ito's colour-blind safe palette.
_OKABE_ITO = (
    "#0072B2",
    "#E69F00",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
)
_HATCHES = (None, "//", "\\\\", "xx")
_FIT_LINE = {"lw": 1.3, "ls": (0, (1, 2.5)), "alpha": 0.9}
_PHASE_LABELS = {"generation": "Generation", "sampling": "Sampling", "topup": "Top-up"}
# Factor `median_ler_plot` widens the data's range by, at each end of its log y-axis.
_Y_MARGIN = 2.2

Series = Mapping[SeriesKey, ProfileRunSet]


# ------------------------------------------------------------------
# Shared drawing helpers
# ------------------------------------------------------------------


def _halo():
    """A white outline that keeps text legible where it crosses a line."""
    from matplotlib import patheffects

    return [patheffects.withStroke(linewidth=3, foreground="white")]


def _legend_points() -> float:
    """The legend font size in points; rcParams may hold a name such as "medium"."""
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    return FontProperties(size=plt.rcParams["legend.fontsize"]).get_size_in_points()


def _encodings(series: Series) -> Tuple[Dict[str, str], Dict[str, dict]]:
    """A colour per `color_key` (Okabe-Ito) and a line style per `style_key`."""
    color_keys = list(dict.fromkeys(c for _, c in series))
    style_keys = list(dict.fromkeys(s for s, _ in series))
    colors = {c: _OKABE_ITO[i % len(_OKABE_ITO)] for i, c in enumerate(color_keys)}
    styles = {
        s: _SERIES_STYLES[i % len(_SERIES_STYLES)] for i, s in enumerate(style_keys)
    }
    return colors, styles


def _ink(key, colors: Dict[str, str], styles: Dict[str, dict]) -> Tuple[str, dict]:
    """Colour and line style of `key`; the reference (`None`) is black, first style."""
    if key is None:
        return _REFERENCE_INK, next(iter(styles.values()), _SERIES_STYLES[0])
    return colors[key[1]], styles[key[0]]


def _series_name(key, reference_label: str, template: str) -> str:
    """The name `template` gives run set `key`; `reference_label` for the reference."""
    return reference_label if key is None else template.format(*key)


def _axes_height_points(ax) -> float:
    """The height of `ax` in points, for converting a font size into data units."""
    return ax.get_position().height * ax.figure.get_size_inches()[1] * 72


def _clean(ax, grid_axis: str = "both") -> None:
    ax.grid(True, which="major", axis=grid_axis, color=_GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _guide_lines(
    ax,
    hlines: Sequence[GuideLine] = (),
    vlines: Sequence[GuideLine] = (),
    fontsize: Optional[float] = None,
    vlabel_at: Literal["bottom", "top"] = "bottom",
) -> None:
    """Dashed reference lines, each labelled in its own colour.

    Horizontal labels sit above their line at the left edge; vertical labels sit beside
    their line at `vlabel_at`, reading up from the bottom or across from the top.
    """
    halo = _halo()
    for y, label, color in hlines:
        ax.axhline(y, color=color, ls="--", lw=1.5, zorder=2)
        if label:
            ax.annotate(
                label,
                (0, y),
                xycoords=("axes fraction", "data"),
                xytext=(6, 3),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=fontsize,
                color=color,
                path_effects=halo,
            )
    top = vlabel_at == "top"
    for x, label, color in vlines:
        ax.axvline(x, color=color, ls="--", lw=1.5, zorder=2)
        if label:
            ax.annotate(
                label,
                (x, 1 if top else 0),
                xycoords=("data", "axes fraction"),
                xytext=(4, -6 if top else 6),
                textcoords="offset points",
                rotation=0 if top else 90,
                ha="left",
                va="top" if top else "bottom",
                fontsize=fontsize,
                color=color,
                path_effects=halo,
            )


def _spread_labels(ax, ends: Sequence[Tuple[int, float, str]], fontsize: float) -> None:
    """Name each line at its right end, nudged apart in log space so none overlap."""
    lo, hi = np.log10(ax.get_ylim())
    step = (hi - lo) * 1.2 * fontsize / _axes_height_points(ax)
    placed: List[Tuple[int, float]] = []
    for x, y, name in sorted(ends, key=lambda e: e[1]):
        ly = math.log10(y)
        for px, py in placed:
            if abs(px - x) < 3 and ly - py < step:
                ly = py + step
        placed.append((x, ly))
        ax.annotate(
            name,
            (x, y),
            xytext=(x + 0.5, 10**ly),
            fontsize=fontsize,
            color=_TEXT,
            va="center",
            ha="left",
            annotation_clip=False,
        )


def _format_duration(seconds: float) -> str:
    """`seconds` as `1hr:04m:09s`, or `12m:30s` under an hour."""
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}hr:{minutes:02d}m:{secs:02d}s"
    return f"{minutes}m:{secs:02d}s"


# ------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------


def median_ler_plot(
    series: Series,
    *,
    reference: Optional[ProfileRunSet] = None,
    reference_label: str = "Monolithic",
    color_label: str = "{}",
    style_label: str = "{}",
    line_label: str = "{0} {1}",
    fit_line: bool = False,
    fit_label: bool = False,
    hlines: Sequence[GuideLine] = (),
    vlines: Sequence[GuideLine] = (),
    figsize: Optional[Tuple[float, float]] = None,
    dpi: Optional[int] = None,
    save: Optional[PathLike] = None,
    show: bool = True,
) -> Optional[Figure]:
    """Median LER over every placement against code distance, one line per run set.

    A falling line is below threshold, a rising one above it. A hollow marker is a
    median placement that saw no errors, drawn at the sampling floor (dotted line).

    Args:
        series: The run sets to draw, keyed `(style_key, color_key)`: colour follows
            `color_key`, line style `style_key`.
        reference: A further run set, drawn in black.
        reference_label: The reference's name, in the legend and at its line end.
        color_label: Legend entry of each colour, as `color_label.format(color_key)`.
        style_label: Legend entry of each line style, as
            `style_label.format(style_key)`.
        line_label: Name set at each line's right end, as
            `line_label.format(style_key, color_key)`.
        fit_line: Draw each set's log-linear fit, dotted: the line whose slope gives Λ
            (see `lambda_fit`).
        fit_label: Append the fitted Λ to each line-end name. Either fit option works
            alone; a set with fewer than three distances that saw errors gets neither.
        hlines: Dashed horizontal reference lines at LER values.
        vlines: Dashed vertical reference lines at distances.
        figsize: Overall `(width, height)` in inches, in place of the default.
        dpi: The figure's dpi, which a saved file keeps.
        save: Write the figure to this path before showing it.
        show: Show the figure; pass `False` to get the `Figure` back instead.

    Returns:
        The figure when `show=False`, else `None`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors, styles = _encodings(series)
    curves = series_frames(series, reference)
    small = _legend_points()

    fig, ax = plt.subplots(figsize=figsize or (10, 7.5), dpi=dpi)
    ax.set_yscale("log")
    ends = []
    for key, df in curves.items():
        c, st = _ink(key, colors, styles)
        ax.plot(df["distance"], df["median"], ls=st["ls"], lw=2.2, color=c, zorder=3)
        for zero, part in df.groupby("zero"):
            ax.plot(
                part["distance"],
                part["median"],
                ls="none",
                marker=st["marker"],
                ms=7,
                mew=1.5,
                zorder=4,
                mec=c if zero else "white",
                mfc="white" if zero else c,
            )
        name = _series_name(key, reference_label, line_label)
        fit = try_lambda_fit(df) if fit_line or fit_label else None
        if fit is not None:
            if fit_line:
                span = np.array([min(fit.distances), max(fit.distances)], dtype=float)
                ax.plot(
                    span,
                    np.exp(fit.intercept + fit.slope * span),
                    color=c,
                    zorder=2,
                    **_FIT_LINE,
                )
            if fit_label:
                name += f" (Λ = {fit.value:.2f})"
        ends.append((df["distance"].iloc[-1], df["median"].iloc[-1], name))

    distances = sorted({d for df in curves.values() for d in df["distance"]})
    floors = [f for df in curves.values() for f in df.loc[df["zero"], "floor"]]
    shown = np.concatenate(
        [df["median"].to_numpy(dtype=float) for df in curves.values()]
        + [np.array([position for position, _, _ in hlines], dtype=float)]
    )
    lowest, highest = shown.min(), shown.max()
    if floors:
        floor = min(floors)
        ax.axhline(floor, color=_TEXT2, lw=1.2, ls=":", zorder=1)
        ax.text(
            distances[0] - 0.7,
            floor * 1.3,
            "no errors seen",
            color=_TEXT2,
            fontsize=small,
            ha="left",
            va="bottom",
        )
        lowest = min(lowest, floor)
    ax.set_xticks(distances[::2])
    ax.set_xticks(distances[1::2], minor=True)
    ax.set_xlim(distances[0] - 1, distances[-1] + 1)
    ax.set_ylim(lowest / _Y_MARGIN, min(highest * _Y_MARGIN, 1.0))
    ax.set_xlabel("Distance")
    ax.set_ylabel("Median Logical Error Rate")
    _clean(ax)
    _guide_lines(ax, hlines, vlines, small)
    _spread_labels(ax, ends, small)

    # column-major legend: each colour sits above the reference or a line style
    color_h = [
        Line2D([], [], color=c, lw=3, label=color_label.format(k))
        for k, c in colors.items()
    ]
    kind_h = (
        [Line2D([], [], color=_REFERENCE_INK, lw=3, label=reference_label)]
        if reference is not None
        else []
    )
    kind_h += [
        Line2D(
            [],
            [],
            color=_TEXT2,
            lw=2.2,
            ls=st["ls"],
            marker=st["marker"],
            ms=7,
            label=style_label.format(k),
        )
        for k, st in styles.items()
    ]
    handles = [h for pair in zip(color_h, kind_h) for h in pair]
    handles += color_h[len(kind_h) :] + kind_h[len(color_h) :]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.01, 1, 0.1),
        mode="expand",
        ncol=max(1, math.ceil(len(handles) / 2)),
        frameon=False,
        handlelength=2.0,
        borderaxespad=0.0,
    )
    fig.tight_layout()
    return finish_figure(fig, save, show)


def lambda_step_plot(
    series: Series,
    *,
    reference: Optional[ProfileRunSet] = None,
    reference_label: str = "Monolithic",
    line_label: str = "{0} {1}",
    ylim: Optional[Tuple[float, float]] = None,
    hlines: Sequence[GuideLine] = (),
    vlines: Sequence[GuideLine] = (),
    figsize: Optional[Tuple[float, float]] = None,
    dpi: Optional[int] = None,
    save: Optional[PathLike] = None,
    show: bool = True,
) -> Optional[Figure]:
    """Suppression factor Λ at each +2 step in distance, one line per run set.

    Λ(d) = median LER(d) / median LER(d + 2), as `step_suppression` computes it. Above
    the dotted line (Λ > 1) the larger code does better; the shaded band (Λ < 1) is
    where it does worse. Sets reaching the last step are named in the right margin,
    those that stop early under their last point. A step with a no-error end is left
    as a gap, and a set with no +2 step at all is skipped.

    Args:
        series: The run sets to draw, keyed `(style_key, color_key)`: colour follows
            `color_key`, line style `style_key`.
        reference: A further run set, drawn in black.
        reference_label: The reference's name at its line end.
        line_label: Name set at each line's end, as
            `line_label.format(style_key, color_key)`.
        ylim: `(low, high)` range of the y-axis. Defaults to the data's range.
        hlines: Dashed horizontal reference lines at Λ values.
        vlines: Dashed vertical reference lines at steps, each placed by the step's
            lower distance (`11` marks the 11–13 step).
        figsize: Overall `(width, height)` in inches, in place of the default.
        dpi: The figure's dpi, which a saved file keeps.
        save: Write the figure to this path before showing it.
        show: Show the figure; pass `False` to get the `Figure` back instead.

    Returns:
        The figure when `show=False`, else `None`.

    Raises:
        ValueError: If no run set has a +2 step with errors seen at both ends.
    """
    import matplotlib.pyplot as plt

    colors, styles = _encodings(series)
    steps = {
        key: s
        for key, df in series_frames(series, reference).items()
        if (s := step_suppression(df))
    }
    values = [v for s in steps.values() for v in s.values() if math.isfinite(v)]
    if not values:
        raise ValueError(
            "No run set has a +2 step with errors seen at both ends, so there is no "
            "step Λ to plot."
        )
    lows = sorted({d for s in steps.values() for d in s})
    small = _legend_points()
    ylo, yhi = ylim or (min(0.9, min(values)) - 0.3, max(values) + 0.2)
    halo = _halo()

    fig, ax = plt.subplots(figsize=figsize or (10, 6.5), dpi=dpi)
    ax.axhspan(ylo, 1, color=_BAND, zorder=0, lw=0)
    ax.axhline(1, color=_TEXT2, lw=1.5, ls=":", zorder=1)
    ends = []
    for key, s in steps.items():
        c, st = _ink(key, colors, styles)
        ax.plot(
            list(s),
            list(s.values()),
            ls=st["ls"],
            lw=2.2,
            color=c,
            marker=st["marker"],
            ms=7,
            mec="white",
            mew=1.5,
            zorder=3,
        )
        name = _series_name(key, reference_label, line_label)
        measured = [d for d, v in s.items() if math.isfinite(v)]
        if measured:
            ends.append((max(measured), s[max(measured)], name))

    ax.set_xlim(lows[0] - 0.6, lows[-1] + 0.3)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks(
        lows,
        [f"{d}–{d + 2}" for d in lows],
        rotation=35,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_xlabel("Distance Step (d to d + 2)")
    ax.set_ylabel("Suppression factor Λ (per step)")
    ax.text(
        lows[0] - 0.4,
        ylo + 0.03 * (yhi - ylo),
        "Λ < 1",
        ha="left",
        va="bottom",
        fontsize=small,
        color=_TEXT2,
        path_effects=halo,
    )
    _clean(ax, grid_axis="y")
    _guide_lines(ax, hlines, vlines, small)

    # names in the right margin stay clear of the Λ = 1 line running to the axis edge
    gap = 1.15 * small / _axes_height_points(ax) * (yhi - ylo)
    placed: List[float] = []
    for x, y, name in sorted((e for e in ends if e[0] == lows[-1]), key=lambda e: e[1]):
        ly = y if not placed or y - placed[-1] >= gap else placed[-1] + gap
        placed.append(ly)
        ax.annotate(
            name,
            (x, y),
            xytext=(1.015, ly),
            textcoords=("axes fraction", "data"),
            fontsize=small,
            color=_TEXT,
            va="center",
            ha="left",
            annotation_clip=False,
        )
    for x, y, name in ends:
        if x != lows[-1]:
            ax.annotate(
                name,
                (x, y),
                xytext=(0, -14),
                textcoords="offset points",
                fontsize=small,
                color=_TEXT,
                va="top",
                ha="center",
                path_effects=halo,
            )
    fig.tight_layout()
    return finish_figure(fig, save, show)


def lambda_fit_plot(
    series: Series,
    *,
    reference: Optional[ProfileRunSet] = None,
    reference_label: str = "Monolithic",
    row_label: str = "{0}, {1}",
    confidence: Optional[float] = 0.95,
    xmax: Optional[float] = None,
    vlines: Sequence[GuideLine] = (),
    figsize: Optional[Tuple[float, float]] = None,
    dpi: Optional[int] = None,
    save: Optional[PathLike] = None,
    show: bool = True,
) -> Optional[Figure]:
    """Each run set's fitted suppression factor Λ, as a horizontal bar with its value.

    Λ comes from a log-linear fit over the set's distances (`lambda_fit`). Bars inside
    the shaded band (Λ < 1) are above threshold. Colour follows `color_key`; the second
    and later `style_key`s are hatched. A † marks a set whose sweep stops short of the
    others' largest distance; a set with fewer than three distances that saw errors
    gets a note in place of a bar.

    Args:
        series: The run sets to draw, keyed `(style_key, color_key)`.
        reference: A further run set, drawn in black.
        reference_label: The reference's row name.
        row_label: Name of each row, as `row_label.format(style_key, color_key)`; the
            reference's row comes first.
        confidence: Level of the whiskers showing the fitted slope's interval; `None`
            hides them.
        xmax: Right end of the x-axis. Defaults to just past the widest interval.
        vlines: Dashed vertical reference lines at Λ values.
        figsize: Overall `(width, height)` in inches, in place of the default.
        dpi: The figure's dpi, which a saved file keeps.
        save: Write the figure to this path before showing it.
        show: Show the figure; pass `False` to get the `Figure` back instead.

    Returns:
        The figure when `show=False`, else `None`.

    Raises:
        ValueError: If no run set has three distances with errors seen.
    """
    import matplotlib.pyplot as plt

    colors, styles = _encodings(series)
    hatches = {s: _HATCHES[i % len(_HATCHES)] for i, s in enumerate(styles)}
    frames = series_frames(series, reference)
    if reference is not None:
        frames = {None: frames.pop(None), **frames}
    top_d = max(df["distance"].max() for df in frames.values())
    short = sorted({int(df["distance"].max()) for df in frames.values()} - {top_d})
    rows = []
    for key, df in frames.items():
        name = _series_name(key, reference_label, row_label)
        if df["distance"].max() < top_d:
            name += "†"
        rows.append((name, key, try_lambda_fit(df, confidence or 0.95)))
    fitted = [fit for *_, fit in rows if fit is not None]
    if not fitted:
        raise ValueError(
            "No run set has three distances with errors seen, so there is no Λ to fit."
        )
    small = _legend_points()
    xmax = xmax or max(fit.high for fit in fitted) + 0.45

    with plt.rc_context({"hatch.linewidth": 1.5}):
        fig, ax = plt.subplots(figsize=figsize or (10, 6), dpi=dpi)
        ax.axvspan(0, 1, color=_BAND, zorder=0, lw=0)
        ax.axvline(1, color=_TEXT2, lw=1.5, ls=":", zorder=2)
        ys = list(range(len(rows)))[::-1]
        for y, (_, key, fit) in zip(ys, rows):
            if fit is None:
                ax.text(
                    0.04,
                    y,
                    "too few distances with errors to fit",
                    va="center",
                    ha="left",
                    fontsize=small,
                    color=_TEXT2,
                    zorder=4,
                )
                continue
            lam, lo, hi = fit.value, fit.low, fit.high
            c, _ = _ink(key, colors, styles)
            hatch = None if key is None else hatches[key[0]]
            ax.barh(
                y,
                lam,
                height=0.68,
                color="white" if hatch else c,
                edgecolor=c,
                lw=2,
                hatch=hatch,
                zorder=3,
            )
            if confidence:
                # white underlay keeps the whisker visible on dark bars
                for ink, width, z in (("white", 4.0, 5), (_TEXT, 1.5, 6)):
                    ax.errorbar(
                        lam,
                        y,
                        xerr=[[lam - lo], [hi - lam]],
                        fmt="none",
                        ecolor=ink,
                        elinewidth=width,
                        capsize=5,
                        capthick=width,
                        zorder=z,
                    )
            x_text = max(hi if confidence else lam, 1) + 0.04
            ax.text(
                x_text,
                y,
                f"{lam:.2f}",
                va="center",
                ha="left",
                fontsize=small,
                color=_TEXT,
                zorder=4,
            )
        top = len(rows) + 0.1
        ax.text(
            0.5,
            top - 0.05,
            "Λ < 1",
            ha="center",
            va="top",
            fontsize=small,
            color=_TEXT2,
            zorder=4,
        )
        ax.set_yticks(ys, [r[0] for r in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, top)
        ax.set_xlim(0, xmax)
        ax.set_xlabel("Suppression factor Λ (log-linear fit over d)")
        _clean(ax, grid_axis="x")
        _guide_lines(ax, (), vlines, small, vlabel_at="top")
        if short:
            ax.text(
                xmax - 0.03,
                -0.45,
                f"† sweep ends at d = {', '.join(map(str, short))}",
                ha="right",
                va="bottom",
                fontsize=small * 0.85,
                color=_TEXT2,
                zorder=4,
            )
        fig.tight_layout()
    return finish_figure(fig, save, show)


def runtime_plot(
    result_sets: Union[ProfileRunSet, Mapping[str, ProfileRunSet]],
    *,
    grid: Optional[Tuple[int, int]] = None,
    legend_cell: Optional[Tuple[int, int]] = None,
    sharey: bool = True,
    total_time: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: Optional[int] = None,
    save: Optional[PathLike] = None,
    show: bool = True,
) -> Optional[Figure]:
    """Stacked bars of each distance's time per sweep phase, one panel per run set.

    The phases are those of `runtime_frame`; each bar's height is that distance's total
    runtime.

    Args:
        result_sets: A single `ProfileRunSet`, or a `{title: ProfileRunSet}` map drawn
            one panel per entry.
        grid: `(nrows, ncols)` of the panels, filled row by row. Defaults to
            near-square.
        legend_cell: `(row, col)`, counted from 1, of a cell reserved for the legend.
            By default the last cell holds it when spare, otherwise it sits inside the
            first panel.
        sharey: Give every panel the same time axis.
        total_time: Append the run set's runtime summed over every distance to its
            panel title.
        figsize: Overall `(width, height)` in inches, in place of the default.
        dpi: The figure's dpi, which a saved file keeps.
        save: Write the figure to this path before showing it.
        show: Show the figure; pass `False` to get the `Figure` back instead.

    Returns:
        The figure when `show=False`, else `None`.

    Raises:
        ValueError: If `result_sets` is empty, `grid` has too few cells for the panels
            (and `legend_cell`, when given), or `legend_cell` lies outside the grid.
    """
    import matplotlib.pyplot as plt

    if not result_sets:
        raise ValueError("runtime_plot needs at least one sweep's runs.")
    if all(isinstance(v, ProfileRun) for v in result_sets.values()):
        result_sets = {"": result_sets}
    n = len(result_sets)
    needed = n + (legend_cell is not None)
    ncols_default = math.ceil(math.sqrt(needed))
    nrows, ncols = grid or (math.ceil(needed / ncols_default), ncols_default)
    if nrows * ncols < needed:
        raise ValueError(f"A {nrows}x{ncols} grid cannot hold {needed} cells.")
    cells = [(r, c) for r in range(nrows) for c in range(ncols)]
    if legend_cell is not None:
        legend_at = (legend_cell[0] - 1, legend_cell[1] - 1)
        if legend_at not in cells:
            raise ValueError(f"legend_cell {legend_cell} lies outside the grid.")
    else:
        legend_at = cells[-1] if n < len(cells) else None
    panel_cells = [cell for cell in cells if cell != legend_at][:n]

    fig, axes = plt.subplots(
        nrows,
        ncols,
        sharex=True,
        sharey=sharey,
        squeeze=False,
        figsize=figsize or (4.5 * ncols, 3.8 * nrows),
        dpi=dpi,
    )
    colors = {phase: f"C{i}" for i, phase in enumerate(RUNTIME_PHASES)}
    distances = sorted({d for runs in result_sets.values() for d in runs})

    for cell, (name, runs) in zip(panel_cells, result_sets.items()):
        ax = axes[cell]
        df = runtime_frame(runs)
        bottom = np.zeros(len(df))
        for phase in RUNTIME_PHASES:
            ax.bar(
                df["distance"],
                df[phase],
                width=1.6,
                bottom=bottom,
                color=colors[phase],
                label=_PHASE_LABELS[phase],
            )
            bottom += df[phase].to_numpy()
        heading = name
        if total_time:
            total = _format_duration(df["runtime"].sum())
            heading = f"{name} ({total})" if name else total
        ax.set_title(heading)
        ax.grid(True, axis="y", alpha=0.5)
        ax.set_axisbelow(True)

    # label every other distance so the ticks stay legible at paper font sizes
    tick_labels = [str(d) if i % 2 == 0 else "" for i, d in enumerate(distances)]
    first = axes[panel_cells[0]]
    first.set_xticks(distances, tick_labels)
    for row in {r for r, _ in panel_cells}:
        leftmost = axes[row, min(c for r, c in panel_cells if r == row)]
        leftmost.set_ylabel("Time (s)")
        leftmost.tick_params(labelleft=True)
    for col in {c for _, c in panel_cells}:
        lowest = axes[max(r for r, c in panel_cells if c == col), col]
        lowest.set_xlabel("Distance")
        lowest.tick_params(labelbottom=True)

    handles, labels = first.get_legend_handles_labels()
    for cell in cells:
        if cell not in panel_cells:
            axes[cell].axis("off")
    if legend_at is not None:
        axes[legend_at].legend(handles, labels, loc="center", title="Phase")
    else:
        first.legend(handles, labels, loc="upper left")
    fig.tight_layout()
    return finish_figure(fig, save, show)
