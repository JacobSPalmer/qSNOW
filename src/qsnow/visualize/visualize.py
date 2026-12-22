"""Core visualization library for qSNOW objects."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from math import ceil, floor, log10
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

from qsnow.interface.models import (
    Coord,
    Coupler,
    CouplerKey,
    CSSType,
    Qubit,
    Status,
    Tag,
)

if TYPE_CHECKING:
    from plotly.graph_objs._figure import Figure

    from qsnow.interface.chip import Chip
    from qsnow.interface.quilt import QuiltedChip

__all__ = [
    "ColorLike",
    "ColorbarSpec",
    "CouplerCasingStyle",
    "CouplerStyle",
    "LogicalStyle",
    "ModuleOutlineStyle",
    "QubitStyle",
    "VisualizationStyle",
    "area_selection_style",
    "coupler_heatmap_style",
    "css_style",
    "custom_heatmap_style",
    "default_style",
    "device_heatmap_style",
    "module_style",
    "noise_heatmap_style",
    "packing_profile_style",
    "visualize",
    "with_couplers",
]

# ------------------------------------------------------------------
# Visualization style classes/types
# ------------------------------------------------------------------

ColorLike = Union[str, float]

# Horizontal strip reserved per colorbar, sized from the font so the figure *widens* to
# fit its labels rather than letting plotly's margin autoexpand narrow the plot (which,
# with the y axis scale-anchored to x, pads the axis range and shows coordinates the chip
# does not have). `_colorbar_strip_px` composes these.
_COLORBAR_BAR_PX = 40  # plotly's 30 px bar plus its outside ticks and label gap
_COLORBAR_PAD_PX = 16  # clearance after the widest text
# sans text width per point per character (DejaVu Sans: 0.58-0.64)
_PX_PER_PT_PER_CHAR = 0.62
_BOLD_FACTOR = 1.1
_DEFAULT_FONT_PX = 12  # plotly's own default when no template sets one
_AUTO_TICK_CHARS = 6  # e.g. "0.0004": width budget for ticks plotly chooses itself
_HTML_TAG = re.compile(r"<[^>]+>")

# Plot-area sizing. One scale covers both axes (see `_compute_geometry`), so the cap and
# floor bound the *longer* side and the shorter one follows from the chip's aspect ratio.
_PX_PER_COORD = 60
_MIN_FIG_PX = 600
_MAX_FIG_PX = 900

# Half a cell of breathing room before the first coordinate and after the last.
# `_compute_geometry` sizes the plot area from these and `_apply_frame` installs them as
# the axis ranges; they must not drift, or plotly's scaleanchor silently distorts the
# range to reconcile the two.
_RANGE_LO = -0.75
_RANGE_HI = -0.25

_SHAPE_TYPES = {
    "s": "rect",
    "o": "circle",
}


@dataclass
class QubitStyle:
    """How one qubit is drawn.

    Attributes:
        color: A color name, or a raw value the view's `ColorbarSpec` maps to a color.
        marker: `"s"` for a square, `"o"` for a circle.
        size: Diameter in data (axis) units, so qubits scale naturally on zoom and pan.
        custom_hovertext: The qubit's hover text, as plotly HTML.
    """

    color: ColorLike = "lightgray"
    marker: str = "s"
    size: float = 0.5
    alpha: float = 1.0
    edgecolor: str = "black"
    linewidths: float = 0.75
    custom_hovertext: Optional[str] = None


@dataclass
class ColorbarSpec:
    """The scale a view's raw values are mapped through, and the colorbar labelling it.

    Attributes:
        colorscale: A plotly colorscale name, or a `[[frac, color], ...]` list.
        label: The colorbar's title.
        tickvals: Explicit tick positions, in the same units as `cmin`/`cmax`. A
            log-scaled style feeds log10 values as colors and uses these, with
            `ticktext`, to label the bar in the original units.
        ticktext: The labels for `tickvals`.
        title_side: `"right"` keeps a lone title from eating into the bar's length;
            `"bottom"` reads better when several bars sit side by side and their titles
            would otherwise run vertically.
    """

    colorscale: Union[str, List[List[Any]]]
    cmin: float
    cmax: float
    label: str = ""
    tickvals: Optional[List[float]] = None
    ticktext: Optional[List[str]] = None
    title_side: str = "right"


@dataclass(frozen=True)
class CouplerCasingStyle:
    """An outline drawn beneath a coupler line, extending `margin` px past each side."""

    color: str = "black"
    margin: float = 2.5
    dash: Optional[str] = "6px,4px"


@dataclass
class CouplerStyle:
    """How one coupler is drawn, represented as a line between the two qubits it joins.

    Attributes:
        color: A color name, or a raw value the view's colorbar maps to a color.
        width: Line width in pixels.
        custom_hovertext: The coupler's hover text, as plotly HTML.
        casing: An outline drawn beneath the line; `None` draws none.
    """

    color: ColorLike = "lightgray"
    width: float = 2.0
    alpha: float = 1.0
    custom_hovertext: Optional[str] = None
    casing: Optional[CouplerCasingStyle] = None


# TODO - add options in logical style for text or perhaps add a title style
@dataclass
class LogicalStyle:
    """How a placed tile's outline and its "tile N" label are drawn.

    Attributes:
        title: The tile's tag name. Not drawn: the label shows the tile's index.
        edgecolor: Color of the outline and the label.
        facecolor: Fill inside the outline; `"none"` leaves it transparent.
        label_size: Font size of the "tile N" label, in points.
    """

    title: Optional[str] = None
    edgecolor: ColorLike = "red"
    facecolor: ColorLike = "none"
    alpha: float = 1.0
    linewidth: float = 2.0
    label_size: float = 10


@dataclass(frozen=True)
class ModuleOutlineStyle:
    """How the border of each module of a stitched chip is drawn.

    Attributes:
        dash: A plotly line dash style.
    """

    edgecolor: str = "dimgray"
    linewidth: float = 1.5
    dash: str = "dash"
    alpha: float = 1.0


@dataclass
class VisualizationStyle:
    """A complete chip view: how its qubits, couplers, tiles and module seams are drawn.

    Attributes:
        style_fn: Maps each qubit to its `QubitStyle`.
        colorbar: The scale raw qubit colors are read against; `None` when every color
            is a color name.
        logical_style: Maps each placed tile's tag to its `LogicalStyle`; `None` draws
            no tile outlines.
        desc: One-line description of what this style shows, captioned next to the
            style dropdown in `visualize_interactive`.
        coupler_style: Maps each coupler to its `CouplerStyle`; `None` draws no coupler
            layer. Every default style leaves it `None`: while couplers follow their
            endpoints they are a function of the qubit rates already on screen, so
            drawing them would restate that data as if it were a second measurement (and
            couplers outnumber qubits ~2:1). Style factories opt in via their own
            `couplers=` argument, as `noise_heatmap_style` does.
        coupler_colorbar: A scale of the coupler layer's own; `None` shares `colorbar`.
            Needed whenever qubit and coupler rates occupy different ranges: measured
            two-qubit rates typically run several times higher, and one shared scale
            would flatten the qubit variation. Costs a second (invisible) trace, since
            plotly draws one colorbar per trace.
        qubit_labels: Write each qubit's index into its marker. Legible at a few hundred
            qubits, illegible past that, and it costs one annotation per qubit.
        qubit_label_size: Font size of those index labels, in points.
        axis_labels: Show the coordinate tick labels (0, 1, ...) on both axes. Turn off
            for dense chips or print figures; the tick marks and grid stay.
        module_outline: Border drawn around each module of a `QuiltedChip`, so seams
            stay visible on every view; `None` draws none. Other chips never draw one.
    """

    style_fn: Callable[[Qubit], QubitStyle]
    colorbar: Optional[ColorbarSpec] = None
    logical_style: Optional[Callable[[Tag], LogicalStyle]] = None
    desc: Optional[str] = None
    coupler_style: Optional[Callable[[Coupler], CouplerStyle]] = None
    coupler_colorbar: Optional[ColorbarSpec] = None
    qubit_labels: bool = False
    qubit_label_size: float = 12
    axis_labels: bool = True
    module_outline: Optional[ModuleOutlineStyle] = ModuleOutlineStyle()


_STATUS_COLORS = {
    Status.INACTIVE: "lightgray",
    Status.LOGICAL: "steelblue",
    Status.ANCILLA: "orange",
}

_CSS_COLORS = {
    CSSType.X_CHECK: "firebrick",
    CSSType.Z_CHECK: "dodgerblue",
    CSSType.DATA: "dimgrey",
    CSSType.BUFFER: "pink",
    CSSType.UNASSIGNED: "lightgray",
}

_STATUS_ALPHA = {
    Status.INACTIVE: 0.5,
    Status.LOGICAL: 1.0,
    Status.ANCILLA: 0.75,
}


def _hovertext_format(base: str, **kwargs):
    return f"{base}<br>" + "<br>".join(
        [f"{k}={v}" for k, v in kwargs.items() if v is not None]
    )


def _qubit_hovertext(qubit: Qubit, **kwargs) -> str:
    return _hovertext_format(f"({qubit.loc[0]}, {qubit.loc[1]})", **kwargs)


def _default_qubit_style_by_css_type(qubit: Qubit) -> QubitStyle:
    return QubitStyle(
        color=_CSS_COLORS.get(qubit.type, "lightgray"),
        alpha=_STATUS_ALPHA.get(qubit.status, 0.5),
        custom_hovertext=_qubit_hovertext(
            qubit,
            type=qubit.type.name,
            noise=f"{qubit.noise.p:.4f}",
        ),
    )


def _default_qubit_style_by_status(qubit: Qubit) -> QubitStyle:
    return QubitStyle(
        color=_STATUS_COLORS.get(qubit.status, "lightgray"),
        alpha=_STATUS_ALPHA.get(qubit.status, 0.5),
        custom_hovertext=_qubit_hovertext(
            qubit,
            status=qubit.status.name,
            noise=f"{qubit.noise.p:.4f}",
        ),
    )


def _default_logical_style(tag: Tag, **kwargs) -> LogicalStyle:
    return LogicalStyle(title=tag.name or None, **kwargs)


# ------------------------------------------------------------------
# Importable visualization styles
# ------------------------------------------------------------------

default_style = VisualizationStyle(
    style_fn=_default_qubit_style_by_status, logical_style=_default_logical_style
)
css_style = VisualizationStyle(
    style_fn=_default_qubit_style_by_css_type, logical_style=_default_logical_style
)


def _axis_label_layout(style: VisualizationStyle) -> Dict[str, bool]:
    """Layout paths that show or hide both axes' coordinate labels, per `style`."""
    return {
        "xaxis.showticklabels": style.axis_labels,
        "yaxis.showticklabels": style.axis_labels,
    }


def _show_couplers(chip: Chip, couplers: Union[bool, str]) -> bool:
    """Resolve a `couplers=` argument; "auto" means "only if they'd show anything".

    A coupler layer is worth its ink only when the rates are not still a function of the
    qubit rates the same figure already draws - see `Chip.has_independent_couplers`.
    """
    return chip.has_independent_couplers if couplers == "auto" else bool(couplers)


def with_couplers(
    style: VisualizationStyle, chip: Chip, couplers: Union[bool, str] = "auto"
) -> VisualizationStyle:
    """Return `style` with the coupler edge layer enabled or disabled.

    A copy, never a mutation, so the shared module-level style singletons stay pristine.
    """
    if not _show_couplers(chip, couplers):
        return replace(style, coupler_style=None)

    # Color by rate only where the style has a scale to read it against; on a
    # non-heatmap view (status, CSS type) the edges are topology, not data, so they get
    # one neutral color rather than a float plotly has no way to interpret.
    if style.colorbar is not None:
        coupler_style = coupler_heatmap_style(chip).coupler_style
    else:

        def coupler_style(coupler: Coupler) -> CouplerStyle:
            return CouplerStyle(
                color="lightgray",
                width=1.5,
                custom_hovertext=_coupler_hovertext(coupler),
            )

    return replace(style, coupler_style=coupler_style)


def _floored_colorscale(
    name: str, floor: float = 0.25, steps: int = 9
) -> List[List[Any]]:
    """`name` with its palest end trimmed off.

    Couplers are drawn as bare lines with no outline, so a near-white low end - which
    `Blues` and `hot_r` both have - vanishes against the figure's light background and
    takes the lattice topology with it. Qubit markers do not need this: their black edge
    keeps them visible however pale the fill.
    """
    from plotly.colors import sample_colorscale

    fracs = [floor + (1.0 - floor) * i / (steps - 1) for i in range(steps)]
    return [[i / (steps - 1), c] for i, c in enumerate(sample_colorscale(name, fracs))]


def _label_color(fill: ColorLike) -> str:
    """Black or white, whichever reads against `fill`.

    Qubit labels cannot be a fixed colour: `hot_r` is white at its low end and black at its
    high end, so any single choice disappears at one extreme. Perceived luminance picks the
    readable one, which also keeps custom colorscales working.
    """
    if not isinstance(fill, str) or not fill.startswith("rgb"):
        return "white"
    try:
        r, g, b = (
            float(v) for v in fill[fill.index("(") + 1 : fill.index(")")].split(",")[:3]
        )
    except (ValueError, IndexError):
        return "white"
    return "black" if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else "white"


def _coupler_hovertext(coupler: Coupler, *, seam: bool = False) -> str:
    (x0, y0), (x1, y1) = coupler.ends
    text = _hovertext_format(
        f"({x0}, {y0}) <-> ({x1}, {y1})", noise=f"{coupler.noise.p:.4f}"
    )
    return f"{text}<br>seam" if seam else text


def noise_heatmap_style(
    chip: Chip,
    colorscale: str = "hot_r",
    limits: Optional[Tuple[float, float]] = None,
    desc: Optional[str] = None,
    *,
    couplers: Union[bool, str] = "auto",
) -> VisualizationStyle:
    """Color each qubit by its noise value `p`, normalized across the chip.

    Args:
        chip: The chip whose rates set the scale.
        colorscale: A plotly colorscale name.
        limits: The scale's `(lo, hi)`; `None` spans the rates drawn.
        desc: One-line caption, shown by `visualize_interactive`.
        couplers: Draw the couplers on the same scale. `"auto"` draws them only when
            they carry rates of their own; `True`/`False` forces the layer on or off.
    """
    show_couplers = _show_couplers(chip, couplers)
    p_values = [qubit.noise.p for qubit in chip.qubits]
    # one shared scale: qubit and coupler p are the same quantity on the same bound,
    # so a single colorbar reads both (and plotly allows only one per trace anyway)
    if show_couplers:
        p_values += [c.noise.p for c in chip.couplers]
    cmin, cmax = _linear_range(p_values, limits)

    def style_fn(qubit: Qubit) -> QubitStyle:
        # raw value; the colorscale mapping is applied trace-wide by `visualize()`
        return QubitStyle(
            color=qubit.noise.p,
            custom_hovertext=_qubit_hovertext(
                qubit,
                status=qubit.status.name,
                noise=f"{qubit.noise.p:.4f}",
            ),
        )

    def logical_style_fn(tag: Tag) -> LogicalStyle:
        return _default_logical_style(tag, edgecolor="blue")

    def coupler_style_fn(coupler: Coupler) -> CouplerStyle:
        return CouplerStyle(
            color=coupler.noise.p, custom_hovertext=_coupler_hovertext(coupler)
        )

    return VisualizationStyle(
        style_fn=style_fn,
        colorbar=ColorbarSpec(
            colorscale=colorscale, cmin=cmin, cmax=cmax, label="Noise (p)"
        ),
        logical_style=logical_style_fn,
        desc=desc,
        coupler_style=coupler_style_fn if show_couplers else None,
    )


def _labelled_mantissas(span: float) -> Tuple[int, ...]:
    """Which mantissas get a label on a log colorbar spanning `span` decades.

    Decades only once the bar holds two of them; a narrower bar also labels 2 and 5 so it
    is not left with a single readable tick. One rule for a whole figure: a two-bar style
    passes the *smaller* span so both bars are labelled alike.
    """
    return (1,) if span >= 1.5 else (1, 2, 5)


def _log_tick_label(mantissa: int, exponent: int) -> str:
    """`10<sup>-3</sup>`, or `2×10<sup>-3</sup>`: plotly's HTML for a power of ten."""
    return ("" if mantissa == 1 else f"{mantissa}×") + f"10<sup>{exponent}</sup>"


def _log_ticks(
    lo: float, hi: float, *, labelled: Tuple[int, ...] = (1,)
) -> Tuple[List[float], List[str]]:
    """Colorbar ticks for a log10-scaled range, one at every mantissa 1..9 per decade.

    Returns positions in log10 space (what the colors are keyed on) paired with labels:
    powers of ten in scientific notation for the mantissas in `labelled`, empty text for
    the rest, which plotly then draws as an unlabelled mark - the same look as a log axis.
    """
    vals: List[float] = []
    text: List[str] = []
    for k in range(floor(lo), ceil(hi) + 1):
        for m in range(1, 10):
            v = log10(m) + k
            if lo <= v <= hi:
                vals.append(v)
                text.append(_log_tick_label(m, k) if m in labelled else "")
    if not any(text):  # a range too narrow to hold a labelled mantissa: label its ends
        vals, text = [lo, hi], [f"{10.0**lo:.2g}", f"{10.0**hi:.2g}"]
    return vals, text


def _log_colorbar(
    lo: float,
    hi: float,
    colorscale: Any,
    label: str,
    *,
    labelled: Optional[Tuple[int, ...]] = None,
) -> Tuple[ColorbarSpec, Callable[[float], float]]:
    """A log10 colorbar over `[lo, hi]`, plus the transform to apply to each raw value.

    `lo` and `hi` are already in log10. The colour machinery stays linear; only the
    numbers handed to it are logarithms, which keeps `_resolve_fill` and the colorbar
    code free of any scale special-casing. `labelled` defaults to the rule for this
    bar's own span; a multi-bar style passes one shared value.
    """
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    tickvals, ticktext = _log_ticks(
        lo, hi, labelled=labelled or _labelled_mantissas(hi - lo)
    )
    spec = ColorbarSpec(
        colorscale=colorscale,
        cmin=lo,
        cmax=hi,
        label=label,
        tickvals=tickvals,
        ticktext=ticktext,
    )
    # Values at or below zero pin to the bottom of the scale rather than blowing up.
    return spec, (lambda v: log10(v) if v > 0 else lo)


def _linear_range(
    values: List[float], limits: Optional[Tuple[float, float]]
) -> Tuple[float, float]:
    """`limits`, else the min and max of `values`."""
    return limits or (min(values), max(values))


def _log_range(
    values: List[float], limits: Optional[Tuple[float, float]]
) -> Tuple[float, float]:
    """`(log10 lo, log10 hi)` of `limits`, else of the positive `values`."""
    if limits:
        return log10(limits[0]), log10(limits[1])
    positive = [v for v in values if v > 0]
    return (log10(min(positive)), log10(max(positive))) if positive else (-3.0, -2.0)


_DEVICE_PRESETS: Dict[str, Dict[str, Any]] = {
    # The package's own language - identical to `noise_heatmap_style` in every respect a
    # single-layer heatmap has an opinion about. The coupler scale is the one deviation,
    # and it is irreducible: two bars must be told apart.
    "qsnow": dict(
        marker="s",
        size=0.5,
        edgecolor="black",
        linewidths=0.75,
        qubit_colorscale="hot_r",
        coupler_colorscale=_floored_colorscale("Blues"),
        coupler_width=7.0,
        title_side="bottom",
        qubit_label="<b>Qubit (p<sub>q</sub>)</b>",
        coupler_label="<b>Coupler (p<sub>c</sub>)</b>",
        logical_edgecolor="blue",
        log=False,
    ),
    # The device site-map look: circular qubits, perceptually uniform ramps, log rates.
    "device": dict(
        marker="o",
        size=0.7,
        edgecolor="#e5ecf6",
        linewidths=1.5,
        qubit_colorscale="Viridis_r",
        coupler_colorscale=_floored_colorscale("Magma_r", floor=0.15),
        coupler_width=7.0,
        title_side="bottom",
        qubit_label="<b>Qubit (p<sub>q</sub>)</b>",
        coupler_label="<b>Coupler (p<sub>c</sub>)</b>",
        logical_edgecolor="red",
        log=True,
    ),
}


# TODO - allow for custom device stylings (i.e., manually override each individual attr above via a helper function that can be passed into preset such that preset is ultimately a dict)
def device_heatmap_style(
    chip: Chip,
    *,
    preset: str = "qsnow",
    log: Optional[bool] = None,
    labels: bool = False,
    qubit_colorscale: Optional[Union[str, List[List[Any]]]] = None,
    coupler_colorscale: Optional[Union[str, List[List[Any]]]] = None,
    limits: Optional[Tuple[float, float]] = None,
    coupler_limits: Optional[Tuple[float, float]] = None,
    desc: Optional[str] = None,
    axis_labels: bool = True,
    label_size: float = 12,
    tile_label_size: float = 10,
    seam_casing: Optional[CouplerCasingStyle] = CouplerCasingStyle(),
) -> VisualizationStyle:
    """Qubit and coupler error rates together, each on its own independently scaled bar.

    The view for a chip whose couplers carry measured rates. Unlike
    `noise_heatmap_style`, the two layers do *not* share a scale: two-qubit rates
    typically run several times higher than single-qubit ones, and one shared range
    would compress all the qubit variation into the bottom of the bar. Two scales cost a
    second (invisible) trace, since plotly draws at most one colorbar per trace.

    Args:
        chip: The chip whose rates set the scales.
        preset: The look. `"qsnow"` follows the package's own conventions (square
            markers, black edges, the `hot_r` ramp, a blue logical outline) so it sits
            beside `noise_heatmap_style` without looking like a different tool; the
            coupler's own `Blues` ramp is the single, unavoidable deviation. `"device"`
            is the denser device site-map look: circular qubits, perceptually uniform
            ramps, log rates.
        log: Scale both bars logarithmically; `None` follows the preset.
        labels: Write each qubit's index into its marker. Readable on a few hundred
            qubits, not on a few thousand.
        qubit_colorscale: The qubit ramp; `None` takes the preset's.
        coupler_colorscale: The coupler ramp; `None` takes the preset's.
        limits: The qubit scale's `(lo, hi)`; `None` spans the qubit rates.
        coupler_limits: The coupler scale's `(lo, hi)`; `None` spans the coupler rates.
        desc: One-line caption, shown by `visualize_interactive`.
        axis_labels: `False` drops the coordinate numbers from both axes (marks and grid
            stay), for dense chips or print figures.
        label_size: Font size of the qubit index labels, in points.
        tile_label_size: Font size of the "tile N" label on each placed tile, in points.
        seam_casing: Outline drawn beneath each seam coupler of a `QuiltedChip` (a
            dashed black outline by default), so seams stand apart from the couplers
            inside a module while keeping their rate color; `None` draws them plain.

    Raises:
        ValueError: If `preset` is not a known preset.
    """
    try:
        look = _DEVICE_PRESETS[preset]
    except KeyError:
        raise ValueError(
            f"Unknown device heatmap preset '{preset}'. "
            f"Known presets: {sorted(_DEVICE_PRESETS)}."
        ) from None

    log = look["log"] if log is None else log
    qubit_colorscale = qubit_colorscale or look["qubit_colorscale"]
    coupler_colorscale = coupler_colorscale or look["coupler_colorscale"]
    qubit_label, coupler_label = look["qubit_label"], look["coupler_label"]

    qubit_p = [q.noise.p for q in chip.qubits]
    coupler_p = [c.noise.p for c in chip.couplers] or [0.0]

    if log:
        q_range = _log_range(qubit_p, limits)
        c_range = _log_range(coupler_p, coupler_limits)
        # one tick rule for both bars, set by the narrower one, so their labels agree
        labelled = _labelled_mantissas(
            min(q_range[1] - q_range[0], c_range[1] - c_range[0])
        )
        qubit_bar, qubit_tx = _log_colorbar(
            *q_range, qubit_colorscale, qubit_label, labelled=labelled
        )
        coupler_bar, coupler_tx = _log_colorbar(
            *c_range, coupler_colorscale, coupler_label, labelled=labelled
        )
    else:
        qubit_tx = coupler_tx = lambda v: v
        qubit_bar = ColorbarSpec(
            qubit_colorscale, *_linear_range(qubit_p, limits), qubit_label
        )
        coupler_bar = ColorbarSpec(
            coupler_colorscale, *_linear_range(coupler_p, coupler_limits), coupler_label
        )

    qubit_bar.title_side = coupler_bar.title_side = look["title_side"]

    def style_fn(qubit: Qubit) -> QubitStyle:
        return QubitStyle(
            color=qubit_tx(qubit.noise.p),
            marker=look["marker"],
            size=look["size"],
            edgecolor=look["edgecolor"],
            linewidths=look["linewidths"],
            custom_hovertext=_qubit_hovertext(
                qubit,
                status=qubit.status.name,
                # 4 significant figures, not 4 decimals: this style exists to show the
                # sub-1e-4 rates that `:.4f` would flatten to '0.0000'.
                noise=f"{qubit.noise.p:.4g}",
            ),
        )

    seams = _seam_keys(chip)

    def coupler_style_fn(coupler: Coupler) -> CouplerStyle:
        seam = coupler.ends in seams
        return CouplerStyle(
            color=coupler_tx(coupler.noise.p),
            width=look["coupler_width"],
            custom_hovertext=_coupler_hovertext(coupler, seam=seam),
            casing=seam_casing if seam else None,
        )

    def logical_style_fn(tag: Tag) -> LogicalStyle:
        return _default_logical_style(
            tag, edgecolor=look["logical_edgecolor"], label_size=tile_label_size
        )

    return VisualizationStyle(
        style_fn=style_fn,
        colorbar=qubit_bar,
        logical_style=logical_style_fn,
        desc=desc,
        coupler_style=coupler_style_fn,
        coupler_colorbar=coupler_bar,
        qubit_labels=labels,
        qubit_label_size=label_size,
        axis_labels=axis_labels,
    )


def coupler_heatmap_style(
    chip: Chip,
    colorscale: str = "hot_r",
    limits: Optional[Tuple[float, float]] = None,
    desc: Optional[str] = None,
) -> VisualizationStyle:
    """Color each *coupler* by its rate, with the qubits greyed out behind them.

    The mirror of `noise_heatmap_style` for the edge layer: use it when the couplers are
    the subject rather than context.
    """
    cmin, cmax = _linear_range([c.noise.p for c in chip.couplers] or [0.0], limits)

    def style_fn(qubit: Qubit) -> QubitStyle:
        return QubitStyle(
            color="lightgray",
            custom_hovertext=_qubit_hovertext(
                qubit,
                status=qubit.status.name,
                noise=f"{qubit.noise.p:.4f}",
            ),
        )

    def coupler_style_fn(coupler: Coupler) -> CouplerStyle:
        return CouplerStyle(
            color=coupler.noise.p,
            width=3.0,
            custom_hovertext=_coupler_hovertext(coupler),
        )

    return VisualizationStyle(
        style_fn=style_fn,
        colorbar=ColorbarSpec(
            colorscale=colorscale, cmin=cmin, cmax=cmax, label="Coupler noise (p)"
        ),
        logical_style=_default_logical_style,
        desc=desc,
        coupler_style=coupler_style_fn,
    )


def packing_profile_style(
    chip: Chip, profiles: Dict[Any, Dict], desc: Optional[str] = None
):
    """Color the qubits that anchor a placement in `profiles` pink, the rest grey.

    Args:
        chip: The chip the profiles belong to.
        profiles: Placement profiles keyed by the coordinate they are anchored at. A
            profile's `bound` and `ler` entries, when present, show in the hover text.
        desc: One-line caption, shown by `visualize_interactive`.
    """

    def style_fn(qubit: Qubit) -> QubitStyle:
        profile = profiles.get(qubit.loc, {})
        valid = bool(profile)
        base = f"{(qubit.loc[0], qubit.loc[1])}"
        return QubitStyle(
            color="pink" if valid else "lightgray",
            custom_hovertext=_hovertext_format(
                base=f"{base} -> {profile.get('bound')}" if valid else base,
                valid=valid,
                ler=profile.get("ler"),
            ),
        )

    return VisualizationStyle(style_fn=style_fn, desc=desc)


def custom_heatmap_style(
    chip: Chip,
    float_map: Dict[Coord, float],
    float_label: str,
    *,
    colorscale: str = "hot_r",
    limits: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    additional_hovertext: Optional[Dict[str, Dict[Coord, Any]]] = None,
    desc: Optional[str] = None,
) -> VisualizationStyle:
    """Color each qubit by its value in `float_map`, grey where it has none.

    Args:
        chip: The chip the values belong to.
        float_map: The value at each coordinate.
        float_label: The value's name in the hover text.
        colorscale: A plotly colorscale name.
        limits: The scale's `(lo, hi)`; `None` spans `float_map`.
        colorbar_label: The colorbar title; `None` uses `float_label`.
        additional_hovertext: Extra hover lines as `{name: {coord: value}}`; float
            values print to four decimals. A `"base"` entry replaces the coordinate as
            the hover text's first line.
        desc: One-line caption, shown by `visualize_interactive`.

    Raises:
        ValueError: If `float_map` is empty and no `limits` are given.
    """
    if not (limits or float_map):
        raise ValueError(
            "custom_heatmap_style requires a non-empty `float_map` or explicit `limits`."
        )
    cmin, cmax = _linear_range(list(float_map.values()), limits)

    def qubit_style_fn(qubit: Qubit) -> QubitStyle:
        if not qubit.loc:
            raise AttributeError("Qubit must have location in order to be visualized.")
        # raw value; the colorscale mapping is applied trace-wide by `visualize()`
        heatmap_val = float_map.get(qubit.loc)
        hovertext_dict = {
            float_label: f"{heatmap_val:.4f}" if heatmap_val is not None else None
        }
        for attr_title, attr_map in (additional_hovertext or {}).items():
            attr_val = attr_map.get(qubit.loc)
            if attr_val and isinstance(attr_val, float):
                attr_val = f"{attr_val:.4f}"
            hovertext_dict[attr_title] = attr_val

        base = hovertext_dict.pop("base", None) or f"({qubit.loc[0]}, {qubit.loc[1]})"
        return QubitStyle(
            color=heatmap_val if heatmap_val is not None else "lightgray",
            custom_hovertext=_hovertext_format(base=base, **hovertext_dict),
        )

    return VisualizationStyle(
        style_fn=qubit_style_fn,
        colorbar=ColorbarSpec(
            colorscale=colorscale,
            cmin=cmin,
            cmax=cmax,
            label=colorbar_label or float_label,
        ),
        desc=desc,
    )


def area_selection_style(
    chip: Chip,
    selection: Dict[Any, Qubit],
    show_logicals=False,
    desc: Optional[str] = None,
):
    """Color the qubits in `selection` red, the rest grey.

    Args:
        chip: The chip the selection was made on.
        selection: The selected qubits, keyed by coordinate, as `Grid.select_rect`
            returns them.
        show_logicals: Also outline the placed tiles.
        desc: One-line caption, shown by `visualize_interactive`.
    """

    def style_fn(qubit: Qubit) -> QubitStyle:
        return QubitStyle(
            color="red" if selection.get(qubit.loc) else "lightgray",
            custom_hovertext=_qubit_hovertext(
                qubit,
                status=qubit.status.name,
                type=qubit.type.name,
            ),
        )

    return VisualizationStyle(
        style_fn=style_fn,
        logical_style=_default_logical_style if show_logicals else None,
        desc=desc,
    )


def _as_quilt(chip: Chip) -> Optional[QuiltedChip]:
    """`chip` if it is a `QuiltedChip`, else None; the one place views check for it."""
    # Local import: the interface package imports this module while it loads.
    from qsnow.interface.quilt import QuiltedChip

    return chip if isinstance(chip, QuiltedChip) else None


def _seam_keys(chip: Chip) -> Set[CouplerKey]:
    """The keys of the couplers joining two modules of `chip`; empty unless a quilt."""
    quilt = _as_quilt(chip)
    return set(quilt.seam_map) if quilt is not None else set()


def module_style(quilt: QuiltedChip, desc: Optional[str] = None) -> VisualizationStyle:
    """Color each qubit by the module of `quilt` holding it; draw seam couplers bold.

    Seam couplers are the ones joining two modules.
    """
    from plotly.colors import qualitative

    palette = qualitative.Pastel
    offset_of = {id(m): offset for offset, m in quilt.module_map.items()}
    fill = {
        offset: palette[i % len(palette)] for i, offset in enumerate(quilt.module_map)
    }
    seams = _seam_keys(quilt)

    def style_fn(qubit: Qubit) -> QubitStyle:
        module = offset_of[id(quilt.locate(qubit.loc)[0])]
        return QubitStyle(
            color=fill[module],
            custom_hovertext=_qubit_hovertext(
                qubit,
                module=module,
                status=qubit.status.name,
                noise=f"{qubit.noise.p:.4f}",
            ),
        )

    def coupler_style_fn(coupler: Coupler) -> CouplerStyle:
        if coupler.ends in seams:
            return CouplerStyle(
                color="black",
                width=3.0,
                custom_hovertext=_coupler_hovertext(coupler, seam=True),
            )
        return CouplerStyle(
            color="lightgray", width=1.0, custom_hovertext=_coupler_hovertext(coupler)
        )

    return VisualizationStyle(
        style_fn=style_fn,
        logical_style=_default_logical_style,
        desc=desc,
        coupler_style=coupler_style_fn,
    )


def _discrete_colormap_fn(
    n_range: Tuple[int, int], palette: Optional[List[str]] = None
) -> Callable[[int], str]:
    """Map an integer within `n_range` to a discrete color sampled from `palette`."""
    if palette is None:
        from plotly.colors import qualitative

        palette = qualitative.Set1

    lo, hi = n_range
    span = max(hi - lo, 1)

    def color_fn(i: int) -> str:
        idx = int((i - lo) / span * (len(palette) - 1)) % len(palette)
        return palette[idx]

    return color_fn


# ------------------------------------------------------------------
# Figure assembly
# ------------------------------------------------------------------


@dataclass(frozen=True)
class _LayoutGeometry:
    """Pixel/fraction geometry of a figure, shared by every view rendered into it."""

    margin_l: int
    margin_r: int
    margin_t: int
    margin_b: int
    base_width: int
    fig_height: int
    colorbar_px: int
    domain_frac: float
    colorbar_x: Tuple[float, ...]  # paper-fraction left edge of each colorbar strip
    colorbar_y: float
    colorbar_len: float


def _axis_ranges(chip: Chip) -> Tuple[List[float], List[float]]:
    """The frame's x and y ranges - the single source of the figure's data aspect.

    The y range runs high-to-low so row 0 renders at the top, matching how a chip's
    coordinates are read.
    """
    return (
        [_RANGE_LO, chip.length + _RANGE_HI],
        [chip.height + _RANGE_HI, _RANGE_LO],
    )


def _axis_spans(chip: Chip) -> Tuple[float, float]:
    """Coordinate width and height of `_axis_ranges`: the aspect the plot must match."""
    (x0, x1), (y1, y0) = _axis_ranges(chip)
    return (x1 - x0, y1 - y0)


def _font_px() -> int:
    """The base font size plotly will render with: the default template's, else 12.

    The one place the package reads the plotly template, so a notebook that sets
    `pio.templates[...].layout.font.size` gets colorbar strips sized to match.
    """
    import plotly.io as pio

    template = pio.templates[pio.templates.default] if pio.templates.default else None
    size = template.layout.font.size if template is not None else None
    return int(size or _DEFAULT_FONT_PX)


def _text_px(text: str, font_px: int, *, bold: bool = False) -> int:
    """Estimated rendered width of `text` (HTML tags stripped) at `font_px`."""
    plain = _HTML_TAG.sub("", text)
    return ceil(
        _PX_PER_PT_PER_CHAR * font_px * len(plain) * (_BOLD_FACTOR if bold else 1.0)
    )


def _colorbar_strip_px(bar: ColorbarSpec, font_px: int) -> int:
    """Pixels to reserve for `bar` so its bar, tick labels and title fit at `font_px`.

    Tick labels sit to the right of the bar; a bottom title is anchored at the bar's left
    edge, so the strip must be at least as wide as the title; a side title is rotated and
    adds one line height to the right of the labels.
    """
    label_chars = max(
        (len(_HTML_TAG.sub("", t)) for t in bar.ticktext or []),
        default=_AUTO_TICK_CHARS,
    )
    labels_px = _COLORBAR_BAR_PX + ceil(_PX_PER_PT_PER_CHAR * font_px * label_chars)
    title_px = _text_px(bar.label, font_px, bold="<b>" in bar.label)
    if bar.title_side == "bottom":
        return max(labels_px, title_px) + _COLORBAR_PAD_PX
    return labels_px + ceil(1.4 * font_px) + _COLORBAR_PAD_PX


def _style_strips(style: VisualizationStyle, font_px: int) -> List[int]:
    """The strip widths a style's colorbars need, qubit bar first."""
    return [
        _colorbar_strip_px(b, font_px)
        for b in (style.colorbar, style.coupler_colorbar)
        if b is not None
    ]


def _compute_geometry(
    chip: Chip, colorbar_strips: Sequence[int] = (), *, extra_top_margin: int = 0
) -> _LayoutGeometry:
    # TODO - this still is not fit flush to the side of the plot like it ideally should
    margin = 40
    margin_t = margin + 20 + extra_top_margin

    # One px-per-coordinate scale for both axes, sized off the longer side, so the plot
    # area's aspect matches the data's and plotly's scaleanchor has nothing to reconcile.
    span_x, span_y = _axis_spans(chip)
    longest = max(span_x, span_y)
    fig_px = min(_MAX_FIG_PX, max(_MIN_FIG_PX, longest * _PX_PER_COORD))
    scale = (fig_px - 2 * margin) / longest
    plot_px_width = round(span_x * scale)
    fig_height = round(span_y * scale) + margin_t + margin
    colorbar_px = sum(colorbar_strips)
    total_px = plot_px_width + colorbar_px
    # each strip starts where the previous one ends, in paper fraction
    edges, x = [], plot_px_width
    for strip in colorbar_strips:
        edges.append(x / total_px)
        x += strip

    # Colorbar `y`/`len` are in *paper* fraction (the whole figure, margins included),
    # not the plot's own domain, or the bar would overshoot by the margins.
    colorbar_bottom_frac = margin / fig_height
    colorbar_top_frac = 1 - margin_t / fig_height
    return _LayoutGeometry(
        margin_l=margin,
        margin_r=margin,
        margin_t=margin_t,
        margin_b=margin,
        base_width=plot_px_width + 2 * margin,
        fig_height=fig_height,
        colorbar_px=colorbar_px,
        domain_frac=plot_px_width / total_px,
        colorbar_x=tuple(edges),
        colorbar_y=(colorbar_bottom_frac + colorbar_top_frac) / 2,
        colorbar_len=colorbar_top_frac - colorbar_bottom_frac,
    )


@dataclass(frozen=True)
class _StyleLayer:
    """Everything one style contributes to a figure.

    Shapes and annotations are plain dicts (not plotly graph objects) so the same
    lists can seed `layout.shapes`/`layout.annotations` or ride inside an
    `updatemenus` button payload for interactive style switching.
    """

    shapes: List[Dict[str, Any]]
    annotations: List[Dict[str, Any]]
    # One entry per colorbar-bearing group: the qubit hover trace, plus a coupler hover
    # trace when the style gives couplers their own scale. Callers must add all of them
    # and keep them visible together.
    traces: List[Dict[str, Any]]


def _outline_rect(
    origin: Coord,
    length: float,
    height: float,
    *,
    line: Dict[str, Any],
    fillcolor: ColorLike = "none",
    opacity: float = 1.0,
) -> Dict[str, Any]:
    """The rect shape bordering a `length x height` region at `origin`.

    It sits half a coordinate outside the region, so the border clears the qubit marks
    on its edge.
    """
    x0, y0 = origin[0] - 0.5, origin[1] - 0.5
    return dict(
        type="rect",
        x0=x0,
        y0=y0,
        x1=x0 + length,
        y1=y0 + height,
        line=line,
        fillcolor=fillcolor if fillcolor != "none" else "rgba(0,0,0,0)",
        opacity=opacity,
        layer="above",
    )


def _line_shape(
    ends: CouplerKey, line: Dict[str, Any], opacity: float
) -> Dict[str, Any]:
    """The line shape drawn between the two `ends` of a coupler."""
    (x0, y0), (x1, y1) = ends
    return dict(
        type="line",
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        line=line,
        opacity=opacity,
        layer="above",
    )


def _resolve_fill(color: ColorLike, bar: Optional[ColorbarSpec]) -> ColorLike:
    """Map a style's raw value onto a concrete color via `bar`.

    Done in python rather than by plotly because the visible marks are layout shapes,
    which take a literal `fillcolor`; the colorbar legend is drawn separately off the
    invisible hover trace.
    """
    from plotly.colors import sample_colorscale

    if bar is None or isinstance(color, str):
        return color
    span = bar.cmax - bar.cmin
    norm = (float(color) - bar.cmin) / span if span else 0.5
    return sample_colorscale(bar.colorscale, [max(0.0, min(1.0, norm))])[0]


def _hover_marker(
    bar: Optional[ColorbarSpec], values, geometry: _LayoutGeometry, slot: int
) -> Dict[str, object]:
    """An invisible marker spec that renders colorbar `slot` for `bar`, if any."""
    marker: Dict[str, object] = dict(size=20, opacity=0)
    if bar is None:
        return marker
    colorbar = dict(
        title=dict(text=bar.label, side=bar.title_side),
        x=geometry.colorbar_x[slot],
        xanchor="left",
        y=geometry.colorbar_y,
        yanchor="middle",
        len=geometry.colorbar_len,
    )
    if bar.tickvals is not None:
        # `ticks="outside"`: plotly's colorbar default draws no tick marks, and the
        # unlabelled sub-decade positions would then be invisible
        colorbar.update(
            tickmode="array",
            tickvals=bar.tickvals,
            ticktext=bar.ticktext,
            ticks="outside",
        )
    marker.update(
        color=values,
        colorscale=bar.colorscale,
        cmin=bar.cmin,
        cmax=bar.cmax,
        colorbar=colorbar,
        showscale=True,
    )
    return marker


@dataclass
class _HoverPoints:
    """The invisible markers of one hover trace, one per drawn mark.

    Shapes cannot carry hover, so each mark gets a marker at its centre instead. Its raw
    style color keys the trace's colorbar, or tints its hover box when there is none.
    """

    x: List[float] = field(default_factory=list)
    y: List[float] = field(default_factory=list)
    colors: List[ColorLike] = field(default_factory=list)
    text: List[Optional[str]] = field(default_factory=list)

    def add(self, x: float, y: float, color: ColorLike, text: Optional[str]) -> None:
        self.x.append(x)
        self.y.append(y)
        self.colors.append(color)
        self.text.append(text)

    def trace(
        self,
        name: str,
        bar: Optional[ColorbarSpec],
        geometry: _LayoutGeometry,
        slot: int = 0,
        hoverlabel: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return dict(
            x=self.x,
            y=self.y,
            mode="markers",
            marker=_hover_marker(bar, self.colors, geometry, slot),
            hovertext=self.text,
            hoverinfo="text",
            name=name,
            hoverlabel=hoverlabel,
        )


def _build_style_layer(
    chip: Chip,
    style: VisualizationStyle,
    geometry: _LayoutGeometry,
    *,
    logical_color_gradient: bool = False,
    name: str = "qubits",
) -> _StyleLayer:
    ## Coupler Style Configuration ##
    # Built first so the edge lines sit at the head of the shape list and therefore render
    # *beneath* the qubit marks - plotly draws shapes in list order. Skipped entirely when
    # the style declares no coupler layer, which is every default style.
    coupler_shapes: List[Dict[str, Any]] = []
    # Casings precede every coupler line, so none is drawn over a neighbouring coupler.
    casing_shapes: List[Dict[str, Any]] = []
    qubit_points = _HoverPoints()
    # A coupler layer with its own scale needs its own trace to carry its own colorbar;
    # otherwise its hover points ride the qubit trace.
    coupler_bar = style.coupler_colorbar
    coupler_points = _HoverPoints() if coupler_bar is not None else qubit_points
    if style.coupler_style is not None:
        for coupler in chip.couplers:
            cs = style.coupler_style(coupler)
            if cs.casing is not None:
                casing = dict(
                    color=cs.casing.color,
                    width=cs.width + 2 * cs.casing.margin,
                    dash=cs.casing.dash,
                )
                casing_shapes.append(_line_shape(coupler.ends, casing, cs.alpha))
            line = dict(
                color=_resolve_fill(cs.color, coupler_bar or style.colorbar),
                width=cs.width,
            )
            coupler_shapes.append(_line_shape(coupler.ends, line, cs.alpha))
            coupler_points.add(*coupler.midpoint, cs.color, cs.custom_hovertext)

    ## Qubit Style Configuration ##
    shapes = casing_shapes + coupler_shapes
    qubit_fill: Dict[Coord, ColorLike] = {}
    for qubit in chip.qubits:
        if not qubit.loc:
            raise AttributeError(
                "Qubit with uninitialized location cannot be visualized."
            )
        x, y = qubit.loc
        s = style.style_fn(qubit)
        fillcolor = _resolve_fill(s.color, style.colorbar)
        qubit_fill[(x, y)] = fillcolor

        r = s.size / 2
        shapes.append(
            dict(
                type=_SHAPE_TYPES.get(s.marker, "rect"),
                x0=x - r,
                y0=y - r,
                x1=x + r,
                y1=y + r,
                line=dict(color=s.edgecolor, width=s.linewidths),
                fillcolor=fillcolor,
                opacity=s.alpha,
                layer="above",
            )
        )
        qubit_points.add(x, y, s.color, s.custom_hovertext)

    ## Hover Trace Configuration ##
    # Without a colorbar, tint each hover box to match its qubit's fill color.
    hoverlabel = (
        None
        if style.colorbar is not None
        else dict(bgcolor=qubit_points.colors, font=dict(color="black"))
    )
    traces = [qubit_points.trace(name, style.colorbar, geometry, hoverlabel=hoverlabel)]
    if coupler_bar is not None:
        # The coupler colorbar takes the slot after the qubit one, when that exists.
        slot = 1 if style.colorbar is not None else 0
        traces.append(
            coupler_points.trace(f"{name} couplers", coupler_bar, geometry, slot)
        )

    ## Qubit Label Configuration ##
    annotations: List[Dict[str, Any]] = []
    if style.qubit_labels:
        # Row-major reading order (left to right, top to bottom), so the index matches how
        # a device map is normally numbered rather than the grid's storage order.
        ordered = sorted(chip.grid, key=lambda c: (c[1], c[0]))
        for idx, coord in enumerate(ordered):
            annotations.append(
                dict(
                    x=coord[0],
                    y=coord[1],
                    text=str(idx),
                    showarrow=False,
                    xanchor="center",
                    yanchor="middle",
                    font=dict(
                        color=_label_color(qubit_fill.get(coord, "")),
                        size=style.qubit_label_size,
                        family="Andale Mono, monospace, bold",
                    ),
                )
            )

    ## Module Outline Configuration ##
    # Before the tiles, so a tile straddling a seam draws its border over the module's.
    quilt = _as_quilt(chip)
    if quilt is not None and style.module_outline is not None:
        mo = style.module_outline
        for origin, bound in quilt.module_footprints().values():
            shapes.append(
                _outline_rect(
                    origin,
                    bound[0] - origin[0] + 1,
                    bound[1] - origin[1] + 1,
                    line=dict(color=mo.edgecolor, width=mo.linewidth, dash=mo.dash),
                    opacity=mo.alpha,
                )
            )

    ## Logical Tiling Configuration ##
    if style.logical_style is not None:
        edgecolor_fn = _discrete_colormap_fn((3, 17))
        for i, tile in enumerate(chip.tiles):
            ls = style.logical_style(tile.tag)
            if logical_color_gradient:
                ls.edgecolor = edgecolor_fn(i)
            shapes.append(
                _outline_rect(
                    tile.origin,
                    tile.length,
                    tile.height,
                    line=dict(color=ls.edgecolor, width=ls.linewidth),
                    fillcolor=ls.facecolor,
                    opacity=ls.alpha,
                )
            )
            annotations.append(
                dict(
                    x=tile.origin[0] + tile.length - 0.55,
                    y=tile.origin[1] - 0.43,
                    text=f"tile {i}",
                    showarrow=False,
                    xanchor="right",
                    yanchor="top",
                    font=dict(
                        color=ls.edgecolor,
                        size=ls.label_size,
                        family="Andale Mono, monospace",
                    ),
                    bgcolor="rgba(128,128,128,0.25)",
                )
            )

    return _StyleLayer(shapes=shapes, annotations=annotations, traces=traces)


def _apply_frame(fig: Figure, chip: Chip, geometry: _LayoutGeometry) -> None:
    x_range, y_range = _axis_ranges(chip)
    axis = dict(
        dtick=1,
        showgrid=True,
        zeroline=True,
        showline=True,
        linecolor="black",
        linewidth=1,
        mirror=True,
    )
    fig.update_xaxes(
        side="top", range=x_range, domain=[0, geometry.domain_frac], **axis
    )
    fig.update_yaxes(range=y_range, scaleanchor="x", scaleratio=1, **axis)
    fig.update_layout(
        width=geometry.base_width + geometry.colorbar_px,
        height=geometry.fig_height,
        showlegend=False,
        margin=dict(
            l=geometry.margin_l,
            r=geometry.margin_r,
            t=geometry.margin_t,
            b=geometry.margin_b,
        ),
    )


def visualize(
    chip: Chip,
    fig: Optional[Figure] = None,
    style: VisualizationStyle = default_style,
    logical_color_gradient=False,
    show: bool = False,
) -> Figure:
    """Draw `chip` into a plotly figure, as `style` describes.

    Args:
        chip: The chip to draw.
        fig: A figure to draw into, keeping its shapes and annotations; its axes, size
            and margins are replaced. `None` starts a new figure.
        style: How the qubits, couplers and tiles are drawn.
        logical_color_gradient: Give each placed tile its own outline color from a
            discrete palette, in place of the style's.
        show: Also display the figure.

    Returns:
        The figure drawn into.
    """
    # Imported from the concrete submodules (not the `plotly.graph_objects` facade) since that
    # facade lazily resolves attributes via `__getattr__`, which defeats static type narrowing/hover.
    from plotly.graph_objs._figure import Figure
    from plotly.graph_objs._scattergl import Scattergl

    if fig is None:
        fig = Figure()

    geometry = _compute_geometry(chip, _style_strips(style, _font_px()))
    layer = _build_style_layer(
        chip, style, geometry, logical_color_gradient=logical_color_gradient
    )

    # Bulk-assign via `update_layout` rather than `add_shape`/`add_annotation` in a
    # loop: each of those calls re-validates the whole figure, so doing it once per
    # qubit is O(n) validation passes instead of one - on a few hundred qubits that's
    # the difference between sub-second and 10+ second renders.
    fig.update_layout(
        shapes=list(fig.layout.shapes) + layer.shapes,
        annotations=list(fig.layout.annotations) + layer.annotations,
    )
    for trace_kwargs in layer.traces:
        fig.add_trace(Scattergl(**trace_kwargs))

    _apply_frame(fig, chip, geometry)
    fig.update_layout(_axis_label_layout(style))

    if show:
        fig.show()

    return fig
