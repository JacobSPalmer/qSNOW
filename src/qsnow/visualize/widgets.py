"""ipywidgets explorers for flipping through sweeps and chips in a notebook.

These need the `notebook` extra (`pip install qsnow[notebook]`). ipywidgets is imported
when an explorer is opened, so the rest of `qsnow.visualize` works without it.

Each explorer keeps only its newest call live: opening it again closes the previous
call's widgets, so a re-run notebook cell cannot leave stale views rendering.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

from qsnow.experiments.profiling.runs import ProfileRunSet

from .profiling import ler_cdf
from .visualize import device_heatmap_style, visualize

if TYPE_CHECKING:
    from qsnow.interface.chip import Chip

__all__ = ["chip_heatmap_explorer", "ler_cdf_explorer"]

_live_widgets: Dict[str, List] = {}


def _require_widgets():
    """`(ipywidgets, IPython.display.display)`, or an ImportError naming the extra."""
    try:
        import ipywidgets
        from IPython.display import display
    except ImportError as err:
        raise ImportError(
            "The qSNOW explorers need ipywidgets: pip install 'qsnow[notebook]'"
        ) from err
    return ipywidgets, display


def _replace_live_widgets(name: str, new: List) -> None:
    """Close the widgets last registered under `name`; register `new` in their place."""
    for widget in _live_widgets.pop(name, []):
        widget.close()
    _live_widgets[name] = new


def _box_limit(value: Optional[float]) -> Optional[float]:
    """A limit box's value, or None (auto) when the box is blank, which reads 0.0."""
    return value if value and value > 0 else None


def _limit_pair(lo: float, hi: float) -> Optional[Tuple[float, float]]:
    """`(lo, hi)` when both limit boxes are set, else None (auto).

    A colour scale needs both ends, so one blank box leaves the whole scale on auto.
    """
    lo, hi = _box_limit(lo), _box_limit(hi)
    return (lo, hi) if lo is not None and hi is not None else None


def ler_cdf_explorer(
    run_sets: Mapping[str, ProfileRunSet],
    descriptions: Optional[Mapping[str, str]] = None,
) -> None:
    """
    `ler_cdf` of any of `run_sets` (`{label: ProfileRunSet}`), picked from a dropdown,
    with an optional baseline from the same map and editable x-limits; a blank limit
    box leaves that end on auto.

    `descriptions` maps a label to the text appended to its figure's title.
    """
    widgets, display = _require_widgets()
    if not run_sets:
        raise ValueError("ler_cdf_explorer needs at least one run set to show.")
    descriptions = descriptions or {}
    labels = list(run_sets)

    primary = widgets.Dropdown(options=labels, value=labels[0], description="Primary: ")
    baseline = widgets.Dropdown(
        options=[("None", None)] + [(label, label) for label in labels],
        value=None,
        description="Baseline: ",
    )
    upper = widgets.FloatText(value=None, description="Upper lim: ")
    lower = widgets.FloatText(value=None, description="Lower lim: ")
    controls = widgets.TwoByTwoLayout(
        top_left=primary, bottom_left=baseline, top_right=upper, bottom_right=lower
    )

    def update(primary_label, baseline_label, upper_lim, lower_lim):
        import matplotlib.pyplot as plt

        plt.close("all")
        desc = descriptions.get(primary_label)
        ler_cdf(
            result_set=run_sets[primary_label],
            title=False,
            add_title=f"LER Dist. CDF - {desc}" if desc else "",
            baseline_set=run_sets[baseline_label] if baseline_label else None,
            labels=(primary_label, baseline_label) if baseline_label else None,
            limits=(_box_limit(lower_lim), _box_limit(upper_lim)),
            verbose=False,
        )

    out = widgets.interactive_output(
        update,
        {
            "primary_label": primary,
            "baseline_label": baseline,
            "upper_lim": upper,
            "lower_lim": lower,
        },
    )
    _replace_live_widgets("ler_cdf", [primary, baseline, upper, lower, controls, out])
    display(controls, out)


def chip_heatmap_explorer(
    chips: Union[Mapping[str, Chip], Sequence[Chip]],
    *,
    limits: Optional[Tuple[float, float]] = None,
    coupler_limits: Optional[Tuple[float, float]] = None,
    log: bool = True,
    **style_kwargs,
) -> None:
    """
    The `device_heatmap_style` heatmap of any of `chips`, picked from a dropdown.

    `chips` is a `{label: chip}` map or a sequence (labelled by tag name). The qubit and
    coupler colour limits are editable, prefilled from `limits` and `coupler_limits`; a
    pair applies only when both boxes are set, so a blank box means auto. `style_kwargs`
    go straight to `device_heatmap_style`.
    """
    widgets, display = _require_widgets()
    if isinstance(chips, Mapping):
        options = list(chips.items())
    else:
        options = [(c.tag.name or f"chip {i}", c) for i, c in enumerate(chips)]
    if not options:
        raise ValueError("chip_heatmap_explorer needs at least one chip to show.")

    chip_dropdown = widgets.Dropdown(options=options, description="Chip: ")
    qubit_lo, qubit_hi = (
        widgets.FloatText(value=v, description=d)
        for v, d in zip(limits or (0.0, 0.0), ("Qubit lo: ", "Qubit hi: "))
    )
    coupler_lo, coupler_hi = (
        widgets.FloatText(value=v, description=d)
        for v, d in zip(coupler_limits or (0.0, 0.0), ("Coupler lo: ", "Coupler hi: "))
    )
    qubit_row = widgets.HBox([qubit_lo, qubit_hi])
    coupler_row = widgets.HBox([coupler_lo, coupler_hi])
    controls = widgets.VBox([chip_dropdown, qubit_row, coupler_row])

    def update(chip, q_lo, q_hi, c_lo, c_hi):
        style = device_heatmap_style(
            chip,
            log=log,
            limits=_limit_pair(q_lo, q_hi),
            coupler_limits=_limit_pair(c_lo, c_hi),
            **style_kwargs,
        )
        visualize(chip, style=style).show()

    out = widgets.interactive_output(
        update,
        {
            "chip": chip_dropdown,
            "q_lo": qubit_lo,
            "q_hi": qubit_hi,
            "c_lo": coupler_lo,
            "c_hi": coupler_hi,
        },
    )
    _replace_live_widgets(
        "chip_heatmap",
        [
            chip_dropdown,
            qubit_lo,
            qubit_hi,
            coupler_lo,
            coupler_hi,
            qubit_row,
            coupler_row,
            controls,
            out,
        ],
    )
    display(controls, out)
