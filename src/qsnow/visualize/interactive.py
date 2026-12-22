"""Interactive figures: plotly chip views with an in-figure style switcher."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Dict, List, Optional

from qsnow.visualize.visualize import (
    VisualizationStyle,
    _apply_frame,
    _as_quilt,
    _axis_label_layout,
    _build_style_layer,
    _compute_geometry,
    _font_px,
    _style_strips,
    coupler_heatmap_style,
    css_style,
    default_style,
    device_heatmap_style,
    module_style,
    noise_heatmap_style,
)

if TYPE_CHECKING:
    from plotly.graph_objs._figure import Figure

    from qsnow.interface.chip import Chip

__all__ = [
    "default_interactive_styles",
    "visualize_interactive",
]

# Extra top-margin pixels reserved for the style dropdown above the top-side axis.
_DROPDOWN_MARGIN_PX = 50
# Further top-margin pixels reserved when the figure carries a title/subtitle.
_TITLE_MARGIN_PX = 45
# Further top-margin pixels reserved for the active style's description caption,
# only added when at least one bundled style actually has a `desc`.
_DESC_MARGIN_PX = 22


def _style_desc_annotation(desc: str) -> Dict[str, object]:
    """Caption for the active style, pinned just above the plot's top axis labels.

    It sits inside the reserved `_DESC_MARGIN_PX` band. Annotation `yref="paper"` is
    relative to the *plotting area only* (unlike `layout.title.yref="container"`, which
    spans the whole figure) - it tops out at exactly 1.0 at the axis line, so a plain
    pixel `yshift` off that edge (matching the `pad` used for the dropdown/title) is all
    that's needed; no margin/figure-height fraction math required.
    """
    return dict(
        x=0.0,
        xref="paper",
        xanchor="left",
        y=1.0,
        yref="paper",
        yanchor="bottom",
        # clears the top-side axis tick labels (~20px) and sits within the
        # reserved _DESC_MARGIN_PX band above them
        yshift=55 + _DESC_MARGIN_PX // 2,
        text=desc,
        showarrow=False,
        align="left",
        font=dict(size=11, color="#6b7280"),
    )


def default_interactive_styles(chip: Chip) -> Dict[str, VisualizationStyle]:
    """The standard chip-level view bundle: status, CSS type, and noise heatmap.

    Gains a coupler view only when the couplers carry rates of their own; while they are
    still derived from their endpoints the view would restate the noise heatmap. Gains a
    module view for a `QuiltedChip`.
    """
    styles = {
        "Status": replace(
            default_style,
            desc="Qubit assignment status (inactive / logical / ancilla).",
        ),
        "CSS Type": replace(
            css_style,
            desc="Qubit's Calderbank-Shor-Steane role (X-check / Z-check / data / tiling buffer)",
        ),
        "Noise": noise_heatmap_style(
            chip, desc="Heatmap of each qubit's physical error rate p."
        ),
    }
    if chip.has_independent_couplers:
        styles["Coupler Noise"] = coupler_heatmap_style(
            chip, desc="Heatmap of each coupler's two-qubit error rate p."
        )
        styles["Qubit + Coupler"] = device_heatmap_style(
            chip,
            desc="Qubit and coupler error rates together, each on its own log scale.",
        )
    if (quilt := _as_quilt(chip)) is not None:
        styles["Modules"] = module_style(
            quilt, desc="Which module each qubit belongs to; seam couplers in bold."
        )
    return styles


def _noise_params(noise_model: Dict) -> Dict:
    """A noise-model summary's parameters: everything but its name and seed."""
    return {k: v for k, v in noise_model.items() if k not in ("name", "seed")}


def _noise_model_text(noise_model: Optional[Dict]) -> Optional[str]:
    """One-line description of a chip's noise-model tag metadata."""
    if not noise_model:
        return None
    name = noise_model.get("name", "unknown")
    params = ", ".join(f"{k}={v}" for k, v in _noise_params(noise_model).items())
    return f"{name} noise ({params})" if params else f"{name} noise"


def _size_label(chip: Chip) -> str:
    return f"{chip.unit_dims[0]}x{chip.unit_dims[1]}"


def _chip_subtitle(chip: Chip) -> str:
    """One-line chip summary shown under the figure title."""
    summary = chip.summary()
    n_tiles = summary["n_tiles"]
    parts = [
        f"{summary['n_qubits']} qubits",
        f"{n_tiles} tile" + ("" if n_tiles == 1 else "s"),
    ]
    noise = _noise_model_text(summary["noise_model"])
    if noise:
        parts.append(noise)
    return " · ".join(parts)


def visualize_interactive(
    chip: Chip,
    styles: Optional[Mapping[str, VisualizationStyle]] = None,
    *,
    active: Optional[str] = None,
    logical_color_gradient: bool = False,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    show: bool = False,
) -> Figure:
    """Build one figure with a dropdown that switches between named styles.

    Switching is pure plotly (`updatemenus`), so the figure stays interactive in
    notebooks and through `fig.write_html()` — no Python callbacks needed.

    The figure owns `layout.shapes`/`layout.annotations`: each dropdown click replaces
    both wholesale, so anything added to them outside `styles` is wiped on the first
    switch.

    Args:
        chip: The chip to draw.
        styles: Dropdown labels mapped to their styles, in dropdown order; `None` uses
            `default_interactive_styles(chip)`.
        active: Name of the style shown first; `None` shows the first.
        logical_color_gradient: Give each placed tile its own outline color, as in
            `visualize`.
        title: The figure title; `None` uses `chip.tag.name`, or "Chip LxH" for an
            unnamed chip, and `""` suppresses it.
        subtitle: The line beneath the title, shown only with a title; `None` uses a
            one-line chip summary (qubits/tiles/noise model), and `""` suppresses it.
        show: Also display the figure.

    Raises:
        ValueError: If `styles` is empty, or `active` names none of them.
    """
    from plotly.graph_objs._figure import Figure
    from plotly.graph_objs._scatter import Scatter

    if styles is None:
        styles = default_interactive_styles(chip)
    if not styles:
        raise ValueError("visualize_interactive requires at least one style.")

    names = list(styles)
    if active is None:
        active = names[0]
    if active not in styles:
        raise ValueError(f"Unknown active style {active!r}; available: {names}")
    active_idx = names.index(active)

    if title is None:
        title = chip.tag.name or f"Chip {_size_label(chip)}"
    if subtitle is None:
        subtitle = _chip_subtitle(chip)

    has_desc = any(s.desc for s in styles.values())

    # widest view wins per colorbar slot, so switching styles never resizes the plot
    font_px = _font_px()
    per_style = [_style_strips(s, font_px) for s in styles.values()]
    strips = [
        max(w[i] for w in per_style if len(w) > i)
        for i in range(max(map(len, per_style)))
    ]
    geometry = _compute_geometry(
        chip,
        strips,
        extra_top_margin=_DROPDOWN_MARGIN_PX
        + (_TITLE_MARGIN_PX if title else 0)
        + (_DESC_MARGIN_PX if has_desc else 0),
    )
    layers = {
        name: _build_style_layer(
            chip,
            style,
            geometry,
            logical_color_gradient=logical_color_gradient,
            name=name,
        )
        for name, style in styles.items()
    }
    # each view's annotations, plus its caption when the style has a `desc`
    annotations = {
        name: layers[name].annotations
        + ([_style_desc_annotation(style.desc)] if style.desc else [])
        for name, style in styles.items()
    }

    fig = Figure()
    # SVG traces (not Scattergl): point counts are small and exported standalone
    # HTML shouldn't depend on WebGL availability. Only the active trace is
    # visible; plotly draws colorbars only for visible traces, so each view's
    # colorbar shows/hides automatically. A style contributes one trace per colorbar
    # it draws, so each trace records the index of the style that owns it.
    owners: List[int] = []
    for i, layer in enumerate(layers.values()):
        for trace_kwargs in layer.traces:
            fig.add_trace(Scatter(**trace_kwargs, visible=i == active_idx))
            owners.append(i)

    fig.update_layout(
        shapes=layers[active].shapes,
        annotations=annotations[active],
        updatemenus=[
            dict(
                buttons=[
                    dict(
                        label=name,
                        method="update",
                        args=[
                            {"visible": [owner == i for owner in owners]},
                            {
                                "shapes": layer.shapes,
                                "annotations": annotations[name],
                                **_axis_label_layout(styles[name]),
                            },
                        ],
                    )
                    for i, (name, layer) in enumerate(layers.items())
                ],
                active=active_idx,
                direction="down",
                showactive=True,
                x=0.0,
                xanchor="left",
                y=1.0,
                yanchor="bottom",
                # lift the dropdown clear of the top-side axis tick labels
                pad=dict(b=32),
            )
        ],
    )

    _apply_frame(fig, chip, geometry)
    fig.update_layout(_axis_label_layout(styles[active]))

    if title:
        # centered over the plot area (not the full paper, which includes the
        # reserved colorbar strip) and anchored to the figure's top edge so
        # title, dropdown, and axis stack predictably in the top margin
        title_conf: Dict[str, object] = dict(
            text=title,
            x=geometry.domain_frac / 2,
            xanchor="center",
            y=1.0,
            yanchor="top",
            yref="container",
            pad=dict(t=14),
            font=dict(size=18),
        )
        if subtitle:
            title_conf["subtitle"] = dict(
                text=subtitle, font=dict(size=12, color="#6b7280")
            )
        fig.update_layout(title=title_conf)

    if show:
        fig.show()

    return fig
