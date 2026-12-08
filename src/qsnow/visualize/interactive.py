"""Interactive figures: in-figure style switching and standalone HTML export."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Union

from qsnow.visualize.visualize import (
    VisualizationStyle,
    _apply_frame,
    _as_quilt,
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

    from qsnow.experiments import ProfilingExp, ResultsLike
    from qsnow.interface.chip import Chip

__all__ = [
    "default_interactive_styles",
    "export_html",
    "visualize_interactive",
    "export_profiling",
    "export_chip",
]

# Extra top-margin pixels reserved for the style dropdown above the top-side axis.
_DROPDOWN_MARGIN_PX = 50
# Further top-margin pixels reserved when the figure carries a title/subtitle.
_TITLE_MARGIN_PX = 45
# Further top-margin pixels reserved for the active style's description caption,
# only added when at least one bundled style actually has a `desc`.
_DESC_MARGIN_PX = 22


def _style_desc_annotation(desc: str) -> Dict[str, object]:
    """Caption for the active style, pinned just above the plot's top axis
    line/tick labels, inside the reserved `_DESC_MARGIN_PX` band.

    Annotation `yref="paper"` is relative to the *plotting area only* (unlike
    `layout.title.yref="container"`, which spans the whole figure) - it tops
    out at exactly 1.0 at the axis line, so a plain pixel `yshift` off that
    edge (matching the `pad` used for the dropdown/title below) is all that's
    needed; no margin/figure-height fraction math required.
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
    """
    Build one figure with a dropdown that switches between named styles.

    `styles` maps dropdown labels to `VisualizationStyle`s (insertion order =
    dropdown order); `None` uses `default_interactive_styles(chip)`. `active`
    selects the initially shown style by name (default: the first). `title`
    defaults to `chip.tag.name` or "Chip LxH"; `subtitle` defaults to a
    one-line chip summary (qubits/tiles/noise model) shown beneath it. Pass
    `""` for either to suppress it.

    Switching is pure plotly (`updatemenus`), so the figure stays interactive
    in notebooks and through `fig.write_html()` — no Python callbacks needed.

    The figure owns `layout.shapes`/`layout.annotations`: each dropdown click
    replaces both wholesale, so anything added to them outside `styles` is
    wiped on the first switch.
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
                            {"shapes": layer.shapes, "annotations": annotations[name]},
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


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>qSNOW - {title}</title>
<style>
  body {{
    font-family: system-ui, sans-serif;
    color: #1f2933;
    background: #fafafa;
    margin: 0;
    padding: 2rem 1.5rem;
    display: flex;
    justify-content: center;
  }}
  .page {{ width: min(100%, {page_width}px); }}
  /* indented by the figure's left margin so the header lines up with the plot frame */
  .header {{ margin: 20px 0 20px 0; max-width: 100%; }}
  h2 {{ font-size: 1rem; font-weight: 650; margin: 0; }}
  .desc {{ margin: 0.4rem 0 0; color: #616e7c; font-style: italic; }}
  /* row of stat boxes: boxes grow to fill leftover width and wrap onto new
     rows once they'd drop below their minimum width, so the row never trails
     off with a lone box hugging the left edge */
  .stats-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin: 1rem 0 0;
  }}
  .stat-box {{
    flex: 1 1 220px;
    padding: 0.7rem 1.2rem;
    border: 1px solid #e4e7eb;
    border-radius: 6px;
    background: #ffffff;
  }}
  .stat-box-title {{
    color: #000000;
    font-size: 0.70rem;
    font-style: bold;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin: 0 0 0.5rem;
  }}
  .stat-box dl {{
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    gap: 0.5rem 2rem;
    margin: 0;
  }}
  .stat-box dl > div {{ display: flex; flex-direction: column; }}
  .stat-box dt {{
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #7b8794;
  }}
  .stat-box dd {{
    margin: 0;
    font-size: 0.95rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }}
  .figure {{ overflow-x: auto; }}
</style>
</head>
<body>
<div class="page">
<div class="header">
    <h2>qSNOW {title}</h2>
    {desc}
    <div class="stats-row">
        {stats}
    </div>
</div>
    <div class="figure" style="border: 1px solid #e4e7eb; border-radius: 8px;">{figure_div}</div>
</div>
</body>
</html>
"""


def _size_label(chip: Chip) -> str:
    return f"{chip.unit_dims[0]}x{chip.unit_dims[1]}"


def _export_path(path: Optional[Union[str, Path]], name: str) -> Path:
    """`path`, else a fresh `<name>_<timestamp>.html` under the data directory."""
    # deferred import: qsnow.helpers.serialize imports the experiment stack,
    # which imports this package (same pattern as Experiment.save)
    from qsnow.helpers.serialize import _claim_stamped_path, get_data_dir

    if path is None:
        path = _claim_stamped_path(get_data_dir() / "html", name, ".html")
    else:
        path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_page(
    path: Path,
    fig: Figure,
    title: str,
    desc: Optional[str],
    stats: str,
    include_plotlyjs: Union[bool, str],
) -> Path:
    """Write the export page for `fig` to `path` under a header of `title`, `desc` and
    the `stats` boxes, and return `path`."""
    figure_div = fig.to_html(
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        config={"responsive": True, "displaylogo": False},  # TODO - logo
    )
    desc_html = f'\n<p class="desc">{escape(desc)}</p>' if desc else ""
    path.write_text(
        _HTML_TEMPLATE.format(
            title=escape(title),
            desc=desc_html,
            stats=stats,
            page_width=int(fig.layout.width),
            figure_div=figure_div,
        ),
        encoding="utf-8",
    )
    return path


def _format_stat_box(title: str, stats: Mapping[str, object]) -> str:
    return (
        f'<div class="stat-box"><p class="stat-box-title">{escape(title)}</p>'
        f"<dl>{_format_stat_rows(stats)}</dl></div>"
    )


def _format_stat_rows(stats: Mapping[str, object]) -> str:
    """Render a stats mapping as `<dt>/<dd>` rows, formatting floats to 3 sig figs."""
    return "".join(
        f"<div><dt>{escape(name)}</dt><dd>"
        f"{escape(f'{value:.3g}' if isinstance(value, float) else str(value))}"
        f"</dd></div>"
        for name, value in stats.items()
    )


# TODO - revist the whole look of the exportable. fine for now and unimportant overall but it looks clunky and lame
# TODO - cleanup the noise and chip stats
def _noise_stats(summary: Dict[str, object]) -> Dict[str, str]:
    """Noise-model facts for the stats strip, built without mutating the summary."""
    noise = summary.get("noise_model")
    if not isinstance(noise, dict):
        return {}
    stats = {"type": noise["name"]} if noise.get("name") else {}
    return stats | _noise_params(noise)


def _noise_box(chip_summary: Dict[str, object]) -> str:
    """The noise-model stats box for a chip summary, or "" when it records no model."""
    if not chip_summary.get("noise_model"):
        return ""
    return _format_stat_box("Noise Model", _noise_stats(chip_summary))


def _chip_stats(summary: Dict[str, object]) -> Dict[str, str]:
    """Chip facts formatted for the export page's stats strip."""
    length, height = summary["unit_size"]
    grid_l, grid_h = summary["grid_size"]
    return {
        "Size": f"{length} × {height}",
        "Grid": f"{grid_l} × {grid_h}",
        "Qubits": str(summary["n_qubits"]),
        "Tiles": str(summary["n_tiles"]),
    }


def _tile_stats(summary):
    length, height = summary["dims"]
    return {"Distance": str(summary["distance"]), "Size": f"{length} × {height}"}


def export_html(
    obj,
    path: Optional[Union[str, Path]] = None,
    *,
    styles: Optional[Mapping[str, VisualizationStyle]] = None,
    title: Optional[str] = None,
    label: Optional[str] = None,
    include_plotlyjs: Union[bool, str] = True,
    **kwargs,
) -> Path:
    """
    Write a standalone interactive HTML page for qSNOW object and return its path.

    The layout and details are qSNOW object-specific and thus the object must be supported by this method, else this raises a `NotImplementedError`.
    """

    # deferred import: qsnow.helpers.serialize imports the experiment stack,
    # which imports this package (same pattern as Experiment.save)
    from qsnow.experiments import ProfilingExp
    from qsnow.interface import Chip

    match obj:
        case ProfilingExp():
            results = kwargs.pop("results", None)
            if not results:
                raise AttributeError(
                    "The experiment result must be explicitly passed as keyword arguement `results`"
                )
            return export_profiling(
                obj,
                results,
                path,
                styles=styles,
                title=title,
                label=label,
                include_plotlyjs=include_plotlyjs,
                **kwargs,
            )
        case Chip():
            return export_chip(
                obj,
                path,
                styles=styles,
                title=title,
                label=label,
                include_plotlyjs=include_plotlyjs,
                **kwargs,
            )
        case _:
            raise NotImplementedError(
                f"Exporting as stand-alone HTML not implemented for object type: {type(obj)}"
            )


def export_profiling(
    exp: ProfilingExp,
    results: ResultsLike,
    path: Optional[Union[str, Path]] = None,
    *,
    styles: Optional[Mapping[str, VisualizationStyle]] = None,
    title: Optional[str] = None,
    label: Optional[str] = None,
    include_plotlyjs: Union[bool, str] = True,
    **kwargs,
) -> Path:
    """
    Write a standalone interactive HTML page for `ProfilingExp` results and return its path.

    `results` is either a persisted `ExperimentResults` record or the dict
    `ProfilingExp.run()` returns (`exp.results`).
    """
    if title is None:
        title = exp.tag.name or "Profiling Experiment"
    path = _export_path(path, f"experiment_profiling_{label or _size_label(exp.chip)}")

    results = exp._results_record(results)
    if styles is None:
        styles = exp._interactive_styles(results)

    # the page header carries the title and chip facts, so suppress both in-figure
    fig = visualize_interactive(exp.chip, styles, title="", subtitle="")

    summary = exp.summary()
    chip_stats = _chip_stats(summary.get("chip"))
    chip_stats.pop("Tiles")
    exp_stats = {
        "Placements": str(summary["placements"]),
        "Shots": str(results.run_config.get("shots", "N/A")),
    }
    stats = (
        _format_stat_box("Chip", chip_stats)
        + _format_stat_box("Tile", _tile_stats(summary.get("tile")))
        + _format_stat_box("Experiment", exp_stats)
        + _noise_box(summary["chip"])
    )
    return _write_page(path, fig, title, exp.tag.desc, stats, include_plotlyjs)


def export_chip(
    chip: Chip,
    path: Optional[Union[str, Path]] = None,
    *,
    styles: Optional[Mapping[str, VisualizationStyle]] = None,
    title: Optional[str] = None,
    label: Optional[str] = None,
    include_plotlyjs: Union[bool, str] = True,
) -> Path:
    """
    Write a standalone interactive HTML page for `Chip` and return its path.
    """
    if title is None:
        title = chip.tag.name or "Chip"
    path = _export_path(path, f"chip_{label or _size_label(chip)}")

    # the page header carries the title and chip facts, so suppress both in-figure
    fig = visualize_interactive(chip, styles, title="", subtitle="")

    summary = chip.summary()
    stats = _format_stat_box("Chip", _chip_stats(summary)) + _noise_box(summary)
    return _write_page(path, fig, title, chip.tag.desc, stats, include_plotlyjs)
