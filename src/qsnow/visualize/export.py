"""Standalone HTML pages for chips and profiling experiments.

Each page holds one interactive figure under a header of the object's title,
description and key facts.
"""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Union

from qsnow.helpers.paths import claim_stamped_path, get_data_dir
from qsnow.visualize.interactive import (
    _noise_params,
    _size_label,
    visualize_interactive,
)
from qsnow.visualize.visualize import VisualizationStyle

if TYPE_CHECKING:
    from plotly.graph_objs._figure import Figure

    from qsnow.experiments import ProfilingExp, ResultsLike
    from qsnow.interface.chip import Chip

__all__ = [
    "export_chip",
    "export_html",
    "export_profiling",
]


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


def _export_path(path: Optional[Union[str, Path]], name: str) -> Path:
    """`path`, else a fresh `<name>_<timestamp>.html` under the data directory."""
    if path is None:
        path = claim_stamped_path(get_data_dir() / "html", name, ".html")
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
    """Write the export page for `fig` to `path` and return `path`.

    The figure sits under a header of `title`, `desc` and the `stats` boxes.
    """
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
    """Write a standalone interactive HTML page for a qSNOW object and return its path.

    Dispatches on the object's type to `export_chip` or `export_profiling`; the page
    layout is specific to each type.

    Args:
        obj: The `Chip` or `ProfilingExp` to export.
        path: Where to write the page. Defaults to a fresh timestamped file under the
            data directory's `html/` folder.
        styles: The figure's dropdown views, keyed by label. Defaults to the object's
            own views.
        title: The page heading. Defaults to the object's tag name.
        label: Names the default file in place of the chip's size.
        include_plotlyjs: How the page carries plotly.js, as plotly's
            `Figure.to_html` takes it: `True` embeds it, `"cdn"` links it.
        **kwargs: Passed on to the exporter; a `ProfilingExp` needs `results`.

    Raises:
        AttributeError: If `obj` is a `ProfilingExp` and no `results` are given.
        NotImplementedError: If `obj` is neither a `Chip` nor a `ProfilingExp`.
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
    """Write a standalone interactive HTML page for `ProfilingExp` results.

    Args:
        exp: The experiment whose chip and setup head the page.
        results: A persisted `ExperimentResults` record, or the dict
            `ProfilingExp.run()` returns (`exp.results`).
        path: Where to write the page. Defaults to a fresh timestamped file under the
            data directory's `html/` folder.
        styles: The figure's dropdown views, keyed by label. Defaults to the
            experiment's chip views plus its LER and placement views.
        title: The page heading. Defaults to the experiment's tag name, else
            "Profiling Experiment".
        label: Names the default file in place of the chip's size.
        include_plotlyjs: How the page carries plotly.js, as plotly's
            `Figure.to_html` takes it: `True` embeds it, `"cdn"` links it.
        **kwargs: Accepted for `export_html` and ignored.

    Returns:
        The path the page was written to.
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
    """Write a standalone interactive HTML page for `Chip` and return its path.

    Args:
        chip: The chip to draw.
        path: Where to write the page. Defaults to a fresh timestamped file under the
            data directory's `html/` folder.
        styles: The figure's dropdown views, keyed by label. Defaults to
            `default_interactive_styles(chip)`.
        title: The page heading. Defaults to the chip's tag name, else "Chip".
        label: Names the default file in place of the chip's size.
        include_plotlyjs: How the page carries plotly.js, as plotly's
            `Figure.to_html` takes it: `True` embeds it, `"cdn"` links it.
    """
    if title is None:
        title = chip.tag.name or "Chip"
    path = _export_path(path, f"chip_{label or _size_label(chip)}")

    # the page header carries the title and chip facts, so suppress both in-figure
    fig = visualize_interactive(chip, styles, title="", subtitle="")

    summary = chip.summary()
    stats = _format_stat_box("Chip", _chip_stats(summary)) + _noise_box(summary)
    return _write_page(path, fig, title, chip.tag.desc, stats, include_plotlyjs)
