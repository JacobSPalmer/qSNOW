"""The paper figure style, for both plotting backends.

Matplotlib reads it from the `paper.mplstyle` style sheet shipped beside this module;
plotly from a `"qsnow-paper"` template built on plotly's default. The template is
registered when this module is imported, so any figure can opt in with
`template="qsnow-paper"`; `use_paper_style` makes both the default instead.
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

__all__ = ["PAPER_STYLE", "PAPER_TEMPLATE", "use_paper_style"]

PAPER_STYLE = Path(__file__).with_name("styles") / "paper.mplstyle"
"""The matplotlib style sheet: pass it to `plt.style.use` or `plt.style.context`."""

PAPER_TEMPLATE = "qsnow-paper"
"""The name the plotly template is registered under."""


def _register_paper_template() -> None:
    """Register the plotly paper template under `PAPER_TEMPLATE`."""
    template = go.layout.Template(pio.templates["plotly"])
    template.layout.font.update(size=18, family="Times New Roman", color="black")
    pio.templates[PAPER_TEMPLATE] = template


_register_paper_template()


def use_paper_style() -> None:
    """Make the paper style the default for every later matplotlib and plotly figure."""
    import matplotlib.pyplot as plt

    plt.style.use(PAPER_STYLE)
    pio.templates.default = PAPER_TEMPLATE
