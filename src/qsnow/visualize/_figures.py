"""How every matplotlib figure function saves, shows or returns its figure."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from qsnow.experiments.profiling.runs import PathLike

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["PathLike", "finish_figure"]


def finish_figure(
    fig: Figure, save: Optional[PathLike], show: bool
) -> Optional[Figure]:
    """Save, show, and/or return `fig` - the one place the figure functions end.

    `save` writes the figure (parent directories created) before anything is shown, at
    the dpi the figure was made with. `show=True` then draws it and returns `None`:
    returning the figure too would draw it a second time, since a notebook renders a
    returned `Figure` on top of what `plt.show()` already drew.
    """
    import matplotlib.pyplot as plt

    if save is not None:
        path = Path(save)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    if show:
        plt.show()
        return None
    return fig
