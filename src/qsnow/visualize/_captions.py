"""The chip-level caption format shared by the matplotlib figure modules.

`profiling.py` (sweep outcomes) and `distributions.py` (sweep inputs) both title their
figures with a headline, the chip's noise model line, and an optional caller suffix.
Keeping the format here means a change to how a chip is described lands on every
figure at once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from qsnow.interface.chip import Chip

__all__ = [
    "chip_headline",
    "chip_suptitle",
    "figure_title",
    "noise_caption",
    "noise_model_name",
]


def noise_model_name(chip: Chip, default: Optional[str] = None) -> Optional[str]:
    """The name of the noise model `chip` records, or `default` when it records none."""
    return (chip.summary().get("noise_model") or {}).get("name", default)


def noise_caption(chip: Chip, shots: Optional[int]) -> str:
    """The `PED(type=..., mean=..., dev=..., shots=...)` line under a figure title.

    `shots` is omitted when None: a chip-only figure has no sampling to report.
    """
    name = noise_model_name(chip, "custom")
    p = np.array([n.p for n in chip.noise_map.values()], dtype=float)
    fields = [f"type={name}", f"mean={p.mean():.2g}", f"dev={p.std(ddof=1):.2g}"]
    if shots is not None:
        fields.append(f"shots={shots}")
    return f"PED({', '.join(fields)})"


def chip_headline(chip: Chip, subject: str) -> str:
    """`<subject> across LxH chip`, with the size in unit cells rather than coordinates."""
    length, height = chip.unit_dims
    return f"{subject} across {length}x{height} chip"


def chip_suptitle(
    headline: str, chip: Chip, shots: Optional[int], add_title: str = ""
) -> str:
    """Headline, noise caption, and caller suffix, one per line, blanks dropped."""
    return "\n".join(
        line for line in (headline, noise_caption(chip, shots), add_title) if line
    )


def figure_title(
    headline: str, chip: Chip, shots: Optional[int], add_title: str, *, title: bool
) -> str:
    """Return the title text a figure function draws.

    A paper figure (`title=False`) has its chip caption set in the surrounding text,
    but a note the caller passes as `add_title` still shows on its own.

    Args:
        headline: The figure's subject line.
        chip: The chip whose noise model the caption describes.
        shots: Shots per placement, or None for a chip-only figure.
        add_title: The caller's note; empty for none.
        title: Whether to draw the full chip caption.

    Returns:
        The caption with `add_title` appended, or `add_title` alone when `title` is
        off. Empty when there is nothing to draw.
    """
    if title:
        return chip_suptitle(headline, chip, shots, add_title)
    return add_title
