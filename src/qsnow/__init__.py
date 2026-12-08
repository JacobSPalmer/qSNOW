"""qSNOW: chip-wide noise landscapes and QEC experiments on Stim circuits.

The names a first script needs are importable from here; figures live in
`qsnow.visualize`, which is kept out of `import qsnow` so it stays fast.
"""

import logging

from qsnow._version import __version__
from qsnow.experiments import ProfilingExp, load_profile_runs
from qsnow.helpers import export_flake, import_flake, import_latest, set_data_dir
from qsnow.interface import (
    CHECKERBOARD,
    SQUARE,
    ChannelRule,
    Chip,
    InjectionRule,
    LogicalTile,
    QuiltedChip,
    Ruleset,
    SCTile,
    si1000,
)
from qsnow.interface.noise import (
    Custom,
    LogSkewContour,
    NoiseDistribution,
    NormalContour,
    RandomGaussian,
    RandomUniform,
    SkewContour,
    Uniform,
)

__all__ = [
    "CHECKERBOARD",
    "SQUARE",
    "ChannelRule",
    "Chip",
    "Custom",
    "InjectionRule",
    "LogSkewContour",
    "LogicalTile",
    "NoiseDistribution",
    "NormalContour",
    "ProfilingExp",
    "QuiltedChip",
    "RandomGaussian",
    "RandomUniform",
    "Ruleset",
    "SCTile",
    "SkewContour",
    "Uniform",
    "__version__",
    "export_flake",
    "import_flake",
    "import_latest",
    "load_profile_runs",
    "set_data_dir",
    "si1000",
]

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())
# TODO - add logging configuration to global config
