"""Profiling sweeps as records: one `ProfileRun` per code distance.

A sweep leaves an `experiment_*.flake` / `results_*.flake` pair per distance (see
`qsnow.helpers.serialize`). `ProfilingExp.sweep` writes them under the names
`profile_label` gives, and `load_profile_runs` reads one sweep back by the same names,
so a fresh sweep and a reloaded one are the same `ProfileRunSet`. The analysis
(`analysis.py`) and the figures (`qsnow.visualize`) read from these records.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypeAlias,
    Union,
)

import numpy as np

if TYPE_CHECKING:
    from qsnow.experiments.experiment import Experiment, ExperimentResults
    from qsnow.interface.chip import Chip
    from qsnow.visualize.visualize import VisualizationStyle

__all__ = [
    "DEFAULT_DISTANCES",
    "RUNTIME_PHASES",
    "ProfileRun",
    "ProfileRunSet",
    "load_profile_runs",
    "profile_label",
]

PathLike = Union[str, Path]

# Distances profiled and loaded when none are given.
DEFAULT_DISTANCES = (3, 5, 7, 9, 11, 13, 15, 17)

# The timed phases of `ProfilingExp.run`, recorded under
# `run_config["stats"]["runtime"]`.
RUNTIME_PHASES = ("generation", "sampling", "topup")


def profile_label(label: str, distance: int, chip: Chip) -> str:
    """Return the name a distance's flakes are saved under.

    Args:
        label: The sweep's label, as given to `ProfilingExp.sweep`; empty for none.
        distance: The code distance of this run.
        chip: The chip the sweep runs on; its size is part of the name.

    Returns:
        `[<label>_]d<distance>_<L>x<H>`.
    """
    stem = f"d{distance}_{chip.unit_dims[0]}x{chip.unit_dims[1]}"
    return f"{label}_{stem}" if label else stem


def _sweep_of(path: Path, distance: int) -> Optional[Tuple[str, str]]:
    """Return `(label, sweep)` for an experiment flake of `distance`, else None.

    A sweep's flakes are `experiment_<name>_<timestamp>.flake`, with the name laid out
    as `profile_label` writes it, optionally followed by more `_`-separated text.
    `sweep` is the name with its distance blanked out (`Quilt_d*_30x30`), which is
    what the flakes of one sweep share across distances. Requiring the chip size right
    after the distance keeps `pilot_d3_x_d5_30x30` from reading as a d3 flake.
    """
    # deferred import: qsnow.helpers.serialize imports this package
    from qsnow.helpers.serialize import _split_stamp

    stamped = _split_stamp(path.stem)
    if stamped is None:
        return None
    match = re.fullmatch(
        rf"experiment_(?:(?P<label>.+?)_)?d{distance}(?:_(?P<rest>\d+x\d+.*?))?",
        stamped[0],
    )
    if match is None:
        return None
    label, rest = match["label"] or "", match["rest"]
    sweep = (f"{label}_" if label else "") + "d*" + (f"_{rest}" if rest else "")
    return label, sweep


def _sweep_flakes(
    root: Path, distance: int, label: Optional[str]
) -> Dict[str, List[Path]]:
    """Map each sweep in `root` with a `distance` experiment flake to those flakes.

    Looks in `root/experiments`, where saving puts them, and in `root` itself, but no
    deeper, so one folder's sweep is never mixed with a sibling folder's.
    """
    sweeps: Dict[str, List[Path]] = {}
    for folder in (root / "experiments", root):
        for path in folder.glob("experiment_*.flake"):
            found = _sweep_of(path, distance)
            if found is None or (label is not None and found[0] != label):
                continue
            sweeps.setdefault(found[1], []).append(path)
    return sweeps


# Confidence level of the per-placement LER interval (`ProfileRun.ler_intervals`). The
# interval is the Wilson score interval (Wilson 1927), the textbook binomial interval that
# behaves at small counts, so a placement held at the sampler's error floor gets an
# honest, asymmetric bound, and a zero-error placement gets `low = 0, high ~= 3/shots`
# (the rule of three).
_INTERVAL_CONFIDENCE = 0.95


# ------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------


@contextmanager
def _data_dir(directory: Optional[PathLike]) -> Iterator[None]:
    """Point `serialize`'s global data root at `directory` for the duration of the block.

    The root is process-global state, so restore it on the way out - otherwise plotting
    one directory silently redirects every later export/import in the session.
    """
    # deferred import: qsnow.helpers.serialize imports this package
    from qsnow.helpers import serialize

    if directory is None:
        yield
        return

    previous = serialize.get_data_dir()
    serialize.set_data_dir(directory)
    try:
        yield
    finally:
        serialize.set_data_dir(previous)


@dataclass(frozen=True)
class ProfileRun:
    """One distance's profiling sweep: the experiment setup plus its results flake."""

    distance: int
    experiment: Experiment
    results: ExperimentResults

    @property
    def chip(self) -> Chip:
        chip = getattr(self.experiment, "chip", None)
        if chip is None:
            raise AttributeError(
                f"{type(self.experiment).__name__} has no chip, so its results cannot "
                "be profiled."
            )
        return chip

    @property
    def lers(self) -> np.ndarray:
        """Logical error rate per tile placement."""
        return np.array(
            [
                # newer flakes store `ler` outright; older ones only have the raw counts
                entry.get("ler", entry["errors"] / entry["shots"])
                for entry in self.results.results.values()
            ],
            dtype=float,
        )

    @property
    def error_counts(self) -> np.ndarray:
        """Raw logical error count per tile placement."""
        return np.array(
            [entry["errors"] for entry in self.results.results.values()], dtype=float
        )

    @property
    def shots(self) -> Optional[int]:
        return self.results.run_config.get("shots")

    def ler_intervals(
        self, confidence: float = _INTERVAL_CONFIDENCE
    ) -> Tuple[np.ndarray, np.ndarray]:
        """`(low, high)` Wilson score bounds on each placement's LER, in `lers` order.

        Computed from the stored `errors`/`shots` counts, so it needs no re-run. This is
        the measurement uncertainty on each placement; the sweep itself visits every
        valid placement, so there is no sampling uncertainty on the distribution.
        """
        from scipy.stats import binomtest

        bounds = [
            binomtest(int(entry["errors"]), int(entry["shots"])).proportion_ci(
                confidence_level=confidence, method="wilson"
            )
            for entry in self.results.results.values()
        ]
        return (
            np.array([b.low for b in bounds], dtype=float),
            np.array([b.high for b in bounds], dtype=float),
        )

    def values(self, scope: Literal["ler", "errors"] = "ler") -> np.ndarray:
        return self.lers if scope == "ler" else self.error_counts

    def stats(self) -> Dict[str, float]:
        """Spread of this run's LERs. `ratio` is `inf` when some placement saw no errors."""
        lers = self.lers
        lo, hi = float(lers.min()), float(lers.max())
        return {
            "n": float(lers.size),
            "min": lo,
            "max": hi,
            "range": hi - lo,
            "ratio": hi / lo if lo else float("inf"),
            "mean": float(lers.mean()),
            # stdev is undefined for a single sample; report 0 rather than raising
            "stdev": float(lers.std(ddof=1)) if lers.size > 1 else 0.0,
            "zeros": float(np.count_nonzero(lers == 0)),
            "runtime": sum(self.runtimes().values()),
        }

    def runtimes(self) -> Dict[str, float]:
        """Seconds spent in each of `RUNTIME_PHASES`; an unrecorded phase reads 0."""
        recorded = self.results.run_config.get("stats", {}).get("runtime", {})
        return {phase: float(recorded.get(phase, 0)) for phase in RUNTIME_PHASES}

    # ------------------------------------------------------------------
    # Interactive views of the flakes behind this run
    # ------------------------------------------------------------------

    def show(
        self,
        *,
        chip_only: bool = False,
        extra_styles: Optional[Mapping[str, VisualizationStyle]] = None,
    ) -> None:
        """Open the interactive plotly view of the flakes behind this run.

        By default this is the experiment's own view - for a packing sweep, the LER
        heatmap over every placement. `chip_only` shows just the chip the sweep ran on
        (layout / status / noise), which is the setup rather than the outcome.
        """
        if chip_only:
            self.chip.show(interactive=True, extra_styles=extra_styles)
            return
        try:
            self.experiment.show(self.results, extra_styles=extra_styles)
        except NotImplementedError:
            # a bare Experiment, or a subclass that has not implemented show(); the
            # chip it ran on is still worth putting on screen
            self.chip.show(interactive=True, extra_styles=extra_styles)

    def export(
        self, path: Optional[PathLike] = None, *, chip_only: bool = False, **kwargs
    ):
        """Write the same view to a standalone interactive HTML page, returning its path.

        Mirrors `show()`: the experiment's view by default, the chip's with `chip_only`.
        Extra keyword arguments (`styles`, `title`, `label`, `include_plotlyjs`) are
        forwarded to `qsnow.visualize.interactive.export_html`.
        """
        from qsnow.visualize.interactive import export_html

        if chip_only:
            return export_html(self.chip, path, **kwargs)
        return export_html(self.experiment, path, results=self.results, **kwargs)


ProfileRunSet: TypeAlias = Dict[int, ProfileRun]
"""One profiling sweep per code distance, keyed by distance."""


def load_profile_runs(
    distances: Sequence[int] = DEFAULT_DISTANCES,
    directory: Optional[PathLike] = None,
    *,
    label: Optional[str] = None,
) -> ProfileRunSet:
    """Load one saved profiling sweep: an experiment and its results per distance.

    Each distance's newest experiment flake is paired with the results flake that the
    experiment itself references, so a re-run or a neighbouring sweep can never supply
    another run's results.

    Args:
        distances: The code distances to load.
        directory: The data folder the sweep was saved under (its flakes sit in
            `directory/experiments`, or directly in `directory`). Defaults to the
            configured data root.
        label: The sweep's name, as given to `ProfilingExp.sweep(label=...)`. Needed
            only when the folder holds more than one sweep.

    Returns:
        The sweep's runs, keyed by distance.

    Raises:
        FileNotFoundError: If a distance has no experiment flake, or its experiment
            references no results flake that is on disk.
        ValueError: If the folder holds more than one matching sweep.
    """
    # deferred import: qsnow.helpers.serialize imports this package
    from qsnow.helpers import serialize

    root = Path(directory) if directory is not None else serialize.get_data_dir()
    found = {d: _sweep_flakes(root, d, label) for d in distances}

    named = f" labelled {label!r}" if label is not None else ""
    for d, sweeps in found.items():
        if not sweeps:
            raise FileNotFoundError(
                f"No d{d} experiment flake{named} in {root} or {root / 'experiments'}."
            )
    sweeps = sorted(set().union(*found.values()))
    if len(sweeps) > 1:
        raise ValueError(
            f"{root} holds more than one sweep{named} ({', '.join(sweeps)}). Pass "
            "`label=` to choose one, or keep each sweep in a folder of its own."
        )

    runs: ProfileRunSet = {}
    for d, by_sweep in found.items():
        (paths,) = by_sweep.values()
        newest = max(paths, key=serialize._export_order)
        experiment, results = serialize.import_experiment(newest)
        if results is None:
            raise FileNotFoundError(
                f"{newest} references no results flake that is on disk."
            )
        runs[d] = ProfileRun(distance=d, experiment=experiment, results=results)
    return runs
