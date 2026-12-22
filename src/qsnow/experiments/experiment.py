"""The `Experiment` base class and the `ExperimentResults` record of a run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Union

from qsnow.experiments.progress import PhasedProgress
from qsnow.interface.models import Tag

if TYPE_CHECKING:
    from qsnow.visualize.visualize import VisualizationStyle

__all__ = [
    "Experiment",
    "ExperimentResults",
    "ResultsLike",
]


class Experiment:
    """Base class for all experiments.

    Stores the configuration object and general properties shared by every
    experiment; subclass-specific state lives on the subclass itself.

    Workflow: implement `run()` in the subclass, then use the inherited
    `save()` / `save_results()` to persist the setup and each run's results as
    separate artifacts (see `qsnow.helpers.serialize`).

    Args:
        desc: Freeform text recording what the experiment is and any context or
            details not tracked elsewhere; stored on `tag`.
        **config: Initial configuration values.

    Attributes:
        tag: Generic annotation (name, desc, metadata).
        config: General configuration values, including run parameters.
        results: Output of the latest `run()`.
        source: Path this experiment was last saved to or loaded from.
        results_refs: Every results file this experiment generated, each named
            relative to the setup file's own directory (see `serialize.flake_ref`), so
            the setup and its results stay linked when the data folder moves as a unit.
    """

    def __init__(self, desc: str = "", **config):
        self.tag: Tag = Tag(desc=desc)
        self.config: Dict = config
        self.results: Dict = {}
        self.source: Optional[Path] = None
        self.results_refs: List[str] = []

    @property
    def desc(self) -> Optional[str]:
        """Freeform description; convenience accessor for `self.tag.desc`."""
        return self.tag.desc

    @desc.setter
    def desc(self, value: Optional[str]) -> None:
        self.tag.desc = value

    def progress(
        self, phases: Optional[int] = None, title: Optional[str] = None, **kwargs
    ) -> PhasedProgress:
        """Create the shared phased progress display for this experiment's `run()`.

        Subclasses open each phase via `PhasedProgress.phase()` /
        `PhasedProgress.track()`:

        ```python
        with self.progress(phases=2) as prog:
            for item in prog.track(items, "Generating circuits"):
                ...
            with prog.phase("Sampling circuits", total=shots) as ph:
                ...  # ph.advance(n) from a callback
        ```

        Args:
            phases: The number of sequential phases, used to label each bar
                `[i/phases]`.
            title: The display's title, shown after `Exp: `. Defaults to the class
                name, or a title the subclass derives from its setup.
            **kwargs: Forwarded to `PhasedProgress`.
        """
        title = title or self._default_progress_title()
        return PhasedProgress(f"Exp: {title}", phases=phases, **kwargs)

    def run(self, *args, **kwargs) -> Dict:
        """Execute the experiment, populating and returning `self.results`.

        Implementations should record run parameters in `self.config` so they
        ride along with the saved results record, and should leave the setup
        (chip, tiles) as they found it, so a second `run()` or a `save()` after
        the run does not see sweep state.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement run().")

    def _results_record(
        self, results: Optional[ResultsLike] = None
    ) -> ExperimentResults:
        """Return `results` as an `ExperimentResults` record, whatever its form.

        `results` may be a record already (returned as is), the bare dict `run()`
        returns, or None for this experiment's own latest results. A dict is paired
        with this experiment's `config` as its run config, which is what a
        `save_results()` of it would have written.

        Every display surface reads results through here so that `exp.show()`,
        `exp.show(exp.results)` and `exp.show(import_flake(results_path))` all mean
        the same thing.
        """
        if isinstance(results, ExperimentResults):
            return results
        return ExperimentResults(
            experiment_ref=self.source.name if self.source is not None else None,
            run_config=self.config,
            results=self.results if results is None else results,
            desc=self.desc or "",
        )

    def save(
        self,
        path: Optional[Union[str, Path]] = None,
        *,
        label: Optional[str] = None,
        desc: Optional[str] = None,
    ) -> Path:
        """Export this experiment's setup as a flake (see `serialize.export_flake`).

        Args:
            path: Where to write the flake. Defaults to an auto-named file under the
                data root.
            label: Replaces the object-derived descriptor in the auto-generated name.
            desc: Replaces the experiment's freeform description before saving.

        Returns:
            The written path, also recorded as `source`.
        """
        # deferred import: qsnow.helpers.serialize imports this module
        from qsnow.helpers import serialize

        if desc is not None:
            self.desc = desc
        self.source = serialize.export_flake(self, path, label=label)
        return self.source

    def save_results(
        self, path: Optional[Union[str, Path]] = None, *, label: Optional[str] = None
    ) -> Path:
        """Export `self.results` as a results flake that references this experiment.

        The back-link is recorded in `results_refs`. If the setup has been saved, its
        file is re-exported so the on-disk refs stay current.

        Args:
            path: Where to write the flake. Defaults to an auto-named file under the
                data root.
            label: Replaces the object-derived descriptor in the auto-generated name.

        Returns:
            The written path.
        """
        # deferred import: qsnow.helpers.serialize imports this module
        from qsnow.helpers import serialize

        results_path = serialize.export_results(self, path, label=label)
        self.results_refs.append(serialize.flake_ref(results_path, self.source))
        if self.source is not None:
            serialize.export_flake(self, self.source)
        return results_path

    def summary(self) -> Dict[str, object]:
        """Return compact facts describing the experiment, for display surfaces.

        The facts feed visualization headers, HTML exports and reprs.
        """
        return {}

    def show(
        self,
        results: Optional[ResultsLike] = None,
        *,
        extra_styles: Optional[Mapping[str, VisualizationStyle]] = None,
    ):
        """Display an interactive visualization of a run's results.

        This must be called from the experiment in order to expose the underlying
        chip noise model to the visualization module.

        Args:
            results: A persisted `ExperimentResults` record or the dict `run()`
                returns. Defaults to the experiment's own latest results.
            extra_styles: Views (name -> `VisualizationStyle`) added to those the
                subclass bundles by default.

        Raises:
            NotImplementedError: If the subclass has no visualization.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement show().")

    def _default_progress_title(self) -> str:
        return type(self).__name__


def _ordered_results(results: Dict) -> Dict:
    """Return `results` in canonical order: grouped by key type, sorted within each.

    Placements finish in whatever order the sampler returns them, so every record is
    held in this order instead; a live record and its reloaded copy then iterate
    alike. Keys of one type that do not compare with each other are ordered by
    `repr`.

    Returns:
        `results` itself when it is already in canonical order, otherwise a reordered
        copy.
    """
    items = list(results.items())
    try:
        ordered = sorted(items, key=lambda kv: (type(kv[0]).__name__, kv[0]))
    except TypeError:
        ordered = sorted(items, key=lambda kv: (type(kv[0]).__name__, repr(kv[0])))
    if [k for k, _ in ordered] == [k for k, _ in items]:
        return results
    return dict(ordered)


@dataclass(frozen=True)
class ExperimentResults:
    """A persisted experiment run: its results and the experiment that produced them.

    Attributes:
        experiment_ref: The setup flake that produced the run, named as `flake_ref`
            names it, or None if the setup was never saved.
        run_config: The experiment's `config` for the run.
        results: The run's results, held in canonical order (see `_ordered_results`)
            however the record was built.
        desc: The experiment's freeform description.
    """

    experiment_ref: Optional[str]
    run_config: Dict
    results: Dict
    desc: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "results", _ordered_results(self.results))


# What a display surface accepts as "the results": the persisted record, or the
# live dict `Experiment.run()` returns and stores on `Experiment.results`.
ResultsLike = Union[ExperimentResults, Dict]
