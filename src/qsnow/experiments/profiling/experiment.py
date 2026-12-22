"""`ProfilingExp`: a tile's logical error rate at every placement on a chip."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import sinter
from stim import Circuit

from qsnow.experiments.experiment import Experiment, ResultsLike
from qsnow.experiments.profiling.runs import (
    ProfileRun,
    ProfileRunSet,
    profile_label,
)
from qsnow.experiments.sampling import DEFAULT_SAMPLING_BATCH_SIZE, ErrorFloorSampler
from qsnow.helpers.paths import PathLike, using_data_dir
from qsnow.interface.chip import Chip, LogicalTile
from qsnow.interface.models import Coord

if TYPE_CHECKING:
    from qsnow.visualize.visualize import VisualizationStyle

__all__ = [
    "ProfilingExp",
]

logger = logging.getLogger(__name__)


@dataclass
class ProfilingExp(Experiment):
    """Sample a tile's logical error rate at every candidate placement on a chip.

    The chip and tile are copied on construction, because `run()` places and moves the
    tile; the caller's objects are left untouched.

    Args:
        chip: The chip to profile.
        tile: The tile swept across the chip.
        profile: The placements (tile origins) to sample. Defaults to every
            `chip.candidate_placements(tile)`.
        results: Results of an earlier run, as `run()` returns them.
    """

    chip: Chip
    tile: LogicalTile
    profile: List[Coord] = field(default_factory=list)
    results: Dict = field(default_factory=dict)

    def __post_init__(self):
        # run() places and moves the tile, so work on copies, never the caller's
        self.tile = self.tile.copy()
        self.chip = self.chip.copy()
        results = self.results  # Experiment.__init__ resets it
        super().__init__()
        self.results = results
        if not self.profile:
            self.profile = self.chip.candidate_placements(self.tile)

    # TODO (qol - low) make this more concise/informative
    def _default_progress_title(self) -> str:
        return f"Profiling - Tile({self.tile.spec.generator_args})"

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def _circuit_for_profile_loc(self, loc: Coord) -> Circuit:
        """The tile's noise-injected circuit at `loc`, moving or placing it there."""
        if self.tile.initialized() and self.tile.chip is self.chip:
            self.tile.shift_to(loc)
        elif not self.chip.add_tile(self.tile, loc):
            # `shift_to` raises on a bad move; a rejected first placement has to as
            # well, or the sweep would sample whatever circuit the tile last held
            raise ValueError(
                f"Profile placement {loc} is not valid on the chip in its current "
                "state, so no circuit can be generated for it."
            )

        return self.tile.circuit

    def _release_tile(self) -> None:
        """Take the sweep tile off the chip so a run leaves the setup as it found it."""
        # membership, not `initialized()`: this runs from a `finally`, and a placement
        # that failed midway must not turn into a second error that hides the first
        if any(placed is self.tile for placed in self.chip.tiles):
            self.chip.remove_tile(self.tile)

    def run(
        self,
        shots: int = 50_000,
        max_errors: Optional[int] = 5_000,
        min_errors: int = 1,
        max_topup_shots: Optional[int] = None,
        decoder: str = "pymatching",  # TODO - move default decoder to global config or experiment specific config file at some point
        batch_size: int = DEFAULT_SAMPLING_BATCH_SIZE,
        max_workers: int = 32,
    ):
        """Sample the logical error rate of every candidate placement.

        The run parameters and each phase's runtime are recorded in `config`.

        Args:
            shots: Shots per placement in the main pass.
            max_errors: Errors at which a placement's main pass stops early; None for
                no limit.
            min_errors: The error floor: a placement that records fewer than this
                many errors within `shots` is resampled until it clears the floor, so
                no placement is reported at exactly 0% LER just because it was
                undersampled. 0 skips that pass.
            max_topup_shots: Shot ceiling of the resampling pass. Defaults to
                `DEFAULT_TOPUP_SHOT_MULTIPLIER` times `shots`.
            decoder: The sinter decoder.
            batch_size: Tasks handed to each `sinter.collect` call.
            max_workers: Most worker processes to start, capped at the CPU count.

        Returns:
            The results, also stored as `results`, keyed by placement; each holds its
            `strong_id`, `shots`, `errors` and `ler`.

        Raises:
            ValueError: If a sampling setting is out of range, or a placement in
                `profile` is not valid on the chip.
            RuntimeError: If called from a `.py` script with no
                `if __name__ == "__main__":` guard.
        """
        sampler = ErrorFloorSampler(
            decoder=decoder,
            shots=shots,
            max_errors=max_errors,
            min_errors=min_errors,
            max_topup_shots=max_topup_shots,
            batch_size=batch_size,
            max_workers=max_workers,
        )
        logger.info(f"{len(self.profile)} valid placements to sample.")

        logger.info(
            f"Beginning run with {sampler.num_workers} workers with max batch size of "
            f"{batch_size} and {shots} shots per sample."
        )

        with self.progress(phases=1 + sampler.phases) as prog:
            t_start = perf_counter()
            try:
                tasks = [
                    sinter.Task(
                        circuit=self._circuit_for_profile_loc(loc),
                        json_metadata={"loc": loc},
                    )
                    for loc in prog.track(self.profile, "Generating circuits")
                ]
            finally:
                # the circuits are captured, so the tile has no business staying on
                # the chip: a save() after the run would otherwise embed it, and a
                # second run() would find its first placement occupied
                self._release_tile()
            t_generation = perf_counter() - t_start

            run = sampler.collect(tasks, prog)

            # sinter round-trips json_metadata through JSON, so 'loc' comes back as a list
            self.results = {
                tuple(s.json_metadata["loc"]): {
                    "strong_id": s.strong_id,
                    "shots": s.shots,
                    "errors": s.errors,
                    "ler": s.errors / s.shots,
                }
                for s in run.stats
            }
            # TODO - the stats is stored in config rn but will need to be moved to it's own subdictionary, which will likely require a migration
            self.config.update(
                **sampler.run_config(),
                stats={
                    "runtime": {
                        "generation": f"{t_generation}",
                        **{k: f"{v}" for k, v in run.timings.items()},
                    }
                },
            )

        return self.results

    @classmethod
    def sweep(
        cls,
        chip: Chip,
        tiles: Sequence[LogicalTile],
        *,
        label: str = "",
        directory: Optional[PathLike] = None,
        save: bool = True,
        **run_kwargs,
    ) -> ProfileRunSet:
        """Profile each of `tiles` across `chip`, one experiment per code distance.

        Each distance's experiment is named `profile_label(label, d, chip)`, and with
        `save` its experiment and results flakes are written under that name, which is
        what `load_profile_runs(label=label)` reads back. A fresh sweep and a reload of
        it are therefore interchangeable.

        Args:
            chip: The chip to profile; each experiment works on its own copy.
            tiles: One tile per code distance; every `spec.distance` must be distinct.
            label: The sweep's name, the prefix of every experiment and flake name.
            directory: Where the flakes are saved. Defaults to the configured data root.
            save: Whether to write each distance's flakes.
            **run_kwargs: Passed to every `run()`.

        Returns:
            The sweep's runs, keyed by distance.

        Raises:
            ValueError: If a tile has no distance, or two tiles share one.
        """
        distances = [tile.spec.distance for tile in tiles]
        if None in distances or len(set(distances)) != len(distances):
            raise ValueError(
                "A sweep keys its runs by code distance, so every tile needs a distinct "
                f"`spec.distance`; got {distances}."
            )

        runs: ProfileRunSet = {}
        t_start = perf_counter()
        with using_data_dir(directory if save else None):
            for tile, d in zip(tiles, distances):
                exp = cls(chip, tile)
                name = profile_label(label, d, exp.chip)
                exp.tag.name = name
                logger.info(f"Profiling distance {d}...")
                exp.run(**run_kwargs)
                if save:
                    logger.info(f"Experiment saved to {exp.save(label=name)}")
                    logger.info(f"Results saved to {exp.save_results(label=name)}")
                runs[d] = ProfileRun(
                    distance=d, experiment=exp, results=exp._results_record()
                )
        logger.info(
            f"Profiled {len(tiles)} distance(s) in {perf_counter() - t_start:.3g}s."
        )
        return runs

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, object]:
        """Summarize the chip, the tile and the number of candidate placements."""
        return {
            "chip": self.chip.summary(),
            "tile": self.tile.summary(),
            "placements": len(self.profile),
        }

    def _footprint_for(self, origin: Coord) -> Tuple[Coord, Coord]:
        return self.chip.footprint_for(origin, self.tile.length, self.tile.height)

    def _average_per_for_candidate_placements(self) -> Dict[Coord, float]:
        from statistics import mean

        return {
            o: mean(
                [
                    q.noise.p
                    for q in self.chip.select_rect(
                        *o, *self._footprint_for(o)[1]
                    ).values()
                ]
            )
            for o in self.profile
        }

    def _bounds_for_candidate_placements(self) -> Dict[Coord, Coord]:
        return {o: self._footprint_for(o)[1] for o in self.profile}

    def _interactive_styles(
        self, results: Optional[ResultsLike] = None
    ) -> Dict[str, VisualizationStyle]:
        """The view bundle for `show`: chip-level views plus LER/placement results."""
        from qsnow.visualize.visualize import (
            custom_heatmap_style,
            noise_heatmap_style,
            packing_profile_style,
        )

        ler_map = {
            k: v["ler"] for k, v in self._results_record(results).results.items()
        }
        bounds_map = self._bounds_for_candidate_placements()
        avg_per_map = self._average_per_for_candidate_placements()
        base_map = {k: f"{k} → {bounds_map[k]}" for k in self.profile}
        profile = {
            loc: {
                "base": base_map[loc],
                "ler": ler_map.get(loc),
                "bound": bounds_map[loc],
            }
            for loc in self.profile
        }

        return {
            "PER": noise_heatmap_style(
                self.chip, desc="Heatmap of each qubit's physical error rate (PER)."
            ),
            "Candidate Placements": packing_profile_style(
                self.chip,
                profile,
                desc="Placements, or sites, where tiles could be validly placed, anchored by the tile's origin (upper-leftmost qubit).",
            ),
            "Avg. PER": custom_heatmap_style(
                self.chip,
                avg_per_map,
                "Avg. PER",
                additional_hovertext={"base": base_map, "LER": ler_map},
                desc="Average physical error rate across the tile footprint for each candidate site.",
            ),
            "LER": custom_heatmap_style(
                self.chip,
                ler_map,
                "LER",
                additional_hovertext={"base": base_map, "Avg. PER": avg_per_map},
                desc="Sampled logical error rate (LER) if the tile's origin were placed at each candidate site.",
            ),
        }

    def show(
        self,
        results: Optional[ResultsLike] = None,
        *,
        extra_styles: Optional[Mapping[str, VisualizationStyle]] = None,
    ):
        """Show the PER, candidate-placement, average-PER and LER views of a run."""
        from qsnow.visualize.interactive import visualize_interactive

        styles = self._interactive_styles(results)
        styles.update(extra_styles or {})
        visualize_interactive(
            self.chip,
            styles,
            active="LER",
            title=self.tag.name or type(self).__name__,
            subtitle=f"chip: {self.chip.unit_dims[0]} x {self.chip.unit_dims[1]} · tile: {self.tile.spec.distance} {self.tile.tag.name} · {len(self.profile)} placements",
            show=True,
        )
