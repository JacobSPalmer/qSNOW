"""Physical chips: qubits and couplers on a lattice, their noise, and tile placement."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from math import isclose
from statistics import mean
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd
from numpy.random import SeedSequence

from .grid import Grid
from .lattice import CHECKERBOARD, Lattice
from .models import (
    ChipSpec,
    Coord,
    Coupler,
    CouplerKey,
    CouplerMode,
    NoiseProfile,
    Qubit,
    Tag,
    coupler_key,
)
from .noise import (
    Center,
    LogCenter,
    LogSkewContour,
    NoiseDistribution,
    NormalContour,
    RandomGaussian,
    RandomUniform,
    SkewContour,
    Uniform,
    as_profile,
)
from .tile import LogicalTile

if TYPE_CHECKING:
    from qsnow.visualize import VisualizationStyle

__all__ = [
    "Chip",
    "PlacementRejection",
    "fabricate_chips",
    "noise_stats_frame",
]

# How a coupler's rate is combined from its two endpoints. Shared by
# `derive_coupler_noise` and `has_independent_couplers` so the two can never disagree
# about what "still derived" means.
_COUPLER_DERIVATIONS = {"mean": mean, "max": max, "min": min}


def _rate_stats(profiles: Iterable[NoiseProfile]) -> Dict[str, float]:
    """Mean, median and population standard deviation of the rates in `profiles`."""
    p = np.array([n.p for n in profiles], dtype=float)
    if p.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan")}
    return {
        "mean": float(p.mean()),
        "median": float(np.median(p)),
        "std": float(p.std()),
    }


def _join_coords(coords: List[Coord]) -> str:
    """Coordinates as an error message lists them: `(2, 0), (4, 0)`."""
    return ", ".join(f"({x}, {y})" for x, y in coords)


@dataclass(frozen=True)
class PlacementRejection:
    """Why a tile cannot go at a location, and how the caller should treat that.

    Attributes:
        reason: A message saying why the tile cannot go there.
        fatal: Whether the request is malformed (an off-lattice origin, a tile whose
            qubits would land where the chip has no sites), which a caller should
            never silently swallow. Otherwise the site is occupied or overflowing,
            an ordinary outcome of asking that is reported rather than raised.
    """

    reason: str
    fatal: bool


class Chip(Grid):
    """Physical qubit chip, laid out on a `Lattice`.

    Chip(L, H) creates L x H *unit cells*; how many coordinates that spans depends on
    the lattice. On the default `CHECKERBOARD` a cell is 2 coordinate units wide, so
    Chip(5, 5) spans (0,0)-(9,9) and only positions satisfying x % 2 == y % 2 hold a
    qubit. On `SQUARE` a cell is one coordinate, so Chip(5, 5) spans (0,0)-(4,4) with a
    qubit at every integer position.

    Args:
        length: Width in unit cells.
        height: Height in unit cells.
        noise_map: Initial qubit rates. Couplers follow their endpoints by
            `spec.coupler_mode` unless `coupler_map` sets them.
        coupler_map: Initial coupler rates, keyed by endpoint pair.
        tiles: Tiles to place, keyed by origin, as in `add_tiles`.
        tag: The chip's annotation.
        spec: The record of how the chip's noise was produced; a fresh `ChipSpec` by
            default. It is kept as given, so a caller passing both a spec and rate
            maps is asserting they agree.
        lattice: The site and coupler layout.

    Attributes:
        spec: The noise and coupler distributions, coupler mode and correlation the
            chip's rates came from.
        tiles: The tiles placed on the chip, in placement order.
    """

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def __init__(
        self,
        length: int,
        height: int,
        *,
        noise_map: Optional[Dict[Coord, NoiseProfile]] = None,
        coupler_map: Optional[Dict[CouplerKey, NoiseProfile]] = None,
        tiles: Optional[Dict[Coord, LogicalTile]] = None,
        tag: Optional[Tag] = None,
        spec: Optional[ChipSpec] = None,
        lattice: Lattice = CHECKERBOARD,
    ):
        super().__init__(*lattice.span(length, height), tag=tag, lattice=lattice)
        self.spec: ChipSpec = spec if spec is not None else ChipSpec()
        self._couplers: Dict[CouplerKey, Coupler] = {}
        self._fill_lattice()
        self._fill_couplers()
        self.tiles: List[LogicalTile] = []
        # The quilt this chip is a module of, which then owns every tile placed on it.
        self._quilt: Optional[Chip] = None

        if noise_map:
            self._write_site_rates(noise_map)
            # A whole-landscape assignment, so couplers follow their endpoints unless the
            # caller supplies their own below. Written without clearing the spec's
            # records: a caller passing a spec with rate maps (copy, import) is asserting
            # they agree.
            self._derive_coupler_rates(self.spec.coupler_mode)
        if coupler_map:
            self._write_coupler_rates(coupler_map)
        if tiles:
            self.add_tiles(tiles)

    @classmethod
    def from_tile(cls, tile: LogicalTile):
        """Chip constructor that builds a chip fit to a specific tile."""
        return cls(*tile.unit_dims, tiles={(0, 0): tile}, lattice=tile.lattice)

    def _fill_lattice(self) -> None:
        """Populate every position the lattice puts a qubit on with a default Qubit."""
        for coord in self.lattice.positions(self.length, self.height):
            self._qubits[coord] = Qubit(loc=coord)

    def _fill_couplers(self) -> None:
        """Populate every site pair the lattice couples with a default Coupler."""
        for a, b in self.lattice.edges(self.length, self.height):
            self._couplers[coupler_key(a, b)] = Coupler((a, b))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def noise_map(self) -> Dict[Coord, NoiseProfile]:
        """Each qubit's noise profile, keyed by coordinate."""
        return {coord: q.noise for coord, q in self._qubits.items()}

    @property
    def couplers(self) -> List[Coupler]:
        """All couplers on the chip, as a flat list."""
        return list(self._couplers.values())

    @property
    def coupler_map(self) -> Dict[CouplerKey, NoiseProfile]:
        """Each coupler's noise profile, keyed by endpoint pair."""
        return {ends: c.noise for ends, c in self._couplers.items()}

    def coupler(self, a: Coord, b: Coord) -> Coupler:
        """Return the coupler joining `a` and `b`.

        Raises:
            KeyError: If no coupler joins `a` and `b`.
        """
        try:
            return self._couplers[coupler_key(a, b)]
        except KeyError:
            raise KeyError(
                f"No coupler between {a} and {b}. On the '{self.lattice.name}' lattice "
                f"a coupler joins sites one of {self.lattice.neighbor_offsets} apart."
            ) from None

    def find_coupler(self, a: Coord, b: Coord) -> Optional[Coupler]:
        """`coupler` without the raise, for hot paths that handle a miss themselves."""
        return self._couplers.get(coupler_key(a, b))

    @property
    def has_independent_couplers(self) -> bool:
        """Whether any coupler carries information its two qubits do not.

        False while every coupler still equals the endpoint combination
        `derive_coupler_noise` produced.
        """
        return not all(self._follows_endpoints(c) for c in self.couplers)

    def _follows_endpoints(self, coupler: Coupler) -> bool:
        """Whether `coupler` still has the rate its endpoints give it under its mode."""
        # isclose, not ==, so rates that round-tripped through JSON still match.
        return isclose(coupler.noise.p, self._followed_rate(coupler))

    def _coupler_mode(self, coupler: Coupler) -> CouplerMode:
        """The mode by which `coupler` follows its endpoints."""
        return self.spec.coupler_mode

    def _followed_rate(self, coupler: Coupler) -> float:
        """The rate `coupler` takes from its endpoints under its own mode."""
        return self._endpoint_rate(coupler, self._coupler_mode(coupler))

    @property
    def tile_map(self) -> Dict[Coord, LogicalTile]:
        """Each placed tile, keyed by its origin."""
        return {t.origin: t for t in self.tiles}

    def summary(self) -> Dict[str, object]:
        """Compact facts about the chip, for display surfaces."""
        return {
            "unit_size": self.unit_dims,
            "grid_size": (self.length, self.height),
            "lattice": self.lattice.name,
            "n_qubits": len(self.qubits),
            "n_couplers": len(self.couplers),
            "n_tiles": len(self.tiles),
            # a fresh dict each call, so display surfaces can reshape it freely
            "noise_model": (
                self.spec.noise_model.as_dict() if self.spec.noise_model else None
            ),
            "coupler_model": (
                self.spec.coupler_model.as_dict() if self.spec.coupler_model else None
            ),
            "coupler_correlation": self.spec.coupler_correlation,
            "coupler_mode": self.spec.coupler_mode,
            "independent_couplers": self.has_independent_couplers,
        }

    def noise_stats(self) -> Dict[str, Dict[str, float]]:
        """Mean, median and standard deviation of the qubit and of the coupler rates."""
        return {
            "qubit": _rate_stats(self.noise_map.values()),
            "coupler": _rate_stats(self.coupler_map.values()),
        }

    # ------------------------------------------------------------------
    # Noise manipulation
    # ------------------------------------------------------------------
    def set_noise_map(self, noise_map: Dict[Coord, NoiseProfile] | Dict[Coord, float]):
        """Assign qubit rates directly, overriding whatever they were derived from.

        The chip no longer matches its recorded recipe, so `spec.noise_model` is
        cleared. Couplers that still follow their endpoints are re-derived from the new
        rates; a coupler with a rate of its own, set by hand or generated, keeps it.
        """
        following = [c for c in self.couplers if self._follows_endpoints(c)]
        self._write_site_rates(noise_map)
        for coupler in following:
            coupler.noise.p = self._followed_rate(coupler)
        self._clear_noise_model()

    def _write_site_rates(
        self, noise_map: Dict[Coord, NoiseProfile] | Dict[Coord, float]
    ) -> None:
        for c, n in noise_map.items():
            self.loc(c).noise = as_profile(n)

    def _clear_noise_model(self) -> None:
        self.spec.noise_model = None

    def _write_coupler_rates(
        self, coupler_map: Dict[CouplerKey, NoiseProfile] | Dict[CouplerKey, float]
    ) -> None:
        for ends, n in coupler_map.items():
            self.coupler(*ends).noise = as_profile(n)

    def set_coupler_noise_map(
        self, coupler_map: Dict[CouplerKey, NoiseProfile] | Dict[CouplerKey, float]
    ):
        """Assign coupler rates directly, overriding whatever they were derived from."""
        self._write_coupler_rates(coupler_map)
        self._clear_coupler_model()

    def _clear_coupler_model(self) -> None:
        self.spec.coupler_model = None
        self.spec.coupler_correlation = None

    def derive_coupler_noise(self, mode: CouplerMode = "mean") -> None:
        """Set every coupler's rate as a function of the two qubits it joins.

        Args:
            mode: How the two endpoint rates combine (`mean`, `max` or `min`); recorded
                as `spec.coupler_mode`.
        """
        self._derive_coupler_rates(mode)
        self._clear_coupler_model()  # the derived rates replace any generated ones

    def _derive_coupler_rates(self, mode: CouplerMode) -> None:
        self.spec.coupler_mode = mode
        for c in self.couplers:
            c.noise.p = self._endpoint_rate(c, mode)

    def _endpoint_rate(self, coupler: Coupler, mode: CouplerMode) -> float:
        """The rate `coupler` takes when it follows its two endpoints by `mode`."""
        return _COUPLER_DERIVATIONS[mode]([self.loc(e).noise.p for e in coupler.ends])

    def generate_noise(
        self, dist: NoiseDistribution, seed: Optional[int] = None
    ) -> None:
        """Give every site the landscape `dist` produces and record it as the recipe.

        Couplers are then re-derived from their endpoints, each under its own mode (on a
        quilt, a module's coupler follows its module and a seam the quilt), so a coupler
        rate is never left stale behind the site rates it was derived from. Apply
        `generate_coupler_noise` afterwards for couplers of their own.

        Args:
            dist: The site landscape.
            seed: Used in place of `dist`'s own seed, which is left unchanged, so one
                distribution can be reused with a list of known seeds.
        """
        if seed is not None:
            dist = replace(dist, seed=seed)
        self.set_noise_map(dist.sites(self))
        self.spec.noise_model = dist
        for c in self.couplers:
            c.noise.p = self._followed_rate(c)
        self._clear_coupler_model()

    def generate_coupler_noise(
        self,
        dist: NoiseDistribution,
        *,
        correlation: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Give every coupler the landscape `dist` produces.

        The couplers take `dist`'s marginal; `correlation` decides how closely their
        ordering follows the site landscape the chip currently holds. At 1 a coupler
        ranks exactly as the mean of its two endpoints does (its rate still comes from
        `dist`); at 0 the couplers ignore the sites; values in between blend the two.

        Args:
            dist: The coupler landscape.
            correlation: Correlation, in [0, 1], between each coupler and its
                endpoint mean. Only distributions built on a Gaussian field (the random
                and contour distributions) accept one.
            seed: Used in place of `dist`'s own seed, which is left unchanged, so one
                distribution can be reused with a list of known seeds.

        Raises:
            ValueError: If `dist` cannot be correlated, or `correlation` is outside
                [0, 1].
        """
        if seed is not None:
            dist = replace(dist, seed=seed)

        self._write_coupler_rates(dist.couplers(self, correlation=correlation))
        self._clear_coupler_model()
        self.spec.coupler_model = dist
        self.spec.coupler_correlation = correlation

    # -- Convenience functions for generating various NoiseDistributions --

    def generate_uniform_noise(self, p: float) -> None:
        """Convenience function for `generate_noise(Uniform(p))`."""
        self.generate_noise(Uniform(p))

    def generate_random_noise(
        self, range: Tuple[float, float] = (0.01, 0.05), seed: int | None = None
    ) -> None:
        """Shorthand for `generate_noise(RandomUniform(range, seed=seed))`."""
        self.generate_noise(RandomUniform(tuple(range), seed=seed))

    def generate_gaussian_noise(
        self, mean: float, deviation: float, seed: int | None = None
    ) -> None:
        """Run `generate_noise` with a `RandomGaussian` built from these arguments."""
        self.generate_noise(RandomGaussian(mean, deviation, seed=seed))

    def generate_normal_contour_noise(
        self, mean: float, deviation: float, seed: int | None = None, *, slope: int = 5
    ) -> None:
        """Run `generate_noise` with a `NormalContour` built from these arguments."""
        self.generate_noise(NormalContour(mean, deviation, slope=slope, seed=seed))

    def generate_skewed_contour_noise(
        self,
        location: float,
        deviation: float,
        skew: float,
        seed: int | None = None,
        *,
        center: Center = "mean",
        slope: int = 5,
    ) -> None:
        """Run `generate_noise` with a `SkewContour` built from these arguments."""
        self.generate_noise(
            SkewContour(location, deviation, skew, center, slope=slope, seed=seed)
        )

    def generate_log_skewed_contour_noise(
        self,
        location: float,
        deviation: float,
        skew: float = 0.0,
        seed: int | None = None,
        *,
        center: LogCenter = "median",
        slope: int = 5,
    ) -> None:
        """Run `generate_noise` with a `LogSkewContour` built from these arguments."""
        self.generate_noise(
            LogSkewContour(location, deviation, skew, center, slope=slope, seed=seed)
        )

    # ------------------------------------------------------------------
    # Tile operations
    # ------------------------------------------------------------------
    def add_tile(self, tile: LogicalTile, loc: Optional[Coord] = None) -> bool:
        """Place `tile` on the chip, at `loc` or else where its circuit puts it.

        A tile can only be added where no other tile is: every qubit its footprint would
        cover must be `Status.INACTIVE`. `placement_rejection` holds the full set of
        constraints.

        Args:
            tile: The tile to place.
            loc: The origin to move the tile to. Without one, the tile is placed at its
                own origin, the upper-leftmost coordinate in its circuit.

        Returns:
            Whether the tile was placed. An occupied or overflowing footprint warns and
            places nothing.

        Raises:
            ValueError: If the placement is malformed: the chip is a module of a quilt,
                `loc` is not a lattice site, or the tile's qubits or coupler-priced
                gates do not fit the chip's lattice.
        """
        region_origin = loc if loc else tile.origin
        if not self._validate_tile_placements_with_warnings(tile, region_origin):
            return False
        tile.assign_chip(self, region_origin)
        self.tiles.append(tile)
        return True

    def add_tiles(
        self, tile_map: Dict[Coord, LogicalTile], *, place_valid_subset: bool = False
    ) -> bool:
        """Place several tiles, each at its origin in `tile_map`.

        By default the batch is all or nothing: it is tried first on a copy of the chip,
        so tiles that overlap each other are caught too, and if any tile is rejected
        none is placed.

        Args:
            tile_map: Each tile, keyed by the origin to place it at.
            place_valid_subset: Place every tile that fits and skip the rest.

        Returns:
            Whether every tile was placed.
        """
        if not place_valid_subset:
            trial = self.copy(copy_tiles=True)
            if not all(trial.add_tile(t.copy(), c) for c, t in tile_map.items()):
                return False
        placed = [self.add_tile(t, c) for c, t in tile_map.items()]
        return all(placed)

    def clear_tiles(self) -> None:
        """Remove and clean all tiles currently on the chip."""
        while self.tiles:
            self.pop_tile(len(self.tiles) - 1)

    def pop_tile(self, index: int) -> LogicalTile:
        """Remove the tile at `index` in `tiles` and return it, reset.

        The tile object is not deleted: its qubits are scrubbed, it and the chip are
        detached from each other, and it can be placed again.

        Raises:
            ValueError: If `index` is out of range.
        """
        if not 0 <= index < len(self.tiles):
            raise ValueError(
                f"Index {index} out of range for list of tiles with len {len(self.tiles)}"
            )

        tile = self.tiles.pop(index)
        tile.reset()
        return tile

    def remove_tile(self, tile: LogicalTile) -> LogicalTile:
        """`pop_tile` for a tile held by reference rather than by index.

        Raises:
            ValueError: If `tile` is not placed on this chip.
        """
        for i, placed in enumerate(self.tiles):
            if placed is tile:
                return self.pop_tile(i)
        raise ValueError("Tile is not placed on this chip.")

    def candidate_placements(self, tile: LogicalTile) -> List[Coord]:
        """Every origin on this chip where `tile` could currently be placed."""
        return [
            (i, j)
            for i in range(self.length)
            for j in range(self.height)
            if self.is_valid_tile_placement(tile, (i, j))
        ]

    def is_valid_tile_placement(self, tile: LogicalTile, loc: Coord) -> bool:
        """Whether `tile` could be placed at `loc` right now, with no side effects."""
        return self.placement_rejection(tile, loc) is None

    def placement_rejection(
        self,
        tile: LogicalTile,
        loc: Coord,
        *,
        ignoring: Optional[Tuple[Coord, Coord]] = None,
    ) -> Optional[PlacementRejection]:
        """The first reason `tile` cannot go at `loc`, or None if it can.

        The single home of the placement constraints, in the order they are checked:
        the chip is not a module of a quilt; the origin is a lattice site; every tile
        qubit lands on a lattice site; the chip couples every pair the tile's two-qubit
        gates join, when the tile's ruleset prices gates from their coupler; the
        footprint is unoccupied; the footprint is in bounds; every site of the
        footprint, buffer included, is a qubit of the chip (which a chip with holes,
        such as a quilt, may lack inside its bounds). `is_valid_tile_placement`,
        `add_tile`, and `LogicalTile.shift_by` all decide through here, so a new
        constraint is added once.

        Args:
            tile: The tile to place.
            loc: The origin it would take.
            ignoring: A footprint whose qubits do not count as occupied: the region a
                placed tile currently holds, so that shifting it is not rejected for
                overlapping itself.
        """
        if self._quilt is not None:
            return PlacementRejection(
                "This chip is a module of a QuiltedChip; place the tile on the quilt, "
                "which keeps track of the tiles on all of its modules.",
                fatal=True,
            )

        footprint = self.footprint_for(loc, tile.length, tile.height)
        origin, bound = footprint

        if not self.lattice.is_site(origin):
            nearby = [
                c
                for c in self.lattice.nearest_sites(origin)
                if self._validate_chip_bounds((c, c))
            ]
            return PlacementRejection(
                f"Invalid tile placement for a '{self.lattice.name}' lattice: "
                f"{self.lattice.site_rule}, given loc of ({origin[0]}, {origin[1]})."
                + (
                    f" Nearest valid origins: {_join_coords(nearby)}." if nearby else ""
                ),
                fatal=True,
            )

        # Lattices nest (every checkerboard site is a square site, not the reverse), so
        # this is decided per-coordinate rather than by comparing the two lattices.
        if not self._validate_tile_coords_on_lattice(tile, origin):
            return PlacementRejection(
                f"Tile on a '{tile.lattice.name}' lattice cannot be placed at {origin} on a "
                f"'{self.lattice.name}' chip: some of its qubits would land off-lattice, "
                f"where the chip has no qubit. Chip rule: {self.lattice.site_rule}.",
                fatal=True,
            )

        if self._uncoupled_gate_offsets(tile) and tile.ruleset.uses_source("coupler"):
            return PlacementRejection(
                self._uncoupled_gates_message(tile)
                + " Its ruleset prices gates from their coupler, so it cannot run here.",
                fatal=True,
            )

        if not self._validate_empty_region(footprint, ignoring):
            return PlacementRejection(
                f"Invalid tile placement. Qubits within ({origin} x {bound}) are currently "
                "active.",
                fatal=False,
            )

        if not self._validate_chip_bounds(footprint):
            return PlacementRejection(
                f"Invalid tile placement. Placement at ({origin} x {bound}) overflows chip "
                f"boundaries of ({self.origin} x {self.bound}).",
                fatal=False,
            )

        if not self._footprint_on_qubits(footprint):
            return PlacementRejection(
                f"Invalid tile placement. The footprint ({origin} x {bound}), buffer "
                "included, covers sites where the chip has no qubit, such as a hole "
                "between the modules of a quilt.",
                fatal=False,
            )

        return None

    def _uncoupled_gate_offsets(self, tile: LogicalTile) -> List[Coord]:
        """The steps between gated qubits of `tile` that no chip coupler spans."""
        return sorted(tile.gate_offsets - set(self.lattice.neighbor_offsets))

    def _uncoupled_gates_message(self, tile: LogicalTile) -> str:
        return (
            "Tile has two-qubit gates between qubits "
            f"{_join_coords(self._uncoupled_gate_offsets(tile))} apart, which a "
            f"'{self.lattice.name}' chip does not couple: its couplers join sites "
            f"{_join_coords(self.lattice.neighbor_offsets)} apart."
        )

    def _validate_tile_placements_with_warnings(
        self, tile: LogicalTile, loc: Coord
    ) -> bool:
        """`placement_rejection` as `add_tile` reports it: raise if fatal, else warn.

        A tile whose gates join uncoupled qubits but are priced from the qubits is
        placed, with a warning that its circuit runs gates the chip has no coupler for.
        """
        rejection = self.placement_rejection(tile, loc)
        if rejection is None:
            if self._uncoupled_gate_offsets(tile):
                warn(
                    self._uncoupled_gates_message(tile)
                    + " The tile is placed, priced from its qubits, but its circuit "
                    "does not describe gates this chip can run.",
                    stacklevel=3,
                )
            return True
        if rejection.fatal:
            raise ValueError(rejection.reason)
        warn(rejection.reason, stacklevel=3)
        return False

    def _validate_tile_coords_on_lattice(
        self, tile: LogicalTile, origin: Coord
    ) -> bool:
        """Whether every qubit of `tile` lands on a chip site when moved to `origin`."""
        return all(self.lattice.is_site(c) for c in self._landing_coords(tile, origin))

    @staticmethod
    def _landing_coords(tile: LogicalTile, origin: Coord) -> Iterator[Coord]:
        """Where each circuit qubit of `tile` lands with the tile moved to `origin`."""
        dx, dy = origin[0] - tile.origin[0], origin[1] - tile.origin[1]
        for x, y in tile._c2i:
            yield (x + dx, y + dy)

    def _validate_empty_region(
        self,
        footprint: Tuple[Coord, Coord],
        ignoring: Optional[Tuple[Coord, Coord]] = None,
    ) -> bool:
        """Whether every qubit in the footprint is free, discounting `ignoring`.

        A tile's footprint already includes its buffer, so tiles whose footprints abut
        are separated by that buffer and may be placed in either order.
        """
        origin, bound = footprint
        if ignoring is None:
            return self.is_empty_region(origin, bound)
        return self.is_empty_region_subset(origin, bound, *ignoring)

    def _footprint_on_qubits(self, footprint: Tuple[Coord, Coord]) -> bool:
        """Whether every lattice site in `footprint` holds a qubit of this chip."""
        (ox, oy), (bx, by) = footprint
        return all(
            (ox + x, oy + y) in self._qubits
            for x, y in self.lattice.positions(int(bx - ox) + 1, int(by - oy) + 1)
        )

    def _validate_chip_bounds(self, footprint: Tuple[Coord, Coord]) -> bool:
        origin, bound = footprint
        return (
            self.origin[0] <= origin[0]
            and self.origin[1] <= origin[1]
            and bound[0] <= self.bound[0]
            and bound[1] <= self.bound[1]
        )

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def show(
        self,
        style: Optional[VisualizationStyle] = None,
        *,
        extra_styles: Optional[Mapping[str, VisualizationStyle]] = None,
        interactive: bool = False,
        couplers: Union[bool, str] = "auto",
    ) -> None:
        """Display a visualization of the chip's qubit layout.

        Renders a single static view by default.

        Args:
            style: Render this one style statically instead.
            extra_styles: Further views for the interactive dropdown, by name. Used only
                with `interactive=True` and no `style`.
            interactive: Show a figure with a dropdown to switch between the standard
                views (status / CSS type / noise heatmap, plus couplers where they
                apply).
            couplers: The coupler layer of the default static view. `"auto"` draws it
                only when the couplers carry rates of their own rather than values
                derived from their qubits; True or False force it on or off.
        """
        from qsnow.visualize import (
            default_interactive_styles,
            default_style,
            visualize,
            visualize_interactive,
            with_couplers,
        )

        if extra_styles and (style is not None or not interactive):
            warn(
                "`extra_styles` populates the view dropdown and is only used when "
                "`interactive=True` with no explicit `style`; ignoring it here.",
                stacklevel=2,
            )

        if style is not None:
            visualize(self, style=style, show=True)
        elif not interactive:
            visualize(
                self, style=with_couplers(default_style, self, couplers), show=True
            )
        else:
            styles = default_interactive_styles(self)
            styles.update(extra_styles or {})
            visualize_interactive(self, styles, show=True)

    # ------------------------------------------------------------------
    # Input/ouput
    # ------------------------------------------------------------------

    def copy(self, copy_tiles: bool = False) -> Chip:
        """Return a deep copy of the chip: its rates, tag and spec.

        Args:
            copy_tiles: Place a copy of each of the chip's tiles on the new chip too.
        """
        # deepcopy so the copy never shares mutable tag/spec state with the original:
        # deriving couplers on a copy must not rewrite the original's recorded mode
        new_chip = type(self)(
            *self.unit_dims,
            noise_map=self.noise_map,
            coupler_map=self.coupler_map,
            tag=deepcopy(self.tag),
            spec=deepcopy(self.spec),
            lattice=self.lattice,
        )
        if copy_tiles:
            self._copy_tiles_onto(new_chip)
        return new_chip

    def _copy_tiles_onto(self, other: Chip) -> None:
        """Place a copy of each of this chip's tiles on `other`, at the same origin."""
        for c, t in self.tile_map.items():
            other.add_tile(t.copy(), c)

    def cut(self, start: Coord, length: int, height: int) -> Chip:
        """A new chip copying the `length x height` unit-cell region at `start`.

        Sites and couplers inside the region keep the parent's rates; couplers crossing
        its edge are dropped. Tiles are not carried.

        Args:
            start: The region's origin, a coordinate as for `add_tile`.
            length: The region's width in unit cells.
            height: The region's height in unit cells.

        Raises:
            ValueError: If the region does not start on a site, overflows the chip, or
                covers a hole.
        """
        sub = Chip(length, height, lattice=self.lattice)
        footprint = sub.footprint_for(start, sub.length, sub.height)

        def in_parent(c: Coord) -> Coord:
            return (c[0] + start[0], c[1] + start[1])

        if not (
            self.lattice.is_site(start)
            and self._validate_chip_bounds(footprint)
            and all(in_parent(c) in self._qubits for c in sub.grid)
        ):
            raise ValueError(
                f"Cannot cut a {length}x{height} region at {start} from a "
                f"{self.unit_dims[0]}x{self.unit_dims[1]} '{self.lattice.name}' chip: "
                f"the region must start on a site ({self.lattice.site_rule}), fit "
                f"inside {self.origin}-{self.bound}, and hold no holes."
            )

        return self._rates_into(sub, in_parent)

    def divide(self, length: int, height: int, start: Coord = (0, 0)) -> List[Chip]:
        """Every whole `length x height` unit-cell `cut` that fits, tiling from `start`.

        Pieces are taken row by row, and a named parent names them `<name>_<i>` in that
        order. As with `cut`, the pieces keep the parent's rates and carry no tiles.

        Raises:
            ValueError: If a dimension is not positive, no whole piece fits, or a piece
                would cover a hole.
        """
        if length < 1 or height < 1:
            raise ValueError(
                f"A piece must be at least 1x1 unit cells; given {length}x{height}."
            )
        step_x, step_y = self.lattice.span(length, height)
        # a region starting at x ends at x + step - 1, which must not pass the bound
        xs = range(start[0], int(self.bound[0]) - step_x + 2, step_x)
        ys = range(start[1], int(self.bound[1]) - step_y + 2, step_y)
        pieces = []
        for i, (y, x) in enumerate((y, x) for y in ys for x in xs):
            piece = self.cut((x, y), length, height)
            if self.tag.name:
                piece.tag.name = f"{self.tag.name}_{i}"
            pieces.append(piece)
        if not pieces:
            raise ValueError(
                f"No whole {length}x{height} piece fits on this "
                f"{self.unit_dims[0]}x{self.unit_dims[1]} chip from {start}."
            )
        return pieces

    def transposed(self) -> Chip:
        """A new chip mirrored across its main diagonal, `(x, y) -> (y, x)`.

        Qubit and coupler rates move with their sites. A transpose is a quarter turn
        followed by a mirror flip. As with `cut`, tiles are not carried.
        """

        def flip(c: Coord) -> Coord:
            return (c[1], c[0])

        out = Chip(self.unit_dims[1], self.unit_dims[0], lattice=self.lattice)
        return self._rates_into(out, flip)

    def _rates_into(self, out: Chip, to_self: Callable[[Coord], Coord]) -> Chip:
        """`out` with every site and coupler at the rate of its `to_self` image here."""
        out.set_noise_map({c: self.loc(to_self(c)).noise for c in out.grid})
        out.set_coupler_noise_map(
            {ends: self.coupler(*map(to_self, ends)).noise for ends in out.coupler_map}
        )
        out.spec.coupler_mode = self.spec.coupler_mode
        return out


def fabricate_chips(
    length: int,
    height: int,
    qubit_dist: NoiseDistribution,
    coupler_dist: Optional[NoiseDistribution] = None,
    count: int = 1,
    *,
    coupler_correlation: Optional[float] = None,
    seed: Optional[int] = None,
    name: str = "CHIP",
    lattice: Lattice = CHECKERBOARD,
) -> List[Chip]:
    """`count` independently sampled `length x height` chips, named `<name>_<i>`.

    Args:
        length: Each chip's width in unit cells.
        height: Each chip's height in unit cells.
        qubit_dist: The site landscape each chip draws from.
        coupler_dist: The coupler landscape each chip draws from. Without one, the
            couplers follow their endpoints.
        count: How many chips to make.
        coupler_correlation: How closely the coupler rates track their endpoints, as in
            `Chip.generate_coupler_noise`.
        seed: Seeds the `SeedSequence` that gives each landscape of each chip its own
            seed in turn, so a pool is reproducible for a given `seed`.
        name: The prefix of each chip's name.
        lattice: The chips' lattice.
    """
    seeds = SeedSequence(seed).generate_state(2 * count)
    chips = []
    for i, (qubit_seed, coupler_seed) in enumerate(zip(seeds[::2], seeds[1::2])):
        chip = Chip(length, height, lattice=lattice)
        chip.generate_noise(qubit_dist, seed=int(qubit_seed))
        if coupler_dist is not None:
            chip.generate_coupler_noise(
                coupler_dist, seed=int(coupler_seed), correlation=coupler_correlation
            )
        chip.tag.name = f"{name}_{i}"
        chips.append(chip)
    return chips


def noise_stats_frame(chips: Sequence[Chip]) -> pd.DataFrame:
    """A frame of `Chip.noise_stats`, one row per chip.

    Each row holds the chip's tag name under `name` and each statistic in a
    `<component>_<stat>` column.
    """
    return pd.DataFrame(
        [
            {
                "name": chip.tag.name,
                **{
                    f"{component}_{stat}": value
                    for component, stats in chip.noise_stats().items()
                    for stat, value in stats.items()
                },
            }
            for chip in chips
        ]
    )
