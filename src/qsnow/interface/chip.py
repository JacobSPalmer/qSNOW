from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from math import isclose
from statistics import mean
from typing import Dict, List, Optional, Tuple, Union
from warnings import warn

from qsnow.visualize import (
    VisualizationStyle,
    default_interactive_styles,
    default_style,
    visualize,
    visualize_interactive,
    with_couplers,
)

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

# How a coupler's rate is combined from its two endpoints. Shared by
# `derive_coupler_noise` and `has_independent_couplers` so the two can never disagree
# about what "still derived" means.
_COUPLER_DERIVATIONS = {"mean": mean, "max": max, "min": min}


def _join_coords(coords: List[Coord]) -> str:
    """Coordinates as an error message lists them: `(2, 0), (4, 0)`."""
    return ", ".join(f"({x}, {y})" for x, y in coords)


@dataclass(frozen=True)
class PlacementRejection:
    """
    Why a tile cannot go at a location, and how the caller should treat that.

    `fatal` marks a malformed request (an off-lattice origin, a tile whose qubits
    would land where the chip has no sites) that a caller should never silently
    swallow; the alternative is an occupied or overflowing site, which is an ordinary
    outcome of asking and is reported rather than raised.
    """

    reason: str
    fatal: bool


class Chip(Grid):
    """
    Physical qubit chip, laid out on a `Lattice`.

    Chip(L, H) creates L x H *unit cells*; how many coordinates that spans depends on
    the lattice. On the default `CHECKERBOARD` a cell is 2 coordinate units wide, so
    Chip(5, 5) spans (0,0)-(9,9) and only positions satisfying x % 2 == y % 2 hold a
    qubit. On `SQUARE` a cell is one coordinate, so Chip(5, 5) spans (0,0)-(4,4) with a
    qubit at every integer position.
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

        if noise_map:
            self.set_noise_map(noise_map)
            # A whole-landscape assignment, so couplers follow their endpoints unless the
            # caller supplies their own below. Derived without clearing the spec's coupler
            # record: a caller passing a spec and a coupler map together (copy, import)
            # is asserting they agree.
            self._derive_coupler_rates(self.spec.coupler_mode)
        if coupler_map:
            self._write_coupler_rates(coupler_map)
        if tiles:
            self.add_tiles(tiles)

    @classmethod
    def from_tile(cls, tile: LogicalTile):
        "Chip constructor that builds a chip fit to a specific tile"
        l, h = tile.unit_dims
        return cls(l, h, noise_map=None, tiles={(0, 0): tile}, lattice=tile.lattice)

    def _fill_lattice(self) -> None:
        """Populate every position the lattice puts a qubit on with a default Qubit."""
        for coord in self.lattice.positions(self.length, self.height):
            self._qubits[coord] = Qubit(loc=coord)

    def _fill_couplers(self) -> None:
        """Populate every adjacent site pair the lattice couples with a default Coupler."""
        for a, b in self.lattice.edges(self.length, self.height):
            self._couplers[coupler_key(a, b)] = Coupler((a, b))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def noise_map(self) -> Dict[Coord, NoiseProfile]:
        """Returns a map of coords to noise profile of qubit as a dict."""
        return {coord: q.noise for coord, q in self._qubits.items()}

    @property
    def couplers(self) -> List[Coupler]:
        """Return all couplers on the chip as a flat list."""
        return list(self._couplers.values())

    @property
    def coupler_map(self) -> Dict[CouplerKey, NoiseProfile]:
        """Returns a map of endpoint pairs to the coupler's noise profile as a dict."""
        return {ends: c.noise for ends, c in self._couplers.items()}

    def coupler(self, a: Coord, b: Coord) -> Coupler:
        """Return the coupler joining `a` and `b`, raising KeyError if they are unlinked."""
        try:
            return self._couplers[coupler_key(a, b)]
        except KeyError:
            raise KeyError(
                f"No coupler between {a} and {b}. On the '{self.lattice.name}' lattice "
                f"a coupler joins sites one of {self.lattice.neighbor_offsets} apart."
            ) from None

    def find_coupler(self, a: Coord, b: Coord) -> Optional[Coupler]:
        """`coupler` without the raise - for hot paths that decide what to do on a miss."""
        return self._couplers.get(coupler_key(a, b))

    @property
    def has_independent_couplers(self) -> bool:
        """
        Whether any coupler carries information its two qubits do not.

        False while every coupler still equals the endpoint combination
        `derive_coupler_noise` produced.
        """
        combine = _COUPLER_DERIVATIONS[self.spec.coupler_mode]
        # isclose, not ==, so a chip whose rates round-tripped through JSON is not
        # misreported as independent over a final-digit difference.
        return any(
            not isclose(c.noise.p, combine([self.loc(e).noise.p for e in c.ends]))
            for c in self.couplers
        )

    @property
    def tile_map(self) -> Dict[Coord, LogicalTile]:
        """Returns a map of chip's logical tile by the respective tile origin as dict."""
        return {t.origin: t for t in self.tiles}

    def summary(self) -> Dict[str, object]:
        """Compact facts describing the chip, for display surfaces
        (visualization headers, HTML exports, reprs)."""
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

    # ------------------------------------------------------------------
    # Noise manipulation
    # ------------------------------------------------------------------
    def set_noise_map(self, noise_map: Dict[Coord, NoiseProfile] | Dict[Coord, float]):
        """Assign qubit rates directly, overriding whatever they were derived from."""
        for c, n in noise_map.items():
            self.loc(c).noise = as_profile(n)

    def _write_coupler_rates(
        self, coupler_map: Dict[CouplerKey, NoiseProfile] | Dict[CouplerKey, float]
    ) -> None:
        for ends, n in coupler_map.items():
            self.coupler(*ends).noise = as_profile(n)

    def set_coupler_noise_map(
        self, coupler_map: Dict[CouplerKey, NoiseProfile] | Dict[CouplerKey, float]
    ):
        """
        Assign coupler rates directly, overriding whatever they were derived from.
        """
        self._write_coupler_rates(coupler_map)
        self._clear_coupler_model()

    def _clear_coupler_model(self) -> None:
        self.spec.coupler_model = None
        self.spec.coupler_correlation = None

    def derive_coupler_noise(self, mode: CouplerMode = "mean") -> None:
        """
        Set every coupler's rate as a function of the two qubits it joins.

        The options for mode determine how the coupler is set according to it's two endpoint qubits
        with available options `mean`, `max`, `min`.
        """
        self._derive_coupler_rates(mode)
        self._clear_coupler_model()  # the derived rates replace any generated ones

    def _derive_coupler_rates(self, mode: CouplerMode) -> None:
        combine = _COUPLER_DERIVATIONS[mode]
        self.spec.coupler_mode = mode
        for c in self.couplers:
            c.noise.p = combine([self.loc(e).noise.p for e in c.ends])

    def generate_noise(self, dist: NoiseDistribution, seed: Optional[int] = None) -> None:
        """
        Give every site the landscape `dist` produces, and record `dist` as the recipe.

        Couplers are then re-derived from their endpoints with the chip's current mode,
        so a coupler rate is never left stale behind the site rates it was derived from.
        Apply `generate_coupler_noise` afterwards for couplers of their own.

        If `seed` is given, it is used in place of the distribution's own, which is left
        unchanged. This is useful for reusing NoiseDistributions while maintaining a set of
        known/hard-coded seeds.
        """
        if seed is not None:
            dist = replace(dist, seed=seed)
        self.set_noise_map(dist.sites(self))
        self.spec.noise_model = dist
        self.derive_coupler_noise(self.spec.coupler_mode)

    def generate_coupler_noise(
        self, dist: NoiseDistribution, *, correlation: Optional[float] = None,
        seed: Optional[int] = None) -> None:
        """
        Give every coupler the landscape `dist` produces, optionally cross-correlated
        with the site landscape the chip currently holds.

        The correlation value is akin to a sort of "blending" between the distribution for the
        couplers and the qubits. `correlation=1` means that the couplers error rate is exactly
        the mean of it's endpoints. A `correlation=01 means that the couplers error rates are
        entirely independent of the qubit endpoints. Values inbetween blend the coupler distribuiton
        provided here with the existing qubit values.

        If `seed` is given, it is used in place of the distribution's own, which is left
        unchanged. This is useful for reusing NoiseDistributions while maintaining a set of
        known/hard-coded seeds.
        """
        if seed is not None:
            dist = replace(dist, seed=seed)

        self._write_coupler_rates(dist.couplers(self, correlation=correlation))
        self.spec.coupler_model = dist
        self.spec.coupler_correlation = correlation

    # -- Convenience functions for generating various NoiseDistributions --

    def generate_uniform_noise(self, p: float) -> None:
        """Convenience function for `generate_noise(Uniform(p))`."""
        self.generate_noise(Uniform(p))

    def generate_random_noise(
        self, range: Tuple[float, float] = (0.01, 0.05), seed: int | None = None
    ) -> None:
        """Convenience function for `generate_noise(RandomUniform(range, seed=seed))`."""
        self.generate_noise(RandomUniform(tuple(range), seed=seed))

    def generate_gaussian_noise(
        self, mean: float, deviation: float, seed: int | None = None
    ) -> None:
        """Convenience function for `generate_noise(RandomGaussian(mean, deviation, seed=seed))`."""
        self.generate_noise(RandomGaussian(mean, deviation, seed=seed))

    def generate_normal_contour_noise(
        self, mean: float, deviation: float, seed: int | None = None, *, slope: int = 5
    ) -> None:
        """Convenience function for `generate_noise(NormalContour(mean, deviation, slope=slope, seed=seed))`."""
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
        """Convenience function for `generate_noise(SkewContour(location, deviation, skew, center, slope=slope, seed=seed))`."""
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
        """Convenience function for `generate_noise(LogSkewContour(location, deviation, skew, center, slope=slope, seed=seed))`. """
        self.generate_noise(
            LogSkewContour(location, deviation, skew, center, slope=slope, seed=seed)
        )

    # ------------------------------------------------------------------
    # Tile operations
    # ------------------------------------------------------------------
    def add_tile(self, tile: LogicalTile, loc: Optional[Coord] = None) -> bool:
        """
        Add a `LogicalTile` to the chip. Returns `True` if tile was placed on chip successfully.

        A tile can only be added if the space the tile would occupy on the chip is not already occupied by another tile.
        A space is free if and only if ALL qubits within the would-be tile placement are designated as `Status.INACTIVE`.

        If the `loc` parameter is not specified, the tile will attempt to be placed according to the origin and bound of the tile (i.e., the upperleftmost coordinate in the Stim circuits).
        If the `loc` parameter is specified, the tile will attempt to be shifted to be placed a the specified origin and cooresponding bound in respect to the now modified origin.
        """
        # without a `loc`, try and exactly place tile using tile's origin (defaults to (0,0))
        region_origin = loc if loc else tile.origin

        if not self._validate_tile_placements_with_warnings(tile, region_origin):
            return False

        # tile placement is valid and now modify the tile accordingly and add it to the chip
        tile.assign_chip(self, region_origin)
        self.tiles.append(tile)
        return True

    def add_tiles(
        self, tile_map: Dict[Coord, LogicalTile], *, place_valid_subset=False
    ) -> None:
        """
        Add multiple `LogicalTiles` per the provided `Coord` -> `LogicalTile` map provided.
        If `place_valid_subset` is `True`, any tile in the map with a valid loc will be placed regardless of if the other tiles validity.
        """

        if not place_valid_subset and any(
            not self._validate_tile_placements_with_warnings(t, c)
            for c, t in tile_map.items()
        ):
            return

        for c, t in tile_map.items():
            self.add_tile(t, c)

    def clear_tiles(self) -> None:
        """
        Remove and clean all tiles currently on the chip.
        """
        while self.tiles:
            self.pop_tile(len(self.tiles) - 1)

    def pop_tile(self, index: int) -> LogicalTile:
        """
        Pop and clean the tile at specified index in `Chip.tiles` list.

        Important to note, this does not delete the tile object but instead scrubs the qubits
        within the tile, removes the chip from the tile (and vice versa), and returns the clean tile.
        """
        if not index < len(self.tiles):
            raise ValueError(
                f"Index {index} out of range for list of tiles with len {len(self.tiles)}"
            )

        tile = self.tiles.pop(index)
        tile.reset()
        return tile

    def remove_tile(self, tile: LogicalTile) -> LogicalTile:
        """
        `pop_tile` for a tile held by reference rather than by index: take `tile` off
        the chip, scrub its qubits, and return it clean.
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
        """
        The first reason `tile` cannot go at `loc`, or None if it can.

        The single home of the placement constraints, in the order they are checked:
        the origin is a lattice site; every tile qubit lands on a chip site; the
        footprint plus its keep-out margin is unoccupied; the footprint is in bounds.
        `is_valid_tile_placement`, `add_tile`, and `LogicalTile.shift_by` all decide
        through here, so a new constraint is added once.

        `ignoring` is a footprint whose qubits do not count as occupied - the region a
        placed tile currently holds, so that shifting it is not rejected for
        overlapping itself.
        """
        footprint = self.footprint_for(loc, tile.length, tile.height)
        origin, bound = footprint

        if not self._validate_lattice_origin(origin):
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

        return None

    def _validate_tile_placements_with_warnings(
        self, tile: LogicalTile, loc: Coord
    ) -> bool:
        """`placement_rejection` as `add_tile` reports it: raise if fatal, else warn."""
        rejection = self.placement_rejection(tile, loc)
        if rejection is None:
            return True
        if rejection.fatal:
            raise ValueError(rejection.reason)
        warn(rejection.reason, stacklevel=3)
        return False

    def _validate_lattice_origin(self, origin: Coord) -> bool:
        return self.lattice.is_site(origin)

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

    def _keepout(self, footprint: Tuple[Coord, Coord]) -> Tuple[Coord, Coord]:
        """The region a footprint reserves: itself plus a `+x`/`+y` margin.

        The margin is the half-cell a footprint shares with the next lattice site.
        It is also what keeps two tiles from being placed flush against each other,
        which is why it is preserved rather than dropped - existing chips (and the
        multi-tile flakes that re-place their tiles on import) were built under it.
        """
        origin, bound = footprint
        margin = self.lattice.keepout_margin
        return origin, (bound[0] + margin, bound[1] + margin)

    def _validate_empty_region(
        self,
        footprint: Tuple[Coord, Coord],
        ignoring: Optional[Tuple[Coord, Coord]] = None,
    ) -> bool:
        """Whether the footprint's keep-out region is free, discounting `ignoring`."""
        origin, bound = self._keepout(footprint)
        if ignoring is None:
            return self.is_empty_region(origin, bound)
        return self.is_empty_region_subset(origin, bound, *ignoring)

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
        """
        Display a visualization of the chip's qubit layout.

        Renders a single static view by default. With `interactive=True`, shows a figure
        with a dropdown to switch between the standard views (status / CSS type / noise
        heatmap, plus couplers where they apply), extended by any `extra_styles`
        (name -> style). Passing `style` renders that one style statically instead.

        `couplers` controls the edge layer: "auto" (default) draws it only when the
        couplers carry rates of their own rather than values derived from their qubits;
        True or False force it on or off.
        """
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
        """
        Returns a deepcopy of the chip with all parameters.

        Optionally, the tiles placed on the chips can be deep copied as well.
        """
        # deepcopy so the copy never shares mutable tag/spec state with the original:
        # deriving couplers on a copy must not rewrite the original's recorded mode
        new_chip = Chip(
            *self.unit_dims,
            noise_map=self.noise_map,
            coupler_map=self.coupler_map,
            tag=deepcopy(self.tag),
            spec=deepcopy(self.spec),
            lattice=self.lattice,
        )
        if copy_tiles:
            new_chip.add_tiles({c: t.copy() for c, t in self.tile_map.items()})
        return new_chip

    def cut(self, start: Coord, length: int, height: int) -> Chip:
        """
        A new chip copying the `length x height` unit-cell region whose origin is `start`.

        `start` is a coordinate, as for `add_tile`. Sites and couplers inside the region
        keep the parent's rates; couplers crossing its edge are dropped. Tiles are not
        carried.
        """
        sub = Chip(length, height, lattice=self.lattice)
        footprint = sub.footprint_for(start, sub.length, sub.height)
        if not (
            self._validate_lattice_origin(start)
            and self._validate_chip_bounds(footprint)
        ):
            raise ValueError(
                f"Cannot cut a {length}x{height} region at {start} from a "
                f"{self.unit_dims[0]}x{self.unit_dims[1]} '{self.lattice.name}' chip: "
                f"the region must start on a site ({self.lattice.site_rule}) and fit "
                f"inside {self.origin}-{self.bound}."
            )

        def in_parent(c: Coord) -> Coord:
            return (c[0] + start[0], c[1] + start[1])

        sub.set_noise_map({c: self.loc(in_parent(c)).noise for c in sub.grid})
        sub.set_coupler_noise_map(
            {
                ends: self.coupler(*map(in_parent, ends)).noise
                for ends in sub.coupler_map
            }
        )
        sub.spec.coupler_mode = self.spec.coupler_mode
        return sub

    def transposed(self) -> Chip:
        """
        A new chip flipped over its main diagonal: `(x, y) -> (y, x)`, carrying with it the qubit and
        coupler rates. This is essentially the equivalent of turning a chip over, and rotating it by 180 degrees. 

        Like with cut, tiles are not carried over.
        """
        def flip(c: Coord) -> Coord:
            return (c[1], c[0])

        out = Chip(self.unit_dims[1], self.unit_dims[0], lattice=self.lattice)
        out.set_noise_map({flip(c): n for c, n in self.noise_map.items()})
        out.set_coupler_noise_map(
            {(flip(a), flip(b)): n for (a, b), n in self.coupler_map.items()}
        )
        out.spec.coupler_mode = self.spec.coupler_mode
        return out
