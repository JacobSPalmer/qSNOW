"""Quilted chips, stitched together from smaller chip modules, and module orderings."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from itertools import combinations
from math import ceil
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Tuple, TypeVar

import numpy as np

from .chip import (
    Chip,
    _join_coords,
    _rate_stats,
)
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
from .noise import NoiseDistribution

__all__ = ["QuiltedChip", "rank_at_random", "rank_by_mean_rate"]

T = TypeVar("T")


def _forwarded(name: str) -> property:
    """A property that reads and writes `name` on the instance's `_source`."""
    return property(
        lambda self: getattr(self._source, name),
        lambda self, value: setattr(self._source, name, value),
    )


class _StitchedQubit(Qubit):
    """A module qubit seen from the quilt: own location, the module qubit's state."""

    noise = _forwarded("noise")
    _status = _forwarded("_status")
    _type = _forwarded("_type")

    def __init__(self, loc: Coord, source: Qubit):
        self._source = source
        self._loc = loc


class _StitchedCoupler(Coupler):
    """A module coupler seen from the quilt: own ends, the module coupler's noise."""

    noise = _forwarded("noise")

    def __init__(self, ends: CouplerKey, source: Coupler):
        self._source = source
        self._ends = coupler_key(*ends)


class QuiltedChip(Chip):
    """A chip stitched together from smaller chips ("modules"), used like any `Chip`.

    Modules are expected to abut so that neighbouring modules link directly through
    couplers. Each module keeps its own frame and can still be edited on its own: the
    quilt only holds views of the module qubits and couplers in its frame, and every
    read or write goes through to the module. The state the quilt owns is its seam
    couplers - those joining two modules.

    Recipes run on the quilt itself (`generate_noise`, ...) write through to the module
    rates but are recorded on the quilt's `spec` alone. After editing a module's noise
    directly, `derive_seam_noise` brings the seams back in line with their endpoints.

    Args:
        modules: Each module keyed by its offset. Offsets are coordinates, the same
            units as tile locations, and like a tile origin each must be a lattice
            site. The modules are stitched in place, not copied.
        tag: The quilt's annotation.
        spec: The record of how the quilt's noise was produced; a fresh `ChipSpec` by
            default.

    Raises:
        ValueError: If `modules` is empty, mixes lattices, repeats a chip, holds a chip
            already in a quilt or carrying tiles, or has offsets that are negative,
            off the lattice, or overlapping.
    """

    def __init__(
        self,
        modules: Dict[Coord, Chip],
        *,
        tag: Optional[Tag] = None,
        spec: Optional[ChipSpec] = None,
    ):
        _check_modules(modules)
        self._modules: Dict[Coord, Chip] = dict(modules)
        self._owners: Dict[Coord, Tuple[Chip, Coord]] = {}
        self._seams: Dict[CouplerKey, Coupler] = {}

        lattice = next(iter(modules.values())).lattice
        bounds = [_module_footprint(o, m)[1] for o, m in modules.items()]
        # Rounded up: a module offset to an odd site ends part-way through a unit cell.
        length, height = (
            ceil((max(b[axis] for b in bounds) + 1) / lattice.pitch) for axis in (0, 1)
        )
        super().__init__(length, height, tag=tag, spec=spec, lattice=lattice)
        for module in self._modules.values():
            module._quilt = self
        self.derive_seam_noise(self.spec.coupler_mode)

    @classmethod
    def from_grid(
        cls,
        modules: Sequence[Chip],
        columns: int,
        rows: int,
        *,
        seam_distribution: Optional[NoiseDistribution] = None,
        seam_correlation: Optional[float] = None,
        tag: Optional[Tag] = None,
    ) -> QuiltedChip:
        """Build a `columns x rows` quilt of equal-sized `modules`, laid edge to edge.

        The modules fill the grid in order, each column bottom to top before the next
        column to its right, so the order of `modules` decides which lands where. The
        quilt stitches copies, so one pool of chips can build several quilts (say,
        ranked and in random order) that never share state.

        Args:
            modules: Exactly `columns * rows` chips of one size.
            columns: Modules across.
            rows: Modules down.
            seam_distribution: The distribution the seam rates are drawn from (see
                `generate_seam_noise`). Without one, seams follow their endpoints.
            seam_correlation: How closely drawn seam rates track their endpoints.
            tag: The quilt's tag.

        Returns:
            The stitched quilt.

        Raises:
            ValueError: If the grid is empty, the count does not fill it, or the sizes
                differ.
        """
        if columns < 1 or rows < 1:
            raise ValueError(
                f"A grid needs at least one column and row; given {columns}x{rows}."
            )
        if len(modules) != columns * rows:
            raise ValueError(
                f"A {columns}x{rows} grid holds {columns * rows} modules; "
                f"got {len(modules)}."
            )
        if len({c.unit_dims for c in modules}) > 1:
            raise ValueError(
                "Chiplets in a grid must all be the same size; got "
                f"{sorted({c.unit_dims for c in modules})}."
            )
        step_x, step_y = modules[0].length, modules[0].height
        offsets = [
            (x * step_x, y * step_y) for x in range(columns) for y in range(rows)
        ]
        quilt = cls(dict(zip(offsets, (c.copy() for c in modules))), tag=tag)
        if seam_distribution is not None:
            quilt.generate_seam_noise(seam_distribution, correlation=seam_correlation)
        return quilt

    def _fill_lattice(self) -> None:
        for (dx, dy), module in self._modules.items():
            for (x, y), qubit in module.grid.items():
                coord = (x + dx, y + dy)
                self._qubits[coord] = _StitchedQubit(coord, qubit)
                self._owners[coord] = (module, (x, y))

    def _fill_couplers(self) -> None:
        for a, b in self.lattice.edges(self.length, self.height):
            if a not in self._owners or b not in self._owners:
                continue
            (module_a, local_a), (module_b, local_b) = self._owners[a], self._owners[b]
            key = coupler_key(a, b)
            if module_a is module_b:
                self._couplers[key] = _StitchedCoupler(
                    key, module_a.coupler(local_a, local_b)
                )
            else:
                self._couplers[key] = self._seams[key] = Coupler(key)

    # ------------------------------------------------------------------
    # Modules and seams
    # ------------------------------------------------------------------

    def locate(self, coord: Coord) -> Tuple[Chip, Coord]:
        """The module owning `coord`, and `coord` in that module's frame.

        Raises:
            KeyError: If no module owns `coord`.
        """
        try:
            return self._owners[(coord[0], coord[1])]
        except KeyError:
            raise KeyError(f"No module owns coordinate {coord}.") from None

    @property
    def modules(self) -> List[Chip]:
        """The modules, in the order they were given to the quilt."""
        return list(self._modules.values())

    @property
    def module_map(self) -> Mapping[Coord, Chip]:
        """Each module keyed by its offset; read-only, as the quilt is built from it."""
        return MappingProxyType(self._modules)

    def module_footprints(self) -> Dict[Coord, Tuple[Coord, Coord]]:
        """The `(origin, bound)` each module covers in the quilt, keyed by offset."""
        return {
            offset: _module_footprint(offset, m) for offset, m in self._modules.items()
        }

    @property
    def seam_couplers(self) -> List[Coupler]:
        """The couplers joining sites on two different modules."""
        return list(self._seams.values())

    @property
    def seam_map(self) -> Dict[CouplerKey, NoiseProfile]:
        """Each seam coupler's noise profile, keyed by endpoint pair."""
        return {ends: c.noise for ends, c in self._seams.items()}

    def seam(self, a: Coord, b: Coord) -> Coupler:
        """Return the seam coupler joining `a` and `b`.

        Raises:
            KeyError: If no seam joins `a` and `b`, including when a coupler inside one
                module does.
        """
        key = coupler_key(a, b)
        try:
            return self._seams[key]
        except KeyError:
            if key in self._couplers:
                raise KeyError(
                    f"{a} and {b} are joined by a coupler inside one module, not by a "
                    "seam; use `coupler` for it."
                ) from None
            raise KeyError(
                f"No seam between {a} and {b}. On the '{self.lattice.name}' lattice "
                f"a coupler joins sites one of {self.lattice.neighbor_offsets} apart."
            ) from None

    def noise_stats(self) -> Dict[str, Dict[str, float]]:
        """`Chip.noise_stats`, plus `seam` and `module_coupler` statistics.

        The seams and the couplers inside modules together make up `coupler`.
        """
        stats = super().noise_stats()
        stats["seam"] = _rate_stats(self.seam_map.values())
        stats["module_coupler"] = _rate_stats(
            n for m in self._modules.values() for n in m.coupler_map.values()
        )
        return stats

    def derive_seam_noise(self, mode: CouplerMode = "mean") -> None:
        """Set every seam rate from its two endpoints by `mode` (mean, max, min).

        The mode is recorded as the quilt's `spec.coupler_mode`, which the seams follow;
        the couplers inside each module follow their own module's mode.
        """
        self.spec.coupler_mode = mode
        for c in self.seam_couplers:
            c.noise.p = self._endpoint_rate(c, mode)

    def _coupler_mode(self, coupler: Coupler) -> CouplerMode:
        if coupler.ends in self._seams:
            return self.spec.coupler_mode
        module, _ = self.locate(coupler.ends[0])
        return module.spec.coupler_mode

    def generate_seam_noise(
        self, dist: NoiseDistribution, *, correlation: Optional[float] = None
    ) -> None:
        """Give the seam couplers the rates `dist` produces; other couplers keep theirs.

        Args:
            dist: The coupler landscape, read at the seams only.
            correlation: As in `generate_coupler_noise`.
        """
        rates = dist.couplers(self, correlation=correlation)
        self._write_coupler_rates({k: n for k, n in rates.items() if k in self._seams})

    # ------------------------------------------------------------------
    # Recipes run on the quilt supersede the modules' own
    # ------------------------------------------------------------------

    def _clear_noise_model(self) -> None:
        super()._clear_noise_model()
        for module in self._modules.values():
            module._clear_noise_model()

    def _derive_coupler_rates(self, mode: CouplerMode) -> None:
        super()._derive_coupler_rates(mode)
        for module in self._modules.values():
            module.spec.coupler_mode = mode

    def _clear_coupler_model(self) -> None:
        super()._clear_coupler_model()
        for module in self._modules.values():
            module._clear_coupler_model()

    def transposed(self) -> QuiltedChip:
        """Not supported for a quilt.

        Raises:
            NotImplementedError: Always; transposing a quilt would also have to
                transpose every module and its offset.
        """
        raise NotImplementedError(
            "A QuiltedChip cannot be transposed; transpose its modules and stitch them "
            "at transposed offsets instead."
        )

    # ------------------------------------------------------------------
    # Input/output
    # ------------------------------------------------------------------

    def copy(self, copy_tiles: bool = False) -> QuiltedChip:
        """Return a deep copy of the quilt: every module, the seam rates, tag and spec.

        Args:
            copy_tiles: Place a copy of each of the quilt's tiles on the new quilt too.
        """
        new_quilt = type(self)(
            {offset: p.copy() for offset, p in self._modules.items()},
            tag=deepcopy(self.tag),
            spec=deepcopy(self.spec),
        )
        new_quilt._write_coupler_rates(self.seam_map)
        if copy_tiles:
            self._copy_tiles_onto(new_quilt)
        return new_quilt


# ----------------------------------------------------------------------
# Chiplet ordering
# ----------------------------------------------------------------------


def rank_by_mean_rate(chips: Sequence[Chip]) -> List[Chip]:
    """`chips` from the lowest mean qubit rate to the highest; ties keep their order."""
    return sorted(chips, key=lambda c: c.noise_stats()["qubit"]["mean"])


def rank_at_random(items: Sequence[T], seed: Optional[int] = None) -> List[T]:
    """A copy of `items` in a random order that is reproducible for a given `seed`."""
    order = np.random.default_rng(seed).permutation(len(items))
    return [items[i] for i in order]


def _check_modules(modules: Dict[Coord, Chip]) -> None:
    """Reject module maps the quilt cannot stitch into one consistent frame."""
    if not modules:
        raise ValueError("A QuiltedChip needs at least one module.")
    lattices = {p.lattice.name for p in modules.values()}
    if len(lattices) > 1:
        raise ValueError(f"All modules must share one lattice. Got {sorted(lattices)}.")
    if len({id(p) for p in modules.values()}) < len(modules):
        raise ValueError(
            "Each module must be a distinct Chip; copy a chip to reuse it."
        )
    taken = [o for o, m in modules.items() if m._quilt is not None]
    if taken:
        raise ValueError(
            f"The module at {taken[0]} already belongs to another quilt; stitch a copy "
            "of it (`chip.copy()`) instead."
        )
    if any(ox < 0 or oy < 0 for ox, oy in modules):
        raise ValueError("Module offsets must be non-negative coordinates.")
    lattice = next(iter(modules.values())).lattice
    for offset in modules:
        if not lattice.is_site(offset):
            nearby = [c for c in lattice.nearest_sites(offset) if min(c) >= 0]
            raise ValueError(
                f"Module offset {offset} is not a site of the '{lattice.name}' "
                f"lattice: {lattice.site_rule}. Nearest valid offsets: "
                f"{_join_coords(nearby)}."
            )
    footprints = {o: _module_footprint(o, m) for o, m in modules.items()}
    for (oa, (a0, a1)), (ob, (b0, b1)) in combinations(footprints.items(), 2):
        if a0[0] <= b1[0] and b0[0] <= a1[0] and a0[1] <= b1[1] and b0[1] <= a1[1]:
            raise ValueError(
                f"Modules at {oa} and {ob} overlap; modules may abut but not share "
                "sites."
            )
    if any(p.tiles for p in modules.values()):
        raise ValueError(
            "Modules must be stitched before any tiles are placed; place tiles on the "
            "quilt instead."
        )


def _module_footprint(offset: Coord, module: Chip) -> Tuple[Coord, Coord]:
    """The `(origin, bound)` a module covers in the quilt when placed at `offset`."""
    return Chip.footprint_for(offset, module.length, module.height)
