from dataclasses import replace
from statistics import mean, stdev

import pytest
import stim
from scipy import stats

from qsnow.interface.chip import Chip, LogicalTile, fabricate_chips, noise_stats_frame
from qsnow.interface.codes.rsc import SCTile
from qsnow.interface.lattice import SQUARE
from qsnow.interface.models import NoiseProfile, Status
from qsnow.interface.noise import RandomGaussian, SkewContour, p_bounds


class TestSquareLatticeChip:
    """A dense integer lattice: Chip(L, H) spans L x H coordinates, all occupied."""

    def test_dimensions_are_not_doubled(self, square_chip: Chip):
        assert (square_chip.length, square_chip.height) == (5, 5)
        assert square_chip.unit_dims == (5, 5)

    def test_every_integer_coordinate_holds_a_qubit(self, square_chip: Chip):
        assert len(square_chip.qubits) == 25
        assert set(square_chip.grid) == {(x, y) for x in range(5) for y in range(5)}

    def test_summary_reports_the_lattice(self, square_chip: Chip):
        assert square_chip.summary()["lattice"] == "square"
        assert square_chip.summary()["n_qubits"] == 25

    def test_copy_preserves_the_lattice(self, square_chip: Chip):
        # ProfilingExp copies its chip, so losing the lattice here would
        # silently turn a square-lattice experiment into a checkerboard one
        copied = square_chip.copy()

        assert copied.lattice == SQUARE
        assert len(copied.qubits) == 25

    def test_accepts_a_mixed_parity_origin(self, square_chip: Chip, dense_circuit):
        tile = LogicalTile(dense_circuit, lattice=SQUARE)

        assert square_chip.add_tile(tile, (1, 0))

    def test_single_coordinate_shift_is_legal(self, square_chip: Chip, dense_circuit):
        tile = LogicalTile(dense_circuit, lattice=SQUARE)
        assert square_chip.add_tile(tile, (0, 0))

        tile.shift_by(1, 0)

        assert tile.origin == (1, 0)


class TestCrossLatticePlacement:
    """Lattices nest - every checkerboard site is a square site, not the reverse - but a
    tile also needs a coupler for every pair of qubits its two-qubit gates join."""

    def test_checkerboard_tile_without_two_qubit_gates_places_on_a_square_chip(self):
        tile = LogicalTile(
            stim.Circuit("QUBIT_COORDS(0, 0) 0\nQUBIT_COORDS(1, 1) 1\nM 0 1")
        )

        assert Chip(10, 10, lattice=SQUARE).add_tile(tile, (0, 0))

    def test_coupler_priced_diagonal_gates_are_rejected_on_a_square_chip(self):
        chip = Chip(10, 10, lattice=SQUARE)

        with pytest.raises(ValueError, match=r"\(-?1, -?1\).*'square'.*coupler"):
            chip.add_tile(SCTile(3), (0, 0))

    def test_qubit_priced_diagonal_gates_place_with_a_warning(self, logical_tile):
        """A tile priced from its qubits never reads a coupler, so it may be placed,
        but the user is told its gates do not match the chip's couplers."""
        chip = Chip(10, 10, lattice=SQUARE)

        with pytest.warns(UserWarning, match="does not couple"):
            assert chip.add_tile(logical_tile, (0, 0))

    def test_dense_tile_is_rejected_on_a_checkerboard_chip(
        self, chip: Chip, dense_circuit
    ):
        tile = LogicalTile(dense_circuit, lattice=SQUARE)

        with pytest.raises(ValueError, match="off-lattice"):
            chip.add_tile(tile, (0, 0))

    def test_rejection_message_names_both_lattices(self, chip: Chip, dense_circuit):
        tile = LogicalTile(dense_circuit, lattice=SQUARE)

        with pytest.raises(ValueError, match=r"'square'.*'checkerboard'"):
            chip.add_tile(tile, (0, 0))


class TestChipConstruction:
    def test_dimensions_are_doubled_for_checkerboard(self, chip: Chip):
        assert chip.length == 10
        assert chip.height == 10

    def test_only_checkerboard_positions_are_populated(self, chip: Chip):
        for x, y in chip.grid.keys():
            assert x % 2 == y % 2

    def test_all_qubits_start_inactive(self, chip: Chip):
        assert all(q.status == Status.INACTIVE for q in chip.qubits)

    def test_construct_chip_from_tile(self, logical_tile: LogicalTile):
        chip = Chip.from_tile(logical_tile)
        assert chip.length == logical_tile.length
        assert chip.height == logical_tile.height
        assert chip.origin == logical_tile.origin == (0, 0)


class TestChipClassProperties:
    def test_get_noise_map(self, chip: Chip):
        for q in chip.qubits:
            if q.loc[0] % 2:
                q.noise.p = 0.05

        assert all(n.p == 0.05 for c, n in chip.noise_map.items() if c[0] % 2)
        assert all(n.p == 0.0 for c, n in chip.noise_map.items() if not c[0] % 2)

    def test_get_tile_map(self, logical_tile: LogicalTile):
        chip = Chip(11, 11)

        tile1 = logical_tile.copy()
        tile2 = logical_tile.copy()
        chip.add_tile(tile1, (0, 0))
        chip.add_tile(tile2, (8, 8))

        map = chip.tile_map
        assert map.get((0, 0)) == tile1
        assert map.get((8, 8)) == tile2

    def test_set_noise_map(self, chip: Chip):
        chip.generate_random_noise()

        chip2 = Chip(chip.length // 2, chip.height // 2)
        chip2.set_noise_map(chip.noise_map)

        assert all(
            n1.p == n2.p
            for n1, n2 in zip(chip.noise_map.values(), chip2.noise_map.values())
        )


class TestNoiseGeneration:
    def test_random_noise_values_land_within_range(self, chip: Chip):
        low, high = 0.01, 0.05
        chip.generate_random_noise((low, high), seed=1)
        # regression: `round()` with no ndigits rounded every sampled p to the
        # nearest int (0), collapsing all noise values to 0.0
        assert all(low <= q.noise.p for q in chip.qubits)
        assert any(q.noise.p != 0.0 for q in chip.qubits)

    def test_random_noise_upper_bound_is_the_range_end(self, lg_chip: Chip):
        # regression: `range[1]` was passed as scipy's `scale` (the width), so
        # (low, high) actually sampled [low, low + high]
        low, high = 0.01, 0.02
        lg_chip.generate_random_noise((low, high), seed=1)
        assert all(low <= q.noise.p <= high for q in lg_chip.qubits)
        assert max(q.noise.p for q in lg_chip.qubits) > (low + high) / 2

    def test_random_noise_values_vary_across_qubits(self, chip: Chip):
        chip.generate_random_noise((0.01, 0.05), seed=1)
        assert len({q.noise.p for q in chip.qubits}) > 1

    def test_gaussian_noise_values_are_nonzero(self, chip: Chip):
        chip.generate_gaussian_noise(mean=0.01, deviation=0.005, seed=1)
        assert any(q.noise.p != 0.0 for q in chip.qubits)

    def test_skewed_contour_shares_the_normal_contour_landscape(self, lg_chip: Chip):
        # Same seed and slope must give the same peaks and valleys: only the marginal
        # distribution differs, so the rank order of qubits is identical.
        lg_chip.generate_normal_contour_noise(0.01, 0.003, seed=3)
        gaussian = [q.noise.p for q in lg_chip.qubits]
        lg_chip.generate_skewed_contour_noise(0.01, 0.003, 1.5, seed=3)
        skewed = [q.noise.p for q in lg_chip.qubits]
        assert stats.spearmanr(gaussian, skewed).statistic == pytest.approx(1.0)

    def test_seed_override_leaves_the_shared_distribution_alone(self):
        dist = SkewContour(0.01, 0.003, 1.5, seed=3)
        a, b = Chip(3, 3), Chip(3, 3)
        a.generate_noise(dist, seed=1)
        b.generate_noise(dist, seed=2)
        assert dist.seed == 3
        assert (a.spec.noise_model.seed, b.spec.noise_model.seed) == (1, 2)

    def test_seed_override_honours_zero(self, chip: Chip):
        chip.generate_noise(SkewContour(0.01, 0.003, 1.5, seed=3), seed=0)
        assert chip.spec.noise_model.seed == 0

    def test_seed_override_matches_a_reseeded_distribution(self, chip: Chip):
        dist = SkewContour(0.01, 0.003, 1.5, seed=3)
        chip.generate_noise(dist, seed=5)
        overridden = chip.noise_map
        chip.generate_noise(replace(dist, seed=5))
        assert chip.noise_map == overridden


class TestCouplerNoiseGeneration:
    """Chip-level behaviour of `generate_coupler_noise`; the distribution semantics
    (correlation, marginals, baselines) live in tests/interface/noise/."""

    @pytest.fixture
    def landscape(self) -> Chip:
        c = Chip(6, 6)
        c.generate_noise(SkewContour(0.01, 0.003, 1.5, seed=3))
        return c

    def test_assigns_every_coupler_within_bounds(self, landscape: Chip):
        landscape.generate_coupler_noise(
            SkewContour(0.05, 0.01, 1.0, seed=4), correlation=0.5
        )
        lo, hi = p_bounds()
        assert all(lo <= c.noise.p <= hi for c in landscape.couplers)
        assert landscape.has_independent_couplers

    def test_records_the_distribution_and_its_correlation(self, landscape: Chip):
        dist = SkewContour(0.05, 0.01, 1.0, seed=4)
        landscape.generate_coupler_noise(dist, correlation=0.6)
        assert landscape.spec.coupler_model == dist
        assert landscape.spec.coupler_correlation == 0.6
        summary = landscape.summary()
        assert summary["coupler_model"]["name"] == "skewed contour"
        assert summary["coupler_correlation"] == 0.6

    def test_a_site_generator_afterwards_re_derives_and_drops_the_record(
        self, landscape: Chip
    ):
        landscape.generate_coupler_noise(
            SkewContour(0.05, 0.01, 1.0, seed=4), correlation=0.5
        )
        landscape.generate_noise(RandomGaussian(0.01, 0.002, seed=1))
        assert landscape.spec.coupler_model is None
        assert landscape.spec.coupler_correlation is None
        assert not landscape.has_independent_couplers

    def test_a_hand_override_drops_the_record(self, landscape: Chip):
        landscape.generate_coupler_noise(
            SkewContour(0.05, 0.01, 1.0, seed=4), correlation=0.5
        )
        landscape.set_coupler_noise_map({landscape.couplers[0].ends: 0.2})
        assert landscape.spec.coupler_model is None

    def test_copy_keeps_the_record(self, landscape: Chip):
        landscape.generate_coupler_noise(
            SkewContour(0.05, 0.01, 1.0, seed=4), correlation=0.5
        )
        clone = landscape.copy()
        assert clone.spec.coupler_model == landscape.spec.coupler_model
        assert clone.spec.coupler_correlation == 0.5

    def test_setters_copy_whole_profiles(self, chip: Chip):
        # regression guard for the granular-profile future: a profile handed to the chip
        # is copied as a profile, not rebuilt from its `p`
        source = NoiseProfile(0.02)
        chip.set_noise_map({(0, 0): source})
        assert chip.loc((0, 0)).noise == source and chip.loc((0, 0)).noise is not source

    def test_seed_override_leaves_the_distribution_alone(self, landscape: Chip):
        dist = SkewContour(0.05, 0.01, 1.0, seed=4)
        landscape.generate_coupler_noise(dist, correlation=0.5, seed=0)
        assert dist.seed == 4
        assert landscape.spec.coupler_model.seed == 0


class TestTileClassProperties:
    def test_chip_origin_and_bound(self, chip: Chip, logical_tile: LogicalTile):
        chip.add_tile(logical_tile, (2, 2))
        assert logical_tile.origin == (2, 2)
        assert logical_tile.circuit_origin == (2, 2)

        chip.tiles[0].shift_to((0, 0))
        assert logical_tile.origin == (0, 0)
        assert logical_tile.circuit_origin == (0, 0)


class TestAddTiles:
    @pytest.mark.filterwarnings("ignore")
    def test_a_batch_whose_tiles_overlap_each_other_places_none(self, lg_chip):
        first, second = SCTile(3), SCTile(3)
        assert lg_chip.add_tiles({(0, 0): first, (2, 2): second}) is False
        assert lg_chip.tiles == []
        assert not first.initialized() and not second.initialized()

    def test_a_batch_that_fits_places_every_tile(self, lg_chip):
        assert lg_chip.add_tiles({(0, 0): SCTile(3), (10, 10): SCTile(3)}) is True
        assert len(lg_chip.tiles) == 2

    @pytest.mark.filterwarnings("ignore")
    def test_place_valid_subset_places_what_fits(self, lg_chip):
        batch = {(0, 0): SCTile(3), (2, 2): SCTile(3)}
        assert lg_chip.add_tiles(batch, place_valid_subset=True) is False
        assert len(lg_chip.tiles) == 1

    @pytest.mark.filterwarnings("ignore")
    def test_a_batch_overlapping_a_placed_tile_places_none(self, lg_chip):
        lg_chip.add_tile(SCTile(3), (0, 0))
        assert lg_chip.add_tiles({(0, 0): SCTile(3), (12, 0): SCTile(3)}) is False
        assert len(lg_chip.tiles) == 1


class TestChipTilePlacement:
    def test_add_tile_at_default_origin_succeeds(
        self, chip: Chip, logical_tile: LogicalTile
    ):
        assert chip.add_tile(logical_tile) is True
        assert logical_tile in chip.tiles

    def test_add_tile_activates_underlying_qubits(
        self, chip: Chip, logical_tile: LogicalTile
    ):
        chip.add_tile(logical_tile)
        assert any(q.status != Status.INACTIVE for q in chip.qubits)

    def test_add_tile_rejects_overlapping_placement(
        self, chip: Chip, logical_tile: LogicalTile, surface_code_circuit
    ):
        chip.add_tile(logical_tile)
        overlapping_tile = LogicalTile(surface_code_circuit)

        with pytest.warns(UserWarning):
            result = chip.add_tile(overlapping_tile, loc=(0, 0))

        assert result is False

    def test_add_tile_rejects_off_checkerboard_loc(
        self, chip: Chip, logical_tile: LogicalTile
    ):
        with pytest.raises(ValueError):
            chip.add_tile(logical_tile, loc=(1, 0))

    def test_add_tile_rejects_out_of_bounds_loc(
        self, chip: Chip, logical_tile: LogicalTile
    ):
        with pytest.warns(UserWarning):
            chip.add_tile(logical_tile, loc=(10, 10))

    def test_shift_tiles_across_chip(self, logical_tile: LogicalTile):
        chip = Chip(10, 10)
        assert chip.add_tile(logical_tile)

        logical_tile.shift_by(3, 3)
        assert chip.tiles[0].origin == (3, 3)

        logical_tile.shift_by(2, 0)
        assert chip.tiles[0].origin == (5, 3)

        logical_tile.shift_by(0, -2)
        assert chip.tiles[0].origin == (5, 1)

        logical_tile.shift_by(-5, -1)
        assert chip.tiles[0].origin == (0, 0)

    @pytest.mark.parametrize(
        "first, second",
        [((0, 0), (8, 0)), ((8, 0), (0, 0)), ((0, 0), (0, 8)), ((0, 8), (0, 0))],
    )
    def test_abutting_tiles_place_in_either_order(
        self, lg_chip: Chip, logical_tile: LogicalTile, first, second
    ):
        """A footprint includes its tile's buffer, so abutting footprints don't clash."""
        assert lg_chip.add_tile(logical_tile.copy(), first)
        assert lg_chip.add_tile(logical_tile.copy(), second)

    def test_placement_validity_does_not_depend_on_order(
        self, lg_chip: Chip, logical_tile: LogicalTile
    ):
        """Whether two tiles fit together is a property of the pair, not of the order
        they were placed in, so a multi-tile chip can be rebuilt in any order."""
        here = (6, 6)
        others = [
            loc
            for loc in lg_chip.lattice.positions(lg_chip.length, lg_chip.height)
            if lg_chip.is_valid_tile_placement(logical_tile, loc)
        ]

        for there in others:
            lg_chip.clear_tiles()
            lg_chip.add_tile(logical_tile.copy(), here)
            forward = lg_chip.is_valid_tile_placement(logical_tile, there)
            lg_chip.clear_tiles()
            lg_chip.add_tile(logical_tile.copy(), there)
            backward = lg_chip.is_valid_tile_placement(logical_tile, here)

            assert forward == backward, there

    def test_shift_into_an_abutting_tile_is_rejected(
        self, lg_chip: Chip, logical_tile: LogicalTile
    ):
        mover = logical_tile.copy()
        lg_chip.add_tile(mover, (0, 0))
        lg_chip.add_tile(logical_tile.copy(), (8, 0))

        with pytest.raises(ValueError):
            mover.shift_by(1, 1)

    def test_removing_tiles_from_chip(self, lg_chip: Chip, logical_tile: LogicalTile):
        tile1, tile2, tile3 = (logical_tile.copy() for i in range(3))

        lg_chip.add_tile(tile1, (0, 0))
        lg_chip.add_tile(tile2, (8, 0))
        lg_chip.add_tile(tile3, (12, 8))

        t2_region = lg_chip.select_rect(*tile2.origin, *tile2.bound)
        assert all(q.is_active() for q in t2_region.values())
        assert tile2 == lg_chip.pop_tile(1)
        assert all(not q.is_active() for q in t2_region.values())

    def test_pop_tile_rejects_a_negative_index(
        self, lg_chip: Chip, logical_tile: LogicalTile
    ):
        lg_chip.add_tile(logical_tile, (0, 0))
        with pytest.raises(ValueError, match="out of range"):
            lg_chip.pop_tile(-1)
        assert lg_chip.tiles == [logical_tile]

    def test_remove_tile_takes_that_tile_off_by_identity(
        self, lg_chip: Chip, logical_tile: LogicalTile
    ):
        first, second = logical_tile.copy(), logical_tile.copy()
        lg_chip.add_tile(first, (0, 0))
        lg_chip.add_tile(second, (10, 10))

        assert lg_chip.remove_tile(second) is second
        assert lg_chip.tiles == [first]
        assert not second.initialized()
        with pytest.raises(ValueError):
            lg_chip.remove_tile(second)

    def test_clear_tiles_removes_every_tile(
        self, lg_chip: Chip, logical_tile: LogicalTile
    ):
        # regression: popping by index while enumerating skipped every other tile
        for loc in [(0, 0), (8, 0), (12, 8)]:
            lg_chip.add_tile(logical_tile.copy(), loc)

        lg_chip.clear_tiles()

        assert lg_chip.tiles == []
        assert all(not q.is_active() for q in lg_chip.qubits)


class TestChipSpec:
    def test_generators_record_a_typed_noise_model(self, chip: Chip):
        chip.generate_gaussian_noise(mean=0.01, deviation=0.002, seed=7)

        assert chip.spec.noise_model == RandomGaussian(
            mean=0.01, deviation=0.002, seed=7
        )
        assert chip.summary()["noise_model"] == {
            "name": "gaussian",
            "mean": 0.01,
            "deviation": 0.002,
            "seed": 7,
        }

    def test_skewed_contour_records_its_shape_parameters(self, chip: Chip):
        chip.generate_skewed_contour_noise(0.01, 0.003, 1.5, seed=3, center="median")

        assert chip.spec.noise_model == SkewContour(0.01, 0.003, 1.5, "median", seed=3)
        assert chip.summary()["noise_model"] == {
            "name": "skewed contour",
            "location": 0.01,
            "deviation": 0.003,
            "skew": 1.5,
            "center": "median",
            "slope": 5,
            "seed": 3,
        }
        assert chip.summary()["noise_model"]["name"] == "skewed contour"

    def test_tool_state_stays_out_of_tag_metadata(self, chip: Chip):
        chip.generate_gaussian_noise(mean=0.01, deviation=0.002, seed=7)
        chip.derive_coupler_noise("max")

        assert chip.tag.metadata == {}

    def test_copy_does_not_share_tag_or_spec(self, chip: Chip):
        # regression: copies shared the original's Tag, so deriving couplers on a
        # copy rewrote the original's recorded mode
        chip.generate_uniform_noise(0.01)
        clone = chip.copy()

        clone.derive_coupler_noise("max")
        clone.tag.metadata["note"] = "only on the clone"

        assert chip.spec.coupler_mode == "mean"
        assert clone.spec.coupler_mode == "max"
        assert "note" not in chip.tag.metadata
        assert clone.spec.noise_model == chip.spec.noise_model


class TestPlacementRejection:
    def test_valid_placement_has_no_rejection(self, chip: Chip, logical_tile):
        assert chip.placement_rejection(logical_tile, (0, 0)) is None

    def test_off_lattice_origin_is_fatal(self, chip: Chip, logical_tile):
        rejection = chip.placement_rejection(logical_tile, (1, 0))
        assert rejection is not None and rejection.fatal

    def test_off_lattice_rejection_suggests_in_bounds_origins(
        self, chip: Chip, logical_tile
    ):
        rejection = chip.placement_rejection(logical_tile, (1, 0))
        assert rejection is not None
        assert rejection.reason.endswith(
            "Nearest valid origins: (0, 0), (1, 1), (2, 0)."
        )

    def test_occupied_site_is_not_fatal(self, chip: Chip, logical_tile):
        chip.add_tile(logical_tile, (0, 0))
        rejection = chip.placement_rejection(logical_tile.copy(), (0, 0))
        assert rejection is not None and not rejection.fatal

    def test_overflow_is_not_fatal(self, chip: Chip, logical_tile):
        rejection = chip.placement_rejection(logical_tile, (10, 10))
        assert rejection is not None and not rejection.fatal

    def test_is_valid_agrees_with_rejection(self, chip: Chip, logical_tile):
        chip.add_tile(logical_tile.copy(), (0, 0))
        for loc in [(0, 0), (1, 0), (2, 2), (6, 0), (10, 10)]:
            assert chip.is_valid_tile_placement(logical_tile, loc) == (
                chip.placement_rejection(logical_tile, loc) is None
            )

    def test_ignoring_discounts_a_tiles_own_footprint(self, chip: Chip, logical_tile):
        chip.add_tile(logical_tile, (0, 0))
        own = (logical_tile.origin, logical_tile.bound)

        assert chip.placement_rejection(logical_tile, (2, 2)) is not None
        assert chip.placement_rejection(logical_tile, (2, 2), ignoring=own) is None


class TestChipSummary:
    def test_summary_facts(self, chip: Chip):
        summary = chip.summary()
        assert summary["unit_size"] == (5, 5)
        assert summary["grid_size"] == (10, 10)
        assert summary["n_qubits"] == 50
        assert summary["n_tiles"] == 0
        assert summary["noise_model"] is None

    def test_summary_tracks_tiles_and_noise(self, chip: Chip, logical_tile):
        chip.add_tile(logical_tile, (0, 0))
        chip.generate_gaussian_noise(0.01, 0.005, seed=7)
        summary = chip.summary()
        assert summary["n_tiles"] == 1
        assert summary["noise_model"]["name"] == "gaussian"


class TestChipCouplers:
    def test_couplers_are_built_from_the_lattice(self, chip: Chip):
        # Chip(5,5) on the checkerboard spans 10x10 coords -> a 9x9 grid of diagonal links
        assert len(chip.couplers) == 81

    def test_square_lattice_couples_cardinal_neighbours(self, square_chip: Chip):
        assert len(square_chip.couplers) == 40
        assert square_chip.coupler((0, 0), (0, 1)) is not None

    def test_coupler_lookup_is_order_independent(self, chip: Chip):
        assert chip.coupler((0, 0), (1, 1)) is chip.coupler((1, 1), (0, 0))

    def test_coupler_raises_for_an_unlinked_pair(self, chip: Chip):
        with pytest.raises(KeyError, match="No coupler between"):
            chip.coupler((0, 0), (2, 2))

    def test_find_coupler_returns_none_instead_of_raising(self, chip: Chip):
        assert chip.find_coupler((0, 0), (2, 2)) is None
        assert chip.find_coupler((0, 0), (1, 1)) is not None

    def test_every_coupler_joins_two_real_qubits(self, chip: Chip):
        for coupler in chip.couplers:
            assert all(e in chip.grid for e in coupler.ends)


class TestCouplerNoise:
    def test_generators_derive_couplers_from_their_endpoints(self, chip: Chip):
        chip.generate_uniform_noise(0.01)

        assert all(c.noise.p == 0.01 for c in chip.couplers)

    def test_derived_mean_reproduces_the_endpoint_average(self, chip: Chip):
        chip.generate_random_noise()

        assert all(
            c.noise.p == pytest.approx(mean([chip.loc(e).noise.p for e in c.ends]))
            for c in chip.couplers
        )

    @pytest.mark.parametrize(
        "mode, expected", [("mean", 0.03), ("max", 0.05), ("min", 0.01)]
    )
    def test_derive_modes_combine_the_endpoints(self, chip: Chip, mode, expected):
        chip.loc((0, 0)).noise.p = 0.01
        chip.loc((1, 1)).noise.p = 0.05

        chip.derive_coupler_noise(mode)

        assert chip.coupler((0, 0), (1, 1)).noise.p == pytest.approx(expected)

    def test_derive_records_the_model_in_metadata(self, chip: Chip):
        chip.derive_coupler_noise("max")

        assert chip.spec.coupler_mode == "max"

    def test_set_coupler_noise_map_accepts_floats_and_profiles(self, chip: Chip):
        chip.set_coupler_noise_map({((0, 0), (1, 1)): 0.2})
        chip.set_coupler_noise_map({((2, 2), (3, 3)): NoiseProfile(0.3)})

        assert chip.coupler((0, 0), (1, 1)).noise.p == 0.2
        assert chip.coupler((2, 2), (3, 3)).noise.p == 0.3

    def test_set_noise_map_leaves_coupler_overrides_alone(self, chip: Chip):
        """A targeted qubit edit must not silently discard a hand-set coupler rate;
        `derive_coupler_noise()` is the explicit way to re-derive."""
        chip.generate_uniform_noise(0.01)
        chip.coupler((0, 0), (1, 1)).noise.p = 0.2

        chip.set_noise_map({(0, 0): 0.05})

        assert chip.coupler((0, 0), (1, 1)).noise.p == 0.2

    def test_set_noise_map_rederives_couplers_that_follow_their_endpoints(self, chip):
        """On a new chip every coupler follows its endpoints, so hand-set site rates
        must reach the couplers, or coupler-priced gates would run noise-free."""
        chip.set_noise_map({c: 0.002 for c in chip.grid})

        assert all(c.noise.p == pytest.approx(0.002) for c in chip.couplers)

    def test_set_noise_map_keeps_a_generated_coupler_landscape(self, chip: Chip):
        chip.generate_coupler_noise(RandomGaussian(0.02, 0.004, seed=2))
        before = [c.noise.p for c in chip.couplers]

        chip.set_noise_map({c: 0.002 for c in chip.grid})

        assert [c.noise.p for c in chip.couplers] == before

    def test_set_noise_map_clears_the_recorded_recipe(self, chip: Chip):
        """A hand-edited landscape no longer matches its recipe, so a saved chip must
        not claim it."""
        chip.generate_gaussian_noise(0.01, 0.002, seed=7)
        chip.set_noise_map({(0, 0): 0.05})
        assert chip.spec.noise_model is None

    def test_copy_keeps_the_recorded_recipe(self, chip: Chip):
        chip.generate_gaussian_noise(0.01, 0.002, seed=7)
        assert chip.copy().spec.noise_model == chip.spec.noise_model

    def test_copy_preserves_couplers(self, chip: Chip):
        chip.generate_uniform_noise(0.01)
        chip.coupler((0, 0), (1, 1)).noise.p = 0.2

        clone = chip.copy()

        assert {e: n.p for e, n in clone.coupler_map.items()} == {
            e: n.p for e, n in chip.coupler_map.items()
        }

    def test_copy_couplers_are_independent_objects(self, chip: Chip):
        chip.generate_uniform_noise(0.01)
        clone = chip.copy()

        clone.coupler((0, 0), (1, 1)).noise.p = 0.5

        assert chip.coupler((0, 0), (1, 1)).noise.p == 0.01


class TestIndependentCouplerDetection:
    def test_generators_leave_couplers_derived(self, chip: Chip):
        chip.generate_gaussian_noise(0.01, 0.002)

        assert chip.has_independent_couplers is False

    def test_a_fresh_chip_has_no_independent_couplers(self, chip: Chip):
        assert chip.has_independent_couplers is False

    def test_a_direct_write_makes_a_coupler_independent(self, chip: Chip):
        chip.generate_uniform_noise(0.01)
        chip.coupler((0, 0), (1, 1)).noise.p = 0.2

        assert chip.has_independent_couplers is True

    def test_set_coupler_noise_map_makes_couplers_independent(self, chip: Chip):
        chip.generate_uniform_noise(0.01)
        chip.set_coupler_noise_map({((0, 0), (1, 1)): 0.2})

        assert chip.has_independent_couplers is True

    def test_regenerating_noise_keeps_the_derivation_mode(self, chip: Chip):
        # regression: generators re-derived with the default `mean`, silently
        # discarding a `max`/`min` choice recorded on the chip
        chip.generate_uniform_noise(0.01)
        chip.derive_coupler_noise("max")

        chip.generate_gaussian_noise(0.01, 0.002, seed=1)

        assert chip.spec.coupler_mode == "max"
        assert all(
            c.noise.p == max(chip.loc(e).noise.p for e in c.ends) for c in chip.couplers
        )
        assert chip.has_independent_couplers is False

    def test_re_deriving_clears_independence(self, chip: Chip):
        chip.generate_uniform_noise(0.01)
        chip.coupler((0, 0), (1, 1)).noise.p = 0.2

        chip.derive_coupler_noise()

        assert chip.has_independent_couplers is False

    def test_detection_respects_the_recorded_derivation_mode(self, chip: Chip):
        """A chip derived with `max` is not 'independent' just because its rates differ
        from the mean."""
        chip.loc((0, 0)).noise.p = 0.01
        chip.loc((1, 1)).noise.p = 0.05
        chip.derive_coupler_noise("max")

        assert chip.has_independent_couplers is False

    def test_summary_reports_couplers(self, chip: Chip):
        summary = chip.summary()

        assert summary["n_couplers"] == 81
        assert summary["independent_couplers"] is False


class TestChipCut:
    @pytest.fixture
    def landscape(self) -> Chip:
        c = Chip(5, 5)
        c.generate_noise(RandomGaussian(0.01, 0.002, seed=1))
        c.generate_coupler_noise(RandomGaussian(0.02, 0.004, seed=2), correlation=0.0)
        return c

    def test_has_the_requested_unit_dims(self, landscape: Chip):
        assert landscape.cut((2, 2), 2, 3).unit_dims == (2, 3)

    def test_sites_keep_the_parent_rates(self, landscape: Chip):
        sub = landscape.cut((2, 2), 2, 2)
        assert all(
            sub.loc((x, y)).noise.p == landscape.loc((x + 2, y + 2)).noise.p
            for x, y in sub.grid
        )

    def test_independent_couplers_keep_the_parent_rates(self, landscape: Chip):
        sub = landscape.cut((2, 2), 2, 2)
        shifted = [[(x + 2, y + 2) for x, y in ends] for ends in sub.coupler_map]
        assert [c.noise.p for c in sub.couplers] == [
            landscape.coupler(*ends).noise.p for ends in shifted
        ]
        assert sub.has_independent_couplers

    def test_square_lattice_cuts_at_any_offset(self):
        parent = Chip(4, 4, lattice=SQUARE)
        parent.generate_noise(RandomGaussian(0.01, 0.002, seed=1))
        sub = parent.cut((1, 2), 2, 2)
        assert sub.lattice == SQUARE
        assert sub.loc((0, 0)).noise.p == parent.loc((1, 2)).noise.p

    def test_editing_the_cut_leaves_the_parent_alone(self, landscape: Chip):
        before = landscape.loc((2, 2)).noise.p
        landscape.cut((2, 2), 2, 2).loc((0, 0)).noise.p = 0.3
        assert landscape.loc((2, 2)).noise.p == before

    @pytest.mark.parametrize(
        "start, length, height",
        [((8, 8), 2, 2), ((0, 0), 6, 1), ((1, 0), 2, 2)],
        ids=["overruns-edge", "larger-than-chip", "off-lattice-start"],
    )
    def test_rejects_regions_outside_the_chip(
        self, landscape: Chip, start, length, height
    ):
        with pytest.raises(ValueError, match="Cannot cut"):
            landscape.cut(start, length, height)


class TestChipDivide:
    @pytest.fixture
    def landscape(self) -> Chip:
        c = Chip(10, 6)
        c.tag.name = "CHIP_0"
        c.generate_noise(RandomGaussian(0.01, 0.002, seed=1))
        c.generate_coupler_noise(RandomGaussian(0.02, 0.004, seed=2), correlation=0.0)
        return c

    def test_cuts_as_many_whole_regions_as_fit(self, landscape: Chip):
        assert len(landscape.divide(5, 3)) == 4
        assert len(landscape.divide(3, 3)) == 6

    def test_each_piece_is_the_cut_at_its_origin(self, landscape: Chip):
        pieces = landscape.divide(5, 3)
        origins = [(0, 0), (10, 0), (0, 6), (10, 6)]

        for piece, origin in zip(pieces, origins):
            cut = landscape.cut(origin, 5, 3)
            assert piece.unit_dims == (5, 3)
            assert {c: n.p for c, n in piece.noise_map.items()} == {
                c: n.p for c, n in cut.noise_map.items()
            }

    def test_pieces_are_named_after_the_parent_row_by_row(self, landscape: Chip):
        names = [p.tag.name for p in landscape.divide(5, 3)]

        assert names == ["CHIP_0_0", "CHIP_0_1", "CHIP_0_2", "CHIP_0_3"]

    def test_an_unnamed_parent_gives_unnamed_pieces(self):
        assert all(not p.tag.name for p in Chip(4, 4).divide(2, 2))

    def test_a_start_offset_shrinks_the_grid_of_pieces(self, landscape: Chip):
        assert len(landscape.divide(5, 3, start=(2, 0))) == 2

    def test_works_on_the_square_lattice(self):
        assert len(Chip(4, 4, lattice=SQUARE).divide(2, 2)) == 4

    @pytest.mark.parametrize("length, height", [(0, 2), (2, -1)])
    def test_rejects_a_piece_with_no_area(self, landscape: Chip, length, height):
        with pytest.raises(ValueError, match="at least 1x1"):
            landscape.divide(length, height)

    def test_rejects_a_piece_larger_than_the_chip(self, landscape: Chip):
        with pytest.raises(ValueError, match="No whole 11x3 piece"):
            landscape.divide(11, 3)


class TestChipTransposed:
    @pytest.fixture
    def landscape(self) -> Chip:
        c = Chip(4, 3)
        c.generate_noise(RandomGaussian(0.01, 0.002, seed=1))
        c.generate_coupler_noise(RandomGaussian(0.02, 0.004, seed=2), correlation=0.0)
        return c

    def test_swaps_the_dimensions(self, landscape: Chip):
        assert landscape.transposed().unit_dims == (3, 4)

    def test_rates_move_with_their_sites(self, landscape: Chip):
        out = landscape.transposed()
        assert all(
            out.loc((y, x)).noise.p == n.p for (x, y), n in landscape.noise_map.items()
        )
        assert all(
            out.coupler((a[1], a[0]), (b[1], b[0])).noise.p == n.p
            for (a, b), n in landscape.coupler_map.items()
        )

    def test_twice_is_the_original(self, landscape: Chip):
        twice = landscape.transposed().transposed()
        assert {c: n.p for c, n in twice.noise_map.items()} == {
            c: n.p for c, n in landscape.noise_map.items()
        }

    def test_tiles_are_not_carried(self):
        chip = Chip(4, 5)
        assert chip.add_tile(SCTile(3), (0, 0))
        assert chip.transposed().tiles == []


class TestFabricateChips:
    def _fab(self, **kwargs):
        args = dict(count=3, seed=7)
        args.update(kwargs)
        return fabricate_chips(
            4, 3, RandomGaussian(0.01, 0.002), RandomGaussian(0.02, 0.004), **args
        )

    def test_count_chips_of_the_requested_size(self):
        chips = self._fab()

        assert len(chips) == 3
        assert all(c.unit_dims == (4, 3) for c in chips)

    def test_the_same_seed_fabricates_the_same_pool(self):
        first, second = self._fab(), self._fab()

        for a, b in zip(first, second):
            assert {k: n.p for k, n in a.noise_map.items()} == {
                k: n.p for k, n in b.noise_map.items()
            }
            assert {k: n.p for k, n in a.coupler_map.items()} == {
                k: n.p for k, n in b.coupler_map.items()
            }

    def test_chips_in_a_pool_differ(self):
        a, b, _ = self._fab()

        assert [n.p for n in a.noise_map.values()] != [
            n.p for n in b.noise_map.values()
        ]

    def test_couplers_carry_their_own_landscape(self):
        assert all(c.has_independent_couplers for c in self._fab())

    def test_chips_are_named_by_serial(self):
        assert [c.tag.name for c in self._fab(name="NH")] == ["NH_0", "NH_1", "NH_2"]

    def test_coupler_correlation_is_recorded(self):
        assert self._fab(coupler_correlation=0.2)[0].spec.coupler_correlation == 0.2

    def test_without_a_coupler_distribution_couplers_follow_their_endpoints(self):
        chips = fabricate_chips(4, 3, RandomGaussian(0.01, 0.002), count=2, seed=7)
        assert not any(c.has_independent_couplers for c in chips)
        assert [n.p for n in chips[0].noise_map.values()] == [
            n.p for n in self._fab()[0].noise_map.values()
        ]


class TestNoiseStats:
    def test_mean_median_and_spread_of_qubit_and_coupler_rates(self):
        c = Chip(2, 2, lattice=SQUARE)
        c.set_noise_map({k: p for k, p in zip(c.grid, [0.01, 0.02, 0.03, 0.06])})

        stats = c.noise_stats()

        assert set(stats) == {"qubit", "coupler"}
        assert stats["qubit"]["mean"] == pytest.approx(0.03)
        assert stats["qubit"]["median"] == pytest.approx(0.025)
        assert stats["qubit"]["std"] == pytest.approx(
            stdev([0.01, 0.02, 0.03, 0.06]) * (3 / 4) ** 0.5
        )
        assert stats["coupler"]["mean"] == pytest.approx(
            mean(n.p for n in c.coupler_map.values())
        )


class TestNoiseStatsFrame:
    def test_one_row_per_chip_named_by_tag(self):
        chips = [Chip(2, 2), Chip(2, 2)]
        chips[0].tag.name = "a"
        chips[0].generate_uniform_noise(0.01)
        chips[1].generate_uniform_noise(0.02)

        frame = noise_stats_frame(chips)

        assert frame["name"].iloc[0] == "a"
        assert frame["name"].isna().iloc[1]
        assert list(frame["qubit_mean"]) == pytest.approx([0.01, 0.02])
        assert {"coupler_median", "qubit_std"} <= set(frame.columns)
