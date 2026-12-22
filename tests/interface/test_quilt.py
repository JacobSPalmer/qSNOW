import pytest

from qsnow.interface.chip import Chip
from qsnow.interface.codes.rsc import SCTile
from qsnow.interface.lattice import SQUARE
from qsnow.interface.noise import (
    LogSkewContour,
    NormalContour,
    RandomGaussian,
    RandomUniform,
    SkewContour,
    Uniform,
)
from qsnow.interface.quilt import QuiltedChip, rank_at_random, rank_by_mean_rate


@pytest.fixture
def quilt() -> QuiltedChip:
    """Two 5x5 checkerboard chips side by side: the same extent as Chip(10, 5)."""
    return QuiltedChip({(0, 0): Chip(5, 5), (10, 0): Chip(5, 5)})


@pytest.fixture
def l_quilt() -> QuiltedChip:
    """Three 4x4 chips in an L, leaving the top-right 4x4 block unowned."""
    return QuiltedChip({(0, 0): Chip(4, 4), (0, 8): Chip(4, 4), (8, 8): Chip(4, 4)})


# ----------------------------------------------------------------------
# Stitching
# ----------------------------------------------------------------------


def test_stitched_quilt_matches_monolithic_chip(quilt):
    """Stitching abutting modules yields exactly the sites and couplers of one big chip."""
    whole = Chip(10, 5)
    assert quilt.unit_dims == whole.unit_dims
    assert set(quilt.grid) == set(whole.grid)
    assert set(quilt.coupler_map) == set(whole.coupler_map)


def test_seams_are_the_cross_module_edges_and_belong_to_no_module(quilt):
    seams = set(quilt.seam_map)
    crossing = {
        k
        for k in quilt.coupler_map
        if quilt.locate(k[0])[0] is not quilt.locate(k[1])[0]
    }
    assert seams == crossing and seams
    assert all(a[0] == 9 and b[0] == 10 for a, b in seams)
    for module in quilt.modules:
        assert not seams & set(module.coupler_map)


def test_locate_maps_quilt_coordinates_into_the_module_frame(quilt):
    module, local = quilt.locate((12, 2))
    assert module is quilt.module_map[(10, 0)]
    assert local == (2, 2)
    with pytest.raises(KeyError):
        quilt.locate((100, 100))


def test_module_footprints_tile_the_quilt(quilt):
    assert quilt.module_footprints() == {
        (0, 0): ((0, 0), (9, 9)),
        (10, 0): ((10, 0), (19, 9)),
    }


# ----------------------------------------------------------------------
# Write-through between module and quilt
# ----------------------------------------------------------------------


def test_module_noise_is_visible_through_the_quilt(quilt):
    quilt.module_map[(10, 0)].generate_uniform_noise(0.02)
    assert quilt.loc((12, 2)).noise.p == 0.02
    assert quilt.loc((2, 2)).noise.p == 0.0
    assert quilt.coupler((10, 0), (11, 1)).noise.p == 0.02


def test_quilt_writes_reach_the_modules(quilt):
    quilt.set_noise_map({(12, 2): 0.03})
    assert quilt.module_map[(10, 0)].loc((2, 2)).noise.p == 0.03
    assert quilt.coupler((11, 1), (12, 2)).noise.p == pytest.approx(0.015)

    quilt.generate_uniform_noise(0.01)
    for module in quilt.modules:
        assert all(q.noise.p == 0.01 for q in module.qubits)
        assert all(c.noise.p == 0.01 for c in module.couplers)
    assert all(c.noise.p == 0.01 for c in quilt.seam_couplers)


# ----------------------------------------------------------------------
# Seam control
# ----------------------------------------------------------------------


def test_seams_derive_from_their_endpoints(quilt):
    quilt.module_map[(0, 0)].generate_uniform_noise(0.01)
    quilt.module_map[(10, 0)].generate_uniform_noise(0.03)
    quilt.derive_seam_noise()
    assert all(c.noise.p == pytest.approx(0.02) for c in quilt.seam_couplers)
    quilt.derive_seam_noise("max")
    assert all(c.noise.p == 0.03 for c in quilt.seam_couplers)


@pytest.mark.parametrize(
    "rerate",
    [
        lambda q: q.set_noise_map({s.loc: 0.01 + 0.001 * s.loc[0] for s in q.qubits}),
        lambda q: q.generate_noise(RandomUniform((0.001, 0.01), seed=1)),
    ],
    ids=["set_noise_map", "generate_noise"],
)
def test_seams_and_modules_keep_their_own_modes_when_site_rates_change(quilt, rerate):
    """Seams follow the quilt's mode and module couplers their module's, so new site
    rates re-derive both under their own mode rather than leaving either stale or
    forcing the seam mode onto the modules."""
    quilt.derive_seam_noise("max")
    assert quilt.spec.coupler_mode == "max"
    assert not quilt.has_independent_couplers

    rerate(quilt)

    assert all(m.spec.coupler_mode == "mean" for m in quilt.modules)
    for c in quilt.seam_couplers:
        assert c.noise.p == pytest.approx(max(quilt.loc(e).noise.p for e in c.ends))
    for m_offset, module in quilt.module_map.items():
        for c in module.couplers:
            ends = [(x + m_offset[0], y + m_offset[1]) for x, y in c.ends]
            expected = sum(quilt.loc(e).noise.p for e in ends) / 2
            assert c.noise.p == pytest.approx(expected)


def test_generate_seam_noise_touches_only_seams(quilt):
    quilt.generate_uniform_noise(0.01)
    quilt.generate_seam_noise(Uniform(0.05))
    assert all(c.noise.p == 0.05 for c in quilt.seam_couplers)
    seams = set(quilt.seam_map)
    assert all(n.p == 0.01 for k, n in quilt.coupler_map.items() if k not in seams)


# ----------------------------------------------------------------------
# Tiles
# ----------------------------------------------------------------------


def test_tile_spans_the_seam(quilt):
    tile = SCTile(3)
    assert quilt.add_tile(tile, (8, 0))
    left, right = quilt.module_map[(0, 0)], quilt.module_map[(10, 0)]
    assert any(q.is_active() for q in left.qubits)
    assert any(q.is_active() for q in right.qubits)
    assert tile.circuit.num_qubits > 0

    quilt.remove_tile(tile)
    assert not any(q.is_active() for q in left.qubits + right.qubits)


def test_candidate_placements_match_monolithic_chip(quilt):
    tile = SCTile(3)
    assert quilt.candidate_placements(tile) == Chip(10, 5).candidate_placements(tile)


def test_l_quilt_has_nothing_in_its_hole(l_quilt):
    assert l_quilt.unit_dims == (8, 8)
    assert not l_quilt.select_rect(8, 0, 15, 7)
    assert all(not (a[0] >= 8 and a[1] < 8) for a, _ in l_quilt.coupler_map)


def test_a_buffer_cannot_overhang_a_hole(l_quilt):
    tile = SCTile(3)
    # the code qubits sit on the bottom-left module; the buffer column at x = 8 is in the hole
    with pytest.warns(UserWarning, match="buffer included"):
        assert not l_quilt.add_tile(tile, (1, 1))
    assert l_quilt.add_tile(tile, (0, 0))


def test_placement_over_a_hole_is_rejected_without_raising(l_quilt):
    tile = SCTile(3)
    with pytest.warns(UserWarning, match="no qubit"):
        assert not l_quilt.add_tile(tile, (8, 0))
    assert all(o[0] < 8 or o[1] >= 8 for o in l_quilt.candidate_placements(tile))
    assert l_quilt.add_tile(tile, (8, 8))


@pytest.mark.parametrize(
    "dist",
    [
        RandomUniform((0.01, 0.05), seed=1),
        RandomGaussian(0.01, 0.002, seed=1),
        NormalContour(0.01, 0.003, seed=1),
        SkewContour(0.01, 0.003, 1.5, seed=1),
        LogSkewContour(0.01, 0.3, 1.0, seed=1),
    ],
    ids=lambda d: type(d).__name__,
)
def test_every_sampled_landscape_covers_a_quilt_with_a_hole(l_quilt, dist):
    l_quilt.generate_noise(dist)
    l_quilt.generate_coupler_noise(dist, correlation=0.5)
    assert all(0 < q.noise.p < 1 for q in l_quilt.qubits)
    assert all(0 < c.noise.p < 1 for c in l_quilt.couplers)


class TestQuiltMatchesTheMonolithicChip:
    """A hole-free quilt is the chip of its extent: same rates, same circuits."""

    @pytest.fixture
    def pair(self, quilt):
        whole = Chip(10, 5)
        for chip in (quilt, whole):
            chip.generate_noise(NormalContour(0.01, 0.003, seed=5))
            chip.generate_coupler_noise(
                SkewContour(0.02, 0.004, 1.0, seed=6), correlation=0.5
            )
        return quilt, whole

    def test_rates_match(self, pair):
        quilt, whole = pair
        assert {c: n.p for c, n in quilt.noise_map.items()} == pytest.approx(
            {c: n.p for c, n in whole.noise_map.items()}
        )
        assert {k: n.p for k, n in quilt.coupler_map.items()} == pytest.approx(
            {k: n.p for k, n in whole.coupler_map.items()}
        )

    def test_a_tile_across_the_seam_injects_the_same_circuit(self, pair):
        quilt, whole = pair
        on_quilt, on_whole = SCTile(3), SCTile(3)
        assert quilt.add_tile(on_quilt, (6, 0)) and whole.add_tile(on_whole, (6, 0))
        assert str(on_quilt.circuit) == str(on_whole.circuit)


def test_from_grid_stitches_square_lattice_chiplets():
    quilt = QuiltedChip.from_grid([Chip(3, 3, lattice=SQUARE) for _ in range(4)], 2, 2)
    whole = Chip(6, 6, lattice=SQUARE)
    assert set(quilt.grid) == set(whole.grid)
    assert set(quilt.coupler_map) == set(whole.coupler_map)


def test_correlated_seam_noise_follows_the_sites(quilt):
    from scipy import stats

    quilt.generate_noise(NormalContour(0.01, 0.003, seed=5))
    quilt.generate_seam_noise(SkewContour(0.02, 0.004, 1.0, seed=6), correlation=1.0)
    seams = quilt.seam_couplers
    ends = [sum(quilt.loc(e).noise.p for e in c.ends) / 2 for c in seams]
    assert stats.spearmanr([c.noise.p for c in seams], ends).statistic > 0.9


def test_a_quilt_cannot_be_transposed(quilt):
    with pytest.raises(NotImplementedError, match="transpose its modules"):
        quilt.transposed()


@pytest.mark.parametrize(
    "cut", [lambda q: q.cut((6, 0), 4, 4), lambda q: q.divide(4, 4)]
)
def test_a_region_over_a_hole_cannot_be_cut(l_quilt, cut):
    with pytest.raises(ValueError, match="hold no holes"):
        cut(l_quilt)


def test_a_region_inside_one_module_can_be_cut(l_quilt):
    assert l_quilt.cut((8, 8), 4, 4).unit_dims == (4, 4)


def test_a_coupler_inside_a_module_is_not_a_seam(quilt):
    with pytest.raises(KeyError, match="inside one module"):
        quilt.seam((0, 0), (1, 1))


def test_modules_cannot_be_reassigned(quilt):
    with pytest.raises(TypeError):
        quilt.module_map[(20, 0)] = Chip(5, 5)


class TestRecipesOnTheQuiltReachTheModules:
    def test_a_derivation_mode_is_recorded_on_every_module(self, quilt):
        quilt.generate_noise(RandomGaussian(0.01, 0.002, seed=1))
        quilt.derive_coupler_noise("max")
        for module in quilt.modules:
            assert module.spec.coupler_mode == "max"
            assert not module.has_independent_couplers

    def test_a_derivation_clears_each_module_coupler_model(self):
        own = Chip(5, 5)
        own.generate_noise(RandomGaussian(0.01, 0.002, seed=1))
        own.generate_coupler_noise(RandomGaussian(0.02, 0.004, seed=2))
        quilt = QuiltedChip({(0, 0): own, (10, 0): Chip(5, 5)})
        quilt.derive_coupler_noise("mean")
        assert quilt.module_map[(0, 0)].spec.coupler_model is None

    def test_a_quilt_landscape_replaces_each_module_landscape_record(self):
        own = Chip(5, 5)
        own.generate_noise(RandomGaussian(0.01, 0.002, seed=1))
        quilt = QuiltedChip({(0, 0): own, (10, 0): Chip(5, 5)})
        quilt.generate_noise(RandomGaussian(0.02, 0.002, seed=3))
        assert all(m.spec.noise_model is None for m in quilt.modules)
        assert quilt.spec.noise_model == RandomGaussian(0.02, 0.002, seed=3)

    def test_a_hand_set_quilt_map_clears_every_landscape_record(self):
        own = Chip(5, 5)
        own.generate_noise(RandomGaussian(0.01, 0.002, seed=1))
        quilt = QuiltedChip({(0, 0): own, (10, 0): Chip(5, 5)})
        quilt.generate_noise(RandomGaussian(0.02, 0.002, seed=3))
        quilt.set_noise_map({(2, 2): 0.03})
        assert quilt.spec.noise_model is None
        assert all(m.spec.noise_model is None for m in quilt.modules)

    def test_a_quilt_coupler_landscape_clears_each_module_coupler_model(self):
        own = Chip(5, 5)
        own.generate_coupler_noise(RandomGaussian(0.02, 0.004, seed=2))
        quilt = QuiltedChip({(0, 0): own, (10, 0): Chip(5, 5)})
        quilt.generate_coupler_noise(RandomGaussian(0.03, 0.004, seed=4))
        assert quilt.module_map[(0, 0)].spec.coupler_model is None
        assert quilt.spec.coupler_model is not None


# ----------------------------------------------------------------------
# Construction guards and copy
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "modules",
    [
        pytest.param({}, id="empty"),
        pytest.param(
            {(0, 0): Chip(2, 2), (4, 0): Chip(2, 2, lattice=SQUARE)}, id="lattices"
        ),
        pytest.param({(-1, 0): Chip(2, 2)}, id="negative-offset"),
    ],
)
def test_unstitchable_module_maps_raise(modules):
    with pytest.raises(ValueError):
        QuiltedChip(modules)


@pytest.mark.parametrize(
    "modules",
    [
        pytest.param({(0, 0): Chip(5, 5), (2, 2): Chip(5, 5)}, id="partial"),
        pytest.param({(0, 0): Chip(5, 5), (2, 2): Chip(2, 2)}, id="nested"),
    ],
)
def test_overlapping_modules_raise(modules):
    with pytest.raises(ValueError, match=r"\(0, 0\) and \(2, 2\) overlap"):
        QuiltedChip(modules)


def test_off_lattice_offset_raises_with_nearest_sites():
    with pytest.raises(ValueError, match=r"Nearest valid offsets: \(4, 0\), \(5, 1\)"):
        QuiltedChip({(0, 0): Chip(2, 2), (5, 0): Chip(2, 2)})


def test_odd_site_offset_is_a_valid_half_cell_shift():
    """A module may start on an odd checkerboard site, as a tile origin may."""
    quilt = QuiltedChip({(1, 1): Chip(2, 2)})

    assert quilt.module_footprints() == {(1, 1): ((1, 1), (4, 4))}
    assert set(quilt.grid) == {(x + 1, y + 1) for x, y in Chip(2, 2).grid}
    assert quilt.bound == (5, 5)


def test_reused_module_raises():
    chip = Chip(2, 2)
    with pytest.raises(ValueError, match="distinct"):
        QuiltedChip({(0, 0): chip, (4, 0): chip})


def test_module_with_tiles_raises():
    module = Chip(5, 5)
    module.add_tile(SCTile(3), (0, 0))
    with pytest.raises(ValueError, match="before any tiles"):
        QuiltedChip({(0, 0): module})


def test_a_stitched_module_refuses_tiles_of_its_own(quilt):
    """A tile placed past the quilt would be missing from its tiles, copies and flakes."""
    with pytest.raises(ValueError, match="place the tile on the quilt"):
        quilt.module_map[(0, 0)].add_tile(SCTile(3), (0, 0))

    assert quilt.tiles == []


def test_a_module_cannot_join_a_second_quilt(quilt):
    with pytest.raises(ValueError, match="already belongs to another quilt"):
        QuiltedChip({(0, 0): quilt.module_map[(0, 0)]})


def test_copy_is_an_independent_quilt(quilt):
    quilt.generate_uniform_noise(0.01)
    quilt.generate_seam_noise(Uniform(0.04))
    quilt.add_tile(SCTile(3), (8, 0))

    clone = quilt.copy(copy_tiles=True)
    assert isinstance(clone, QuiltedChip)
    assert clone.seam_map == quilt.seam_map
    assert len(clone.tiles) == 1

    clone.module_map[(0, 0)].generate_uniform_noise(0.02)
    assert quilt.loc((0, 0)).noise.p == 0.01


# ----------------------------------------------------------------------
# Building a quilt from a grid of chiplets
# ----------------------------------------------------------------------


def _named(n, length=5, height=3):
    """`n` chips named `c0`, `c1`, ... at a uniform 0.01."""
    chips = [Chip(length, height) for _ in range(n)]
    for i, c in enumerate(chips):
        c.tag.name = f"c{i}"
        c.generate_uniform_noise(0.01)
    return chips


class TestFromGrid:
    def test_fills_columns_bottom_to_top_then_left_to_right(self):
        quilt = QuiltedChip.from_grid(_named(6), 2, 3)

        names = {offset: m.tag.name for offset, m in quilt.module_map.items()}
        assert names == {
            (0, 0): "c0",
            (0, 6): "c1",
            (0, 12): "c2",
            (10, 0): "c3",
            (10, 6): "c4",
            (10, 12): "c5",
        }

    def test_spans_the_chiplets_edge_to_edge(self):
        quilt = QuiltedChip.from_grid(_named(6), 2, 3)

        assert quilt.unit_dims == (10, 9)
        assert len(quilt.qubits) == len(Chip(10, 9).qubits)

    def test_without_a_seam_distribution_seams_follow_their_endpoints(self):
        chips = _named(2)
        chips[1].generate_uniform_noise(0.03)

        quilt = QuiltedChip.from_grid(chips, 2, 1)

        assert all(c.noise.p == pytest.approx(0.02) for c in quilt.seam_couplers)

    def test_a_seam_distribution_prices_only_the_seams(self):
        quilt = QuiltedChip.from_grid(_named(2), 2, 1, seam_distribution=Uniform(0.04))

        assert all(c.noise.p == 0.04 for c in quilt.seam_couplers)
        inner = [c for c in quilt.couplers if c not in quilt.seam_couplers]
        assert all(c.noise.p == 0.01 for c in inner)

    def test_quilts_built_from_one_pool_share_no_state(self):
        pool = _named(4, length=5, height=5)
        ranked = QuiltedChip.from_grid(pool, 2, 2)
        shuffled_order = QuiltedChip.from_grid(pool[::-1], 2, 2)

        ranked.generate_uniform_noise(0.5)
        shuffled_order.add_tile(SCTile(3), (0, 0))

        assert all(q.noise.p == 0.01 for q in shuffled_order.qubits)
        assert ranked.is_valid_tile_placement(SCTile(3), (0, 0))

    def test_leaves_the_pool_chips_free_to_use(self):
        pool = _named(2, length=5, height=5)

        QuiltedChip.from_grid(pool, 2, 1)

        assert pool[0].add_tile(SCTile(3), (0, 0))

    @pytest.mark.parametrize("count", [5, 7])
    def test_rejects_a_chiplet_count_that_does_not_fill_the_grid(self, count):
        with pytest.raises(ValueError, match="2x3 grid"):
            QuiltedChip.from_grid(_named(count), 2, 3)

    def test_rejects_an_empty_grid(self):
        with pytest.raises(ValueError, match="at least one column"):
            QuiltedChip.from_grid([], 0, 0)

    def test_rejects_chiplets_of_different_sizes(self):
        chips = _named(1) + _named(1, length=3)

        with pytest.raises(ValueError, match="same size"):
            QuiltedChip.from_grid(chips, 2, 1)


# ----------------------------------------------------------------------
# Chiplet ordering and statistics
# ----------------------------------------------------------------------


class TestChipletOrdering:
    def test_rank_by_mean_rate_puts_the_quietest_chip_first(self):
        chips = _named(3)
        for c, p in zip(chips, [0.03, 0.01, 0.02]):
            c.generate_uniform_noise(p)

        assert [c.tag.name for c in rank_by_mean_rate(chips)] == ["c1", "c2", "c0"]

    def test_rank_by_mean_rate_keeps_ties_in_their_given_order(self):
        assert [c.tag.name for c in rank_by_mean_rate(_named(3))] == ["c0", "c1", "c2"]

    def test_rank_at_random_is_reproducible_for_a_seed(self):
        chips = _named(8)

        assert rank_at_random(chips, seed=3) == rank_at_random(chips, seed=3)
        assert sorted(rank_at_random(chips, seed=3), key=chips.index) == chips

    def test_rank_at_random_leaves_the_input_alone(self):
        chips = _named(8)
        before = list(chips)

        rank_at_random(chips, seed=3)

        assert chips == before


def test_noise_stats_adds_the_seams_and_the_couplers_inside_modules():
    chips = _named(2)
    chips[1].generate_uniform_noise(0.03)
    quilt = QuiltedChip.from_grid(chips, 2, 1, seam_distribution=Uniform(0.05))

    stats = quilt.noise_stats()

    assert set(stats) == {"qubit", "coupler", "seam", "module_coupler"}
    assert stats["seam"]["mean"] == pytest.approx(0.05)
    assert stats["module_coupler"]["mean"] == pytest.approx(0.02)
