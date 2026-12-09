import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")  # never open a window from the test suite

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from PIL import Image

from qsnow.experiments.profiling.experiment import ProfilingExp
from qsnow.experiments.profiling.runs import load_profile_runs
from qsnow.helpers import serialize
from qsnow.interface.chip import Chip
from qsnow.interface.codes.rsc import SCTile
from qsnow.interface.noise import NormalContour, Uniform
from qsnow.visualize import profiling
from qsnow.visualize.profiling import (
    _ecdf,
    ler_cdf,
    ler_histogram,
    ler_table,
)

DISTANCES = (3, 5)


@pytest.fixture(autouse=True)
def _close_figures():
    """Figures are pyplot-managed now, so drop them between tests."""
    yield
    plt.close("all")


@pytest.fixture
def named_roots(tmp_path):
    """Two roots whose chips record a noise-model name, for label derivation."""
    roots = {}
    for key, model in [
        ("primary", NormalContour(0.01, 0.003, seed=1)),
        ("baseline", Uniform(0.01)),
    ]:
        root = tmp_path / key
        serialize.set_data_dir(root)
        try:
            for d in DISTANCES:
                exp = ProfilingExp(chip=Chip(10, 10), tile=SCTile(d))
                exp.chip.spec.noise_model = model
                exp.config["shots"] = 1_000
                exp.results = {
                    loc: {"shots": 1_000, "errors": 2, "ler": 0.002}
                    for loc in exp.profile[:3]
                }
                exp.save(label=f"profiling_d{d}")
                exp.save_results(label=f"profiling_d{d}")
        finally:
            serialize.set_data_dir()
        roots[key] = root
    return roots["primary"], roots["baseline"]


class TestEcdf:
    def test_one_point_per_sample_plus_the_run_in(self):
        x, y = _ecdf([0.3, 0.1, 0.2])

        assert x.size == y.size == 4

    def test_starts_with_a_flat_run_in_at_zero(self):
        x, y = _ecdf([0.3, 0.1, 0.2])

        assert x[0] == -np.inf
        assert y[0] == 0.0

    def test_sorted_and_monotonic_ending_at_one(self):
        x, y = _ecdf([0.3, 0.1, 0.2])

        assert list(x[1:]) == [0.1, 0.2, 0.3]
        assert np.all(np.diff(y) > 0)
        assert y[-1] == pytest.approx(1.0)

    def test_empty_input_returns_empty(self):
        x, y = _ecdf([])

        assert x.size == 0 and y.size == 0


def _cdf(data_root, **kwargs):
    """`ler_cdf` in its quiet, figure-returning form, for asserting on the plot."""
    return ler_cdf(DISTANCES, data_root, show=False, **kwargs)


def _histo(data_root, **kwargs):
    return ler_histogram(DISTANCES, data_root, show=False, **kwargs)


def _legends(ax):
    """Every legend on `ax` - `ax.get_legend()` only ever returns the most recent."""
    return [c for c in ax.get_children() if isinstance(c, Legend)]


def _labels_of(legend):
    return [t.get_text() for t in legend.get_texts()]


def _cdf_legends(fig):
    """`(distance legend, profiled/baseline key)` from the CDF panel, after a draw.

    Placement is only resolved at draw time - `loc="best"` especially - so nothing can
    be measured until the figure has been rendered once.
    """
    fig.canvas.draw()
    ax = fig.axes[0]
    by_kind = {_labels_of(lg)[0].startswith("d="): lg for lg in _legends(ax)}
    return by_kind[True], by_kind[False]


def _box_extent(patch):
    """`(centre, height)` of one boxplot patch, from its path vertices."""
    ys = patch.get_path().vertices[:, 1]
    return (ys.min() + ys.max()) / 2, ys.max() - ys.min()


class TestLerCdf:
    def test_whisker_adds_a_boxplot_axes(self, data_root):
        assert len(_cdf(data_root).axes) == 2

    def test_without_whisker_is_a_single_axes(self, data_root):
        fig = _cdf(data_root, whisker=False)

        assert len(fig.axes) == 1
        assert fig.axes[0].get_xlabel() == "Logical Error Rate"

    def test_one_step_per_distance(self, data_root):
        assert len(_cdf(data_root).axes[0].lines) == len(DISTANCES)

    def test_baseline_doubles_the_plotted_steps(self, data_root):
        fig = _cdf(data_root, baseline_dir=data_root)

        assert len(fig.axes[0].lines) == 2 * len(DISTANCES)

    def test_baseline_steps_share_their_distance_color(self, data_root):
        lines = _cdf(data_root, baseline_dir=data_root).axes[0].lines

        assert lines[0].get_color() == lines[1].get_color()
        assert lines[1].get_alpha() == pytest.approx(profiling._BASELINE_STEP_ALPHA)

    def test_band_adds_one_fill_per_distance(self, data_root):
        fills = _cdf(data_root).axes[0].collections

        assert len(fills) == len(DISTANCES)
        assert all(f.get_alpha() == pytest.approx(profiling._BAND_ALPHA) for f in fills)

    def test_linewidth_is_applied_to_every_step(self, data_root):
        lines = _cdf(data_root, baseline_dir=data_root, linewidth=2.5).axes[0].lines

        assert all(line.get_linewidth() == pytest.approx(2.5) for line in lines)

    def test_non_positive_box_scale_is_rejected_without_a_whisker(self, data_root):
        with pytest.raises(ValueError, match="box_scale"):
            _cdf(data_root, whisker=False, box_scale=0)

    def test_box_scale_stretches_only_the_box_panel(self, data_root):
        base = _cdf(data_root, baseline_dir=data_root)
        big = _cdf(data_root, baseline_dir=data_root, box_scale=1.5)

        def heights(fig):
            return fig.axes[1].get_subplotspec().get_gridspec().get_height_ratios()

        (cdf0, box0), (cdf1, box1) = heights(base), heights(big)
        assert cdf1 == cdf0
        assert box1 == pytest.approx(1.5 * box0)
        # the height grows by exactly the extra panel height, so the CDF is not squeezed
        w0, h0 = base.get_size_inches()
        w1, h1 = big.get_size_inches()
        assert h1 - h0 == pytest.approx(0.5 * box0)
        # and the width grows by the same factor, so the aspect ratio is preserved
        assert w1 / w0 == pytest.approx(h1 / h0)

    def test_box_scale_leaves_the_boxes_in_data_units_alone(self, data_root):
        base = _cdf(data_root, baseline_dir=data_root).axes[1]
        big = _cdf(data_root, baseline_dir=data_root, box_scale=1.5).axes[1]

        for b1, b2 in zip(base.patches, big.patches):
            assert _box_extent(b2) == pytest.approx(_box_extent(b1))

    def test_figsize_overrides_the_default_in_both_layouts(self, data_root):
        for kwargs in ({}, {"whisker": False}):
            fig = _cdf(data_root, figsize=(7, 5), **kwargs)

            assert tuple(fig.get_size_inches()) == pytest.approx((7, 5))

    def test_figsize_keeps_the_box_scale_split(self, data_root):
        fig = _cdf(data_root, figsize=(7, 5), box_scale=2.0)
        cdf_h, box_h = fig.axes[1].get_subplotspec().get_gridspec().get_height_ratios()

        assert box_h / cdf_h == pytest.approx(2.0 * 3.0 / 9.0)

    def test_box_scale_must_be_positive(self, data_root):
        with pytest.raises(ValueError, match="box_scale"):
            _cdf(data_root, box_scale=0)

    def test_box_linewidth_is_applied_to_every_box_artist(self, data_root):
        ax = _cdf(data_root, baseline_dir=data_root, box_linewidth=2.0).axes[1]

        assert all(p.get_linewidth() == pytest.approx(2.0) for p in ax.patches)
        # whiskers, caps and medians are the panel's Line2Ds (fliers are markers only)
        assert all(
            line.get_linewidth() == pytest.approx(2.0)
            for line in ax.lines
            if line.get_linestyle() != "None"
        )

    def test_band_alpha_is_applied(self, data_root):
        fills = _cdf(data_root, band_alpha=0.4).axes[0].collections

        assert all(f.get_alpha() == pytest.approx(0.4) for f in fills)

    def test_band_can_be_turned_off(self, data_root):
        assert len(_cdf(data_root, band=False).axes[0].collections) == 0

    def test_baseline_adds_no_band(self, data_root):
        fills = _cdf(data_root, baseline_dir=data_root).axes[0].collections

        assert len(fills) == len(DISTANCES)

    def test_band_matches_its_distance_color(self, data_root):
        from matplotlib.colors import to_rgb

        ax = _cdf(data_root).axes[0]

        for line, fill in zip(ax.lines, ax.collections):
            assert tuple(fill.get_facecolor()[0][:3]) == pytest.approx(
                to_rgb(line.get_color())
            )

    def test_band_spans_the_interval_bounds(self, data_root):
        run = load_profile_runs([3], data_root)[3]
        low, high = run.ler_intervals()

        fill = _cdf(data_root).axes[0].collections[0]
        xs = np.concatenate([p.vertices[:, 0] for p in fill.get_paths()])
        xs = xs[np.isfinite(xs)]

        assert xs.min() == pytest.approx(low.min())
        assert xs.max() == pytest.approx(high.max())

    def test_axes_are_log_scaled_and_bounded(self, data_root):
        ax = _cdf(data_root).axes[0]

        assert ax.get_xscale() == "log"
        assert ax.get_ylim() == (0.0, 1.0)

    def test_title_reports_unit_dims_not_raw_coordinates(self, data_root):
        assert "10x10 chip" in _cdf(data_root).axes[0].get_title()

    def test_add_title_is_appended(self, data_root):
        title = _cdf(data_root, add_title="NRS(type=SI1000)").axes[0].get_title()

        assert title.endswith("NRS(type=SI1000)")

    def test_title_false_draws_no_caption(self, data_root):
        """The print path: the caption is set in the paper's text instead."""
        assert _cdf(data_root, title=False).axes[0].get_title() == ""

    def test_add_title_alone_is_drawn_when_the_title_is_off(self, data_root):
        """The caller's note survives a paper figure; only the chip caption goes."""
        fig = _cdf(data_root, title=False, add_title="NRS(type=SI1000)")

        assert fig.axes[0].get_title() == "NRS(type=SI1000)"

    def test_dpi_is_applied(self, data_root):
        assert _cdf(data_root, dpi=200).dpi == 200


class TestLerCdfBoxPanel:
    """The box panel mirrors the CDF's baseline overlay: same colour per distance,
    with the baseline drawn fainter *and* narrower so it reads as subordinate."""

    def test_one_box_per_distance_without_a_baseline(self, data_root):
        ax_box = _cdf(data_root).axes[1]

        assert len(ax_box.patches) == len(DISTANCES)

    def test_baseline_doubles_the_boxes(self, data_root):
        ax_box = _cdf(data_root, baseline_dir=data_root).axes[1]

        assert len(ax_box.patches) == 2 * len(DISTANCES)

    def test_boxes_match_their_distance_curve_color(self, data_root):
        fig = _cdf(data_root)
        ax_cdf, ax_box = fig.axes

        for line, patch in zip(ax_cdf.lines, ax_box.patches):
            assert patch.get_facecolor()[:3] == pytest.approx(line.get_color()[:3])

    def test_boxes_are_colored_even_without_a_baseline(self, data_root):
        # guards the "always colour-match" decision - the panel used to be monochrome
        ax_box = _cdf(data_root).axes[1]

        assert not all(
            p.get_facecolor()[:3] == pytest.approx((0.0, 0.0, 0.0))
            for p in ax_box.patches
        )

    def test_baseline_box_pairs_with_and_sits_below_its_profiled_box(self, data_root):
        ax_box = _cdf(data_root, baseline_dir=data_root).axes[1]

        # drawn baseline-then-profiled per distance, so patches come in pairs
        for base_patch, primary_patch in zip(ax_box.patches[::2], ax_box.patches[1::2]):
            base_centre, base_height = _box_extent(base_patch)
            primary_centre, primary_height = _box_extent(primary_patch)

            assert base_centre < primary_centre
            assert base_height < primary_height
            assert base_patch.get_facecolor()[:3] == pytest.approx(
                primary_patch.get_facecolor()[:3]
            )

    def test_baseline_box_is_fainter_than_the_profiled_box(self, data_root):
        ax_box = _cdf(data_root, baseline_dir=data_root).axes[1]

        # read the alpha off the RGBA fill: the hatched baseline sets it there rather
        # than through set_alpha, which would fade its edge and hatch too
        assert ax_box.patches[0].get_facecolor()[3] == pytest.approx(
            profiling._BASELINE_BOX_ALPHA
        )
        assert ax_box.patches[1].get_facecolor()[3] == pytest.approx(
            profiling._PRIMARY_ALPHA
        )

    def test_one_tick_label_per_distance_not_per_box(self, data_root):
        ax_box = _cdf(data_root, baseline_dir=data_root).axes[1]

        assert [t.get_text() for t in ax_box.get_yticklabels()] == [
            str(d) for d in DISTANCES
        ]

    def test_figure_is_taller_when_a_baseline_is_paired(self, data_root):
        plain = _cdf(data_root).get_size_inches()[1]
        paired = _cdf(data_root, baseline_dir=data_root).get_size_inches()[1]

        assert paired > plain

    def test_baseline_box_is_hatched_and_the_profiled_box_is_not(self, data_root):
        ax_box = _cdf(data_root, baseline_dir=data_root).axes[1]

        for base_patch, primary_patch in zip(ax_box.patches[::2], ax_box.patches[1::2]):
            assert base_patch.get_hatch() == profiling._BASELINE_HATCH
            assert primary_patch.get_hatch() is None

    def test_hatched_edge_is_stronger_than_the_fill(self, data_root):
        # set_alpha() would fade the edge - and the hatch drawn on it - with the fill
        base_patch = _cdf(data_root, baseline_dir=data_root).axes[1].patches[0]

        assert base_patch.get_facecolor()[3] == pytest.approx(
            profiling._BASELINE_BOX_ALPHA
        )
        assert base_patch.get_edgecolor()[3] == pytest.approx(
            profiling._BASELINE_HATCH_ALPHA
        )

    def test_solo_boxes_are_not_hatched(self, data_root):
        assert all(p.get_hatch() is None for p in _cdf(data_root).axes[1].patches)


class TestBaselineLegend:
    """The profiled-vs-baseline key, and the dash/hatch cues it points at."""

    def test_baseline_steps_are_dashed_and_primary_solid(self, data_root):
        lines = _cdf(data_root, baseline_dir=data_root).axes[0].lines

        for primary, base in zip(lines[::2], lines[1::2]):
            assert primary.get_linestyle() == "-"
            assert base.get_linestyle() == profiling._BASELINE_LINESTYLE

    def test_steps_are_solid_without_a_baseline(self, data_root):
        assert all(
            line.get_linestyle() == "-" for line in _cdf(data_root).axes[0].lines
        )

    def test_both_panels_gain_a_key(self, data_root):
        ax_cdf, ax_box = _cdf(data_root, baseline_dir=data_root).axes

        # the distance legend survives alongside the new one
        assert len(_legends(ax_cdf)) == 2
        assert len(_legends(ax_box)) == 1

    def test_no_key_without_a_baseline(self, data_root):
        ax_cdf, ax_box = _cdf(data_root).axes

        assert len(_legends(ax_cdf)) == 1
        assert len(_legends(ax_box)) == 0

    def test_distance_legend_is_not_replaced(self, data_root):
        ax_cdf = _cdf(data_root, baseline_dir=data_root).axes[0]

        rendered = {tuple(_labels_of(lg)) for lg in _legends(ax_cdf)}
        assert any(labels[0].startswith("d=") for labels in rendered)

    def test_labels_come_from_the_chip_noise_model(self, named_roots):
        primary_root, baseline_root = named_roots
        ax_box = ler_cdf(
            DISTANCES,
            primary_root,
            baseline_dir=baseline_root,
            verbose=False,
            show=False,
        ).axes[1]

        assert _labels_of(_legends(ax_box)[0]) == [
            "normal contour",
            "uniform homogeneous",
        ]

    def test_explicit_labels_override_the_noise_model(self, named_roots):
        primary_root, baseline_root = named_roots
        ax_box = ler_cdf(
            DISTANCES,
            primary_root,
            baseline_dir=baseline_root,
            labels=("contoured", "flat"),
            verbose=False,
            show=False,
        ).axes[1]

        assert _labels_of(_legends(ax_box)[0]) == ["contoured", "flat"]

    def test_falls_back_when_the_chip_has_no_noise_model(self, data_root):
        # the `sweeps` fixture never sets one
        ax_box = _cdf(data_root, baseline_dir=data_root).axes[1]

        assert _labels_of(_legends(ax_box)[0]) == list(profiling._FALLBACK_LABELS)

    def test_whisker_false_still_gets_the_cdf_key(self, data_root):
        fig = _cdf(data_root, baseline_dir=data_root, whisker=False)

        assert len(fig.axes) == 1
        assert len(_legends(fig.axes[0])) == 2

    def test_cdf_legends_do_not_overlap(self, data_root):
        # "best" cannot see another legend, so the distance legend used to land on top
        # of the key in the lower-right corner the CDF steps leave free
        fig = _cdf(data_root, baseline_dir=data_root)
        distances, key = _cdf_legends(fig)

        assert not distances.get_window_extent().overlaps(key.get_window_extent())

    def test_stacked_key_stays_inside_the_axes(self, data_root):
        fig = _cdf(data_root, baseline_dir=data_root)
        ax = fig.axes[0]
        _, key = _cdf_legends(fig)

        panel, box = ax.get_window_extent(), key.get_window_extent()
        assert panel.contains(*box.p0) and panel.contains(*box.p1)

    def test_key_stacks_beneath_the_distance_legend(self, data_root):
        # the corner the key used to be pinned to, forced: the distance legend is on the
        # axes floor, so making room underneath means lifting it rather than flipping
        fig = _cdf(data_root, baseline_dir=data_root, legend_loc="lower right")
        ax = fig.axes[0]
        distances, key = _cdf_legends(fig)
        d_box, k_box = (
            profiling._axes_frac(ax, distances),
            profiling._axes_frac(ax, key),
        )

        assert d_box.x1 > 0.5 and d_box.y0 < 0.5
        assert k_box.x1 == pytest.approx(d_box.x1, abs=0.01)  # share the right edge
        assert k_box.y1 < d_box.y0  # key underneath
        assert not distances.get_window_extent().overlaps(key.get_window_extent())

    def test_key_stays_beneath_a_high_distance_legend(self, data_root):
        # the other branch: room below, so the key drops and nothing is lifted
        fig = _cdf(data_root, baseline_dir=data_root, legend_loc="upper right")
        ax = fig.axes[0]
        distances, key = _cdf_legends(fig)
        d_box, k_box = (
            profiling._axes_frac(ax, distances),
            profiling._axes_frac(ax, key),
        )

        assert d_box.y1 == pytest.approx(1.0, abs=0.05)  # never moved
        assert k_box.y1 < d_box.y0

    def test_key_loc_decouples_the_two_legends(self, data_root):
        fig = _cdf(
            data_root,
            baseline_dir=data_root,
            legend_loc="upper left",
            key_loc="lower right",
        )
        ax = fig.axes[0]
        distances, key = _cdf_legends(fig)
        d_box, k_box = (
            profiling._axes_frac(ax, distances),
            profiling._axes_frac(ax, key),
        )

        assert d_box.x0 < 0.5 and d_box.y1 > 0.5  # upper left
        assert k_box.x1 > 0.5 and k_box.y0 < 0.5  # lower right, not stacked

    def test_legend_placement_survives_a_redraw(self, data_root):
        # the auto-placed legend is frozen once the key hangs off it; left live, "best"
        # would re-resolve on the next draw and slide out from under the key
        fig = _cdf(data_root, baseline_dir=data_root)
        before = [lg.get_window_extent().bounds for lg in _cdf_legends(fig)]

        fig.canvas.draw()

        after = [lg.get_window_extent().bounds for lg in _cdf_legends(fig)]
        assert np.ravel(after) == pytest.approx(np.ravel(before))

    def test_save_writes_the_figure(self, data_root, tmp_path):
        out = tmp_path / "figs" / "cdf.png"  # parent does not exist yet

        fig = _cdf(data_root, save=out)

        assert out.is_file()
        assert Image.open(out).size[0] > 0
        assert isinstance(fig, Figure)  # show=False still hands the figure back

    def test_save_uses_the_figure_dpi(self, data_root, tmp_path):
        out = tmp_path / "cdf.png"

        fig = _cdf(data_root, dpi=150, save=out)

        width, _ = Image.open(out).size
        assert width == pytest.approx(150 * fig.get_size_inches()[0], abs=2)

    def test_dpi_survives_to_savefig(self, data_root, tmp_path):
        fig = _cdf(data_root, dpi=200)
        out = tmp_path / "cdf.png"

        fig.savefig(out)

        width, _ = Image.open(out).size
        assert width == pytest.approx(200 * fig.get_size_inches()[0], abs=2)

    def test_verbose_prints_per_distance_and_chip_stats(self, data_root, capsys):
        ler_cdf(DISTANCES, data_root, verbose=True, show=False)

        out = capsys.readouterr().out
        assert "Distance 3" in out and "Distance 5" in out
        assert "Chip(mean=" in out

    def test_quiet_by_default(self, data_root, capsys):
        _cdf(data_root)

        assert capsys.readouterr().out == ""


class TestLerHistogram:
    def test_save_writes_the_figure(self, data_root, tmp_path):
        out = tmp_path / "histo.png"

        _histo(data_root, save=out)

        assert out.is_file()

    def test_one_axes_per_distance(self, data_root):
        assert len(_histo(data_root).axes) == len(DISTANCES)

    def test_unused_grid_slots_are_deleted(self, data_root):
        # 2 distances in a <=4-column grid leaves 2 empty slots that must not survive
        assert len(_histo(data_root).axes) == 2

    def test_scope_switches_the_x_label(self, data_root):
        assert _histo(data_root).axes[0].get_xlabel() == "ler"
        assert (
            _histo(data_root, scope="errors").axes[0].get_xlabel() == "# logical errors"
        )

    def test_subplot_titles_report_count_and_zeros(self, data_root):
        assert _histo(data_root).axes[0].get_title() == "d3 (n=4, len(0)=0)"

    def test_limits_apply_to_every_subplot(self, data_root):
        fig = _histo(data_root, limits=(0.0, 0.01))

        assert all(ax.get_xlim() == (0.0, 0.01) for ax in fig.axes)

    def test_dpi_is_applied(self, data_root):
        assert _histo(data_root, dpi=300).dpi == 300

    def test_suptitle_reports_the_chip(self, data_root):
        assert "10x10 chip" in _histo(data_root)._suptitle.get_text()

    def test_title_false_draws_no_suptitle(self, data_root):
        """Matches `ler_cdf(title=False)`: the two figures suppress captions alike."""
        fig = _histo(data_root, title=False)

        assert fig._suptitle is None or fig._suptitle.get_text() == ""

    def test_add_title_alone_is_drawn_when_the_title_is_off(self, data_root):
        fig = _histo(data_root, title=False, add_title="note")

        assert fig._suptitle.get_text() == "note"


class TestShow:
    @pytest.fixture(params=["ler_cdf", "ler_histogram"])
    def plot(self, request, data_root):
        fn = {"ler_cdf": ler_cdf, "ler_histogram": ler_histogram}[request.param]
        kwargs = {"verbose": False} if fn is ler_cdf else {}
        return lambda **kw: fn(DISTANCES, data_root, **kwargs, **kw)

    def test_shows_by_default(self, plot, monkeypatch):
        shown = []
        monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))

        result = plot()

        assert shown == [1]
        # returning the figure as well would draw it a second time in a notebook
        assert result is None

    def test_show_false_returns_the_figure_without_showing(self, plot, monkeypatch):
        shown = []
        monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))

        fig = plot(show=False)

        assert shown == []
        assert isinstance(fig, Figure)


class TestLerTable:
    def test_label_picks_a_sweep_from_a_shared_folder(self, tmp_path, save_sweep):
        """Two sweeps saved under one data root are told apart by their label."""
        serialize.set_data_dir(tmp_path)
        try:
            for name, ler in [("a", 0.001), ("b", 0.004)]:
                exp = ProfilingExp(chip=Chip(10, 10), tile=SCTile(3))
                exp.config["shots"] = 1_000
                exp.results = {
                    loc: {"shots": 1_000, "errors": round(ler * 1_000), "ler": ler}
                    for loc in exp.profile[:3]
                }
                exp.save(label=f"{name}_d3_10x10")
                exp.save_results(label=f"{name}_d3_10x10")
        finally:
            serialize.set_data_dir()

        rows = ler_table(
            [3], tmp_path, label="b", baseline_dir=tmp_path, baseline_label="a"
        )
        ratio = next(r["ratio"] for r in rows if r["stat"] == "median")
        assert ratio == pytest.approx(4.0)
        assert ler_cdf([3], tmp_path, label="a", show=False) is not None
        assert ler_histogram([3], tmp_path, label="a", show=False) is not None

    def _rows(self, root, baseline, **kw):
        return ler_table(DISTANCES, root, baseline_dir=baseline, verbose=False, **kw)

    def test_a_sweep_against_itself_reads_as_no_difference(self, data_root):
        rows = self._rows(data_root, data_root)
        for r in rows:
            if r["distance"] == "all":
                assert r["min ratio"] == r["max ratio"] == pytest.approx(1.0)
            elif r["stat"] == "yield":
                assert r["ratio"] == pytest.approx(0.0)
            else:
                assert r["ratio"] == pytest.approx(1.0)

    def test_spread_out_profiled_against_a_constant_baseline(
        self, tmp_path, save_sweep
    ):
        """The uniform case: one LER for every placement on the baseline, so its spreads
        are 1 while the profiled chip's exceed 1, with a better best and a worse worst."""
        roots = {}
        for key, lers in [
            ("profiled", [0.001, 0.002, 0.004, 0.008]),
            ("baseline", [0.003] * 4),
        ]:
            serialize.set_data_dir(tmp_path / key)
            try:
                for d in DISTANCES:
                    save_sweep(d, lers)
            finally:
                serialize.set_data_dir()
            roots[key] = tmp_path / key
        rows = {
            (r["distance"], r["stat"]): r
            for r in self._rows(roots["profiled"], roots["baseline"])
        }
        for d in DISTANCES:
            assert rows[(d, "spread worst/best")]["baseline"] == pytest.approx(1.0)
            assert rows[(d, "spread worst/best")]["profiled"] == pytest.approx(8.0)
            assert rows[(d, "worst")]["ratio"] > 1 > rows[(d, "best")]["ratio"]
        assert rows[("all", "worst")]["max ratio"] == pytest.approx(8 / 3)

    def test_one_row_per_stat_per_distance_plus_summary_and_named_columns(
        self, named_roots, capsys
    ):
        primary, baseline = named_roots
        rows = ler_table(
            DISTANCES, primary, baseline_dir=baseline, verbose=False, explain=True
        )
        per_distance = [r for r in rows if r["distance"] != "all"]
        assert len(per_distance) == len(DISTANCES) * len(profiling._STAT_MEANINGS)
        assert {r["stat"] for r in rows if r["distance"] == "all"} == set(
            profiling._SUMMARISED
        )
        assert {"normal contour", "uniform homogeneous"} <= set(per_distance[0])
        out = capsys.readouterr().out
        assert all(stat in out for stat in profiling._STAT_MEANINGS)


def _distance_labels(ax):
    """The distance legend's entries, in drawing order."""
    return [t for t in _labels_of(ax.get_legend()) if t.startswith("d=")]


class TestInMemoryRuns:
    """Each figure takes a sweep held in memory as readily as one saved under a folder,
    so `ProfilingExp.sweep()`'s return value can be drawn without a reload."""

    @pytest.fixture
    def runs(self, data_root):
        return load_profile_runs(DISTANCES, data_root)

    @pytest.fixture
    def reversed_runs(self, runs):
        return {d: runs[d] for d in reversed(DISTANCES)}

    def test_cdf_draws_a_run_set_like_its_folder(self, runs, data_root):
        from_set = ler_cdf(result_set=runs, verbose=False, show=False)
        from_dir = _cdf(data_root)

        for a, b in zip(from_set.axes[0].lines, from_dir.axes[0].lines):
            assert np.array_equal(a.get_xdata(), b.get_xdata())

    def test_cdf_draws_a_run_set_in_ascending_distance_by_default(self, reversed_runs):
        fig = ler_cdf(result_set=reversed_runs, verbose=False, show=False)

        assert _distance_labels(fig.axes[0])[0].startswith("d=3")

    def test_cdf_draws_a_run_set_in_the_order_distances_gives(self, runs):
        fig = ler_cdf([5, 3], result_set=runs, verbose=False, show=False)

        assert [t[:3] for t in _distance_labels(fig.axes[0])] == ["d=5", "d=3"]

    def test_cdf_distances_select_from_a_run_set(self, runs):
        fig = ler_cdf([5], result_set=runs, verbose=False, show=False)

        assert len(fig.axes[0].lines) == 1

    def test_cdf_takes_an_in_memory_baseline(self, runs):
        fig = ler_cdf(result_set=runs, baseline_set=runs, verbose=False, show=False)

        assert len(fig.axes[0].lines) == 2 * len(DISTANCES)

    def test_cdf_baseline_set_may_cover_only_some_distances(self, runs):
        fig = ler_cdf(
            result_set=runs, baseline_set={5: runs[5]}, verbose=False, show=False
        )

        assert len(fig.axes[0].lines) == len(DISTANCES) + 1

    def test_an_empty_run_set_is_rejected_rather_than_loading_the_data_root(self):
        with pytest.raises(ValueError, match="No runs"):
            ler_cdf(result_set={}, verbose=False, show=False)

    def test_a_distance_missing_from_the_run_set_is_rejected(self, runs):
        with pytest.raises(ValueError, match=r"\[7\]"):
            ler_cdf([3, 7], result_set=runs, verbose=False, show=False)

    def test_a_folder_and_a_run_set_together_are_rejected(self, runs, data_root):
        with pytest.raises(ValueError, match="not both"):
            ler_cdf(DISTANCES, data_root, result_set=runs, verbose=False, show=False)

    def test_histogram_draws_a_run_set(self, reversed_runs):
        fig = ler_histogram(result_set=reversed_runs, show=False)

        assert [ax.get_title()[:2] for ax in fig.axes] == ["d3", "d5"]

    def test_table_compares_two_run_sets(self, runs, data_root):
        from_set = ler_table(result_set=runs, baseline_set=runs, verbose=False)
        from_dir = ler_table(
            DISTANCES, data_root, baseline_dir=data_root, verbose=False
        )

        assert from_set == from_dir

    def test_table_needs_a_baseline(self, runs):
        with pytest.raises(ValueError, match="baseline"):
            ler_table(result_set=runs, verbose=False)

    @pytest.mark.filterwarnings("ignore:Data has no positive values")
    def test_a_sweep_can_be_drawn_straight_from_profiling_exp(self, lg_chip):
        swept = ProfilingExp.sweep(
            lg_chip,
            [SCTile(3), SCTile(5)],
            save=False,
            shots=10,
            max_errors=10,
            min_errors=0,
        )

        assert isinstance(
            ler_cdf(result_set=swept, verbose=False, show=False, band=False), Figure
        )
        assert isinstance(ler_histogram(result_set=swept, show=False), Figure)
        assert ler_table(result_set=swept, baseline_set=swept, verbose=False)


class TestLerCdfLayout:
    def test_limits_apply_to_both_panels(self, data_root):
        fig = _cdf(data_root, limits=(1e-4, 1e-2))

        for ax in fig.axes:
            assert ax.get_xlim() == pytest.approx((1e-4, 1e-2))

    def test_figtext_lies_inside_the_figure(self, data_root):
        fig = _cdf(data_root, figtext="A note on the sweep. " * 12)
        fig.canvas.draw()

        (text,) = [t for t in fig.texts if t.get_text().startswith("A note")]
        note = text.get_window_extent().transformed(fig.transFigure.inverted())
        assert note.y0 >= 0
        assert all(
            ax.get_tightbbox().transformed(fig.transFigure.inverted()).y0 >= note.y1
            for ax in fig.axes
        )

    def test_figtext_survives_to_a_saved_file(self, data_root, tmp_path):
        small = {"whisker": False, "figsize": (6, 4), "dpi": 50}
        plain, noted = tmp_path / "plain.png", tmp_path / "noted.png"

        _cdf(data_root, save=plain, **small)
        _cdf(data_root, save=noted, figtext="note", **small)

        plain_px = np.asarray(Image.open(plain))
        noted_px = np.asarray(Image.open(noted))
        assert plain_px.shape == noted_px.shape
        assert not np.array_equal(plain_px, noted_px)
