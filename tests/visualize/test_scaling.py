import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")  # never open a window from the test suite

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from qsnow.visualize.scaling import (
    _format_duration,
    lambda_fit_plot,
    lambda_step_plot,
    median_ler_plot,
    runtime_plot,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def series(suppressed_runs):
    return {
        ("Grid", "LS"): suppressed_runs(2.0),
        ("Tatami", "LS"): suppressed_runs(1.5),
    }


def _texts(fig):
    return [t.get_text() for ax in fig.axes for t in ax.texts]


class TestMedianLerPlot:
    def test_returns_the_figure_when_not_shown(self, series):
        assert isinstance(median_ler_plot(series, show=False), Figure)

    def test_names_each_line_at_its_end_and_the_reference(
        self, series, suppressed_runs
    ):
        fig = median_ler_plot(series, reference=suppressed_runs(3.0), show=False)

        assert {"Grid LS", "Tatami LS", "Monolithic"} <= set(_texts(fig))

    def test_a_set_too_short_to_fit_draws_without_its_fit(
        self, series, suppressed_runs
    ):
        series[("Grid", "HS")] = suppressed_runs(2.0, distances=(3, 5))

        fig = median_ler_plot(series, fit_line=True, fit_label=True, show=False)

        assert "Grid HS" in _texts(fig)

    def test_fit_label_appends_the_fitted_lambda(self, series):
        fig = median_ler_plot(series, fit_label=True, show=False)

        assert "Grid LS (Λ = 2.00)" in _texts(fig)

    def test_legend_keys_colour_and_style(self, series):
        fig = median_ler_plot(
            series, color_label="{} seams", style_label="{} layout", show=False
        )
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]

        assert set(labels) == {"LS seams", "Grid layout", "Tatami layout"}

    def test_a_floored_median_draws_the_sampling_floor(self, series, make_run):
        series[("Grid", "HS")] = {d: make_run(d, [0.0]) for d in (3, 5, 7)}

        assert "no errors seen" in _texts(median_ler_plot(series, show=False))

    def test_the_y_axis_follows_low_medians_down(self, series):
        top = median_ler_plot(series, show=False).axes[0].get_ylim()[1]

        assert top == pytest.approx(1e-2 * 2.2)

    def test_medians_above_the_usual_range_stay_on_the_axes(self, make_run):
        high = {("Grid", "HS"): {3: make_run(3, [0.5]), 5: make_run(5, [0.8])}}

        bottom, top = median_ler_plot(high, show=False).axes[0].get_ylim()

        assert bottom < 0.5 and top >= 0.8

    def test_the_y_axis_makes_room_for_a_guide_line(self, series):
        guide = [(0.3, "threshold", "red")]

        top = median_ler_plot(series, hlines=guide, show=False).axes[0].get_ylim()[1]

        assert top > 0.3

    def test_save_writes_the_figure(self, series, tmp_path):
        path = tmp_path / "figs" / "median.png"

        median_ler_plot(series, save=path, show=False)

        assert path.exists()


class TestLambdaStepPlot:
    def test_one_tick_per_step(self, series):
        ax = lambda_step_plot(series, show=False).axes[0]

        assert [t.get_text() for t in ax.get_xticklabels()] == ["3–5", "5–7", "7–9"]

    def test_a_set_with_no_step_of_two_is_skipped(self, series, suppressed_runs):
        series[("Grid", "HS")] = suppressed_runs(2.0, distances=(3, 7, 11))

        ax = lambda_step_plot(series, show=False).axes[0]

        assert len(ax.lines) == 3  # the Λ = 1 guide and the two sets with steps

    def test_rejects_a_series_map_with_no_measurable_step(self, make_run):
        floored = {("Grid", "HS"): {d: make_run(d, [0.0]) for d in (3, 5)}}

        with pytest.raises(ValueError, match="no step"):
            lambda_step_plot(floored, show=False)


class TestLambdaFitPlot:
    def test_one_bar_per_set_with_the_reference_on_top(self, series, suppressed_runs):
        ax = lambda_fit_plot(series, reference=suppressed_runs(3.0), show=False).axes[0]
        rows = [t.get_text() for t in ax.get_yticklabels()]

        assert rows == ["Monolithic", "Grid, LS", "Tatami, LS"]

    def test_prints_each_fitted_lambda(self, series):
        assert {"2.00", "1.50"} <= set(_texts(lambda_fit_plot(series, show=False)))

    def test_a_set_too_short_to_fit_gets_a_note_not_a_bar(
        self, series, suppressed_runs
    ):
        series[("Grid", "HS")] = suppressed_runs(2.0, distances=(3, 5))

        fig = lambda_fit_plot(series, show=False)

        assert "too few distances with errors to fit" in _texts(fig)
        assert len(fig.axes[0].patches) >= 2

    def test_marks_a_sweep_that_stops_short(self, series, suppressed_runs):
        series[("Grid", "HS")] = suppressed_runs(2.0, distances=(3, 5, 7))
        ax = lambda_fit_plot(series, show=False).axes[0]

        assert "Grid, HS†" in [t.get_text() for t in ax.get_yticklabels()]


class TestRuntimePlot:
    @pytest.fixture
    def timed(self, make_run):
        return {
            d: make_run(d, [0.01], runtime={"generation": "60", "sampling": "30"})
            for d in (3, 5)
        }

    def test_no_runs_is_rejected(self):
        with pytest.raises(ValueError, match="at least one sweep"):
            runtime_plot({}, show=False)

    def test_a_single_run_set_draws_one_panel_titled_by_its_total(self, timed):
        fig = runtime_plot(timed, show=False)
        panels = [ax for ax in fig.axes if ax.axison]

        assert len(panels) == 1
        assert panels[0].get_title() == "3m:00s"

    def test_a_map_of_run_sets_draws_a_titled_panel_each(self, timed):
        fig = runtime_plot({"A": timed, "B": timed}, show=False)
        titles = {ax.get_title() for ax in fig.axes if ax.axison}

        assert titles == {"A (3m:00s)", "B (3m:00s)"}

    def test_a_run_set_keyed_by_numpy_ints_is_one_panel(self, timed):
        keyed = {np.int64(d): run for d, run in timed.items()}

        fig = runtime_plot(keyed, show=False)

        assert [ax.get_title() for ax in fig.axes if ax.axison] == ["3m:00s"]

    def test_rejects_a_grid_too_small_for_the_panels(self, timed):
        with pytest.raises(ValueError, match="cannot hold"):
            runtime_plot({"A": timed, "B": timed}, grid=(1, 1), show=False)


@pytest.mark.parametrize(
    "seconds, text", [(750, "12m:30s"), (3849, "1hr:04m:09s"), (0, "0m:00s")]
)
def test_format_duration(seconds, text):
    assert _format_duration(seconds) == text
