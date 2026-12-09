import math

import numpy as np
import pandas as pd
import pytest

from qsnow.experiments.profiling.analysis import (
    lambda_fit,
    median_ler_frame,
    runtime_frame,
    scaling_summary,
    step_suppression,
    try_lambda_fit,
)
from qsnow.experiments.profiling.runs import RUNTIME_PHASES


class TestMedianLerFrame:
    def test_median_over_placements_per_distance(self, make_run):
        frame = median_ler_frame(
            {3: make_run(3, [0.001, 0.002, 0.009]), 5: make_run(5, [0.004])}
        )

        assert list(frame["distance"]) == [3, 5]
        assert list(frame["median"]) == pytest.approx([0.002, 0.004])
        assert not frame["zero"].any()

    def test_floor_is_one_error_in_the_most_shots_any_placement_received(
        self, make_run
    ):
        run = make_run(3, [0.01, 0.02])
        run.results.results[(9, 9)] = {"shots": 4_000, "errors": 40, "ler": 0.01}

        assert median_ler_frame({3: run})["floor"].iloc[0] == pytest.approx(1 / 4_000)

    def test_a_median_placement_without_errors_sits_at_the_floor(self, make_run):
        frame = median_ler_frame({3: make_run(3, [0.0, 0.0, 0.002])})

        assert frame["zero"].iloc[0]
        assert frame["median"].iloc[0] == frame["floor"].iloc[0]

    def test_rows_are_sorted_by_distance(self, make_run):
        frame = median_ler_frame({5: make_run(5, [0.001]), 3: make_run(3, [0.002])})

        assert list(frame["distance"]) == [3, 5]


class TestStepSuppression:
    def test_ratio_of_each_median_to_the_next_distance_up(self, suppressed_runs):
        steps = step_suppression(median_ler_frame(suppressed_runs(2.0)))

        assert steps == pytest.approx({3: 2.0, 5: 2.0, 7: 2.0})

    def test_a_distance_without_a_successor_two_above_is_skipped(self, suppressed_runs):
        steps = step_suppression(
            median_ler_frame(suppressed_runs(2.0, distances=(3, 5, 9)))
        )

        assert set(steps) == {3}

    def test_a_step_with_a_no_error_end_is_nan(self, make_run, suppressed_runs):
        """A floored median bounds the error rate, so a ratio of it is no measurement."""
        runs = suppressed_runs(2.0, distances=(3, 5))
        runs[7] = make_run(7, [0.0], shots=10**9)

        steps = step_suppression(median_ler_frame(runs))

        assert steps[3] == pytest.approx(2.0)
        assert math.isnan(steps[5])


class TestLambdaFit:
    def test_recovers_the_suppression_factor_of_an_exponential_decay(
        self, suppressed_runs
    ):
        fit = lambda_fit(median_ler_frame(suppressed_runs(3.0)))

        assert fit.value == pytest.approx(3.0)
        assert fit.distances == (3, 5, 7, 9)

    def test_the_line_is_ln_ler_against_distance(self, suppressed_runs):
        frame = median_ler_frame(suppressed_runs(3.0))
        fit = lambda_fit(frame)

        predicted = np.exp(fit.intercept + fit.slope * frame["distance"])
        assert predicted.to_numpy() == pytest.approx(frame["median"].to_numpy())

    def test_interval_brackets_the_estimate_and_widens_with_confidence(
        self, make_run, suppressed_runs
    ):
        runs = suppressed_runs(3.0)
        runs[7] = make_run(7, [runs[7].lers[0] * 1.6], shots=10**9)
        frame = median_ler_frame(runs)

        narrow, wide = lambda_fit(frame, 0.68), lambda_fit(frame, 0.95)

        assert narrow.low < narrow.value < narrow.high
        assert wide.low < narrow.low and wide.high > narrow.high

    def test_floored_medians_are_left_out_of_the_fit(self, make_run, suppressed_runs):
        runs = suppressed_runs(3.0)
        runs[11] = make_run(11, [0.0, 0.0, 0.0])

        fit = lambda_fit(median_ler_frame(runs))

        assert fit.value == pytest.approx(3.0)
        assert 11 not in fit.distances

    def test_needs_three_distances_with_errors(self, suppressed_runs):
        with pytest.raises(ValueError, match="three"):
            lambda_fit(median_ler_frame(suppressed_runs(3.0, distances=(3, 5))))

    def test_try_lambda_fit_is_none_for_a_short_series(self, suppressed_runs):
        frame = median_ler_frame(suppressed_runs(3.0, distances=(3, 5)))

        assert try_lambda_fit(frame) is None


class TestScalingSummary:
    def test_a_short_series_gets_nan_lambda_and_keeps_its_rows(self, suppressed_runs):
        table = scaling_summary(
            {
                ("Grid", "LS"): suppressed_runs(2.0),
                ("Grid", "HS"): suppressed_runs(2.0, distances=(3, 5)),
            }
        )
        short = table[table["color"] == "HS"]

        assert len(short) == 2
        assert short["lambda_fit"].isna().all()
        assert table[table["color"] == "LS"]["lambda_fit"].notna().all()

    def test_one_row_per_set_and_distance_with_the_reference_named(
        self, suppressed_runs
    ):
        series = {
            ("Grid", "LS"): suppressed_runs(2.0),
            ("Grid", "HS"): suppressed_runs(1.5),
        }

        table = scaling_summary(
            series, reference=suppressed_runs(3.0), reference_label="Mono"
        )

        assert len(table) == 12
        assert set(table["set"]) == {"Grid LS", "Grid HS", "Mono"}
        mono = table[table["set"] == "Mono"]
        assert mono["style"].isna().all() and mono["color"].isna().all()

    def test_fit_and_step_lambda_agree_with_their_own_functions(self, suppressed_runs):
        runs = suppressed_runs(2.0)
        table = scaling_summary({("Grid", "LS"): runs})
        frame = median_ler_frame(runs)

        assert table["lambda_fit"].iloc[0] == pytest.approx(lambda_fit(frame).value)
        assert list(table["step_lambda"].iloc[:3]) == pytest.approx(
            list(step_suppression(frame).values())
        )
        assert math.isnan(table["step_lambda"].iloc[-1])

    def test_spread_columns_describe_the_placements(self, make_run):
        runs = {d: make_run(d, [0.001, 0.0, 0.003], shots=10_000) for d in (3, 5, 7)}
        runs[5] = make_run(5, [0.0005, 0.0006, 0.0007], shots=10_000)
        runs[7] = make_run(7, [0.0001, 0.0002, 0.0003], shots=10_000)

        row = scaling_summary({("a", "b"): runs}).iloc[0]

        assert row["placements"] == 3
        assert row["min"] == 0.0 and row["max"] == pytest.approx(0.003)
        assert row["zero_error_placements"] == 1

    def test_save_writes_the_table_as_csv(self, tmp_path, suppressed_runs):
        path = tmp_path / "out" / "summary.csv"

        table = scaling_summary({("a", "b"): suppressed_runs(2.0)}, save=path)

        assert pd.read_csv(path).shape == table.shape


class TestRuntimeFrame:
    def test_phases_per_distance_and_their_total(self, make_run):
        runs = {
            3: make_run(
                3,
                [0.01],
                runtime={"generation": "1.5", "sampling": "2", "topup": "0.5"},
            ),
            5: make_run(5, [0.01], runtime={"generation": "3"}),
        }

        frame = runtime_frame(runs)

        assert list(frame.columns) == ["distance", *RUNTIME_PHASES, "runtime"]
        assert list(frame["runtime"]) == pytest.approx([4.0, 3.0])
        assert frame.loc[frame["distance"] == 5, "topup"].item() == 0.0
