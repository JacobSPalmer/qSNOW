from contextlib import contextmanager

import numpy as np
import pytest

from qsnow.experiments.profiling.experiment import ProfilingExp
from qsnow.experiments.profiling.runs import (
    RUNTIME_PHASES,
    ProfileRun,
    load_profile_runs,
    profile_label,
)
from qsnow.helpers import serialize
from qsnow.interface.chip import Chip
from qsnow.interface.codes.rsc import SCTile

DISTANCES = (3, 5)


class TestLoadProfileRuns:
    def test_one_run_per_distance(self, data_root):
        runs = load_profile_runs(DISTANCES, data_root)

        assert set(runs) == set(DISTANCES)
        assert all(isinstance(r, ProfileRun) for r in runs.values())

    def test_pairs_the_matching_experiment_and_results(self, data_root):
        runs = load_profile_runs(DISTANCES, data_root)

        for d, run in runs.items():
            assert run.experiment.tile.spec.distance == d
            assert run.lers.size == len(run.results.results)

    def test_restores_the_previous_data_dir(self, data_root):
        before = serialize.get_data_dir()

        load_profile_runs(DISTANCES, data_root)

        assert serialize.get_data_dir() == before

    def test_restores_the_data_dir_even_when_a_flake_is_missing(self, data_root):
        before = serialize.get_data_dir()

        with pytest.raises(FileNotFoundError):
            load_profile_runs([7], data_root)

        assert serialize.get_data_dir() == before

    def test_a_folder_with_two_sweeps_needs_a_label(self, tmp_path):
        _sweep_into(tmp_path, "alpha", 0.001)
        _sweep_into(tmp_path, "beta", 0.002)

        with pytest.raises(ValueError, match=r"alpha_d\*.*beta_d\*"):
            load_profile_runs([3], tmp_path)

        assert load_profile_runs([3], tmp_path, label="beta")[3].lers[0] == 0.002

    def test_a_label_only_matches_its_own_sweep(self, tmp_path):
        _sweep_into(tmp_path, "pilot", 0.001)
        _sweep_into(tmp_path, "pilot_x", 0.002)

        assert load_profile_runs([3], tmp_path, label="pilot")[3].lers[0] == 0.001

    def test_a_distance_inside_a_label_is_not_read_as_the_run_distance(self, tmp_path):
        _sweep_into(tmp_path, "pilot_d3_x", 0.001, distance=5)

        with pytest.raises(FileNotFoundError, match="No d3"):
            load_profile_runs([3], tmp_path)

    def test_sweeps_in_subfolders_are_not_searched(self, tmp_path):
        _sweep_into(tmp_path / "nested", "alpha", 0.001)

        with pytest.raises(FileNotFoundError):
            load_profile_runs([3], tmp_path)

    def test_results_come_from_the_experiments_own_reference(self, tmp_path):
        """A newer results flake beside the sweep belongs to another run."""
        exp = _sweep_into(tmp_path, "alpha", 0.001)
        exp.results = {
            loc: {"shots": 1_000, "errors": 9, "ler": 0.009} for loc in exp.results
        }
        with _root(tmp_path):
            serialize.export_results(exp, label=profile_label("beta", 3, exp.chip))

        assert load_profile_runs([3], tmp_path)[3].lers[0] == 0.001

    def test_an_experiment_without_results_on_disk_is_an_error(self, tmp_path):
        exp = _sweep_into(tmp_path, "alpha", 0.001)
        for ref in exp.results_refs:
            serialize.resolve_flake_ref(ref, exp.source).unlink()

        with pytest.raises(FileNotFoundError, match="references no results"):
            load_profile_runs([3], tmp_path)

    def test_omitting_directory_uses_the_configured_root(self, data_root):
        serialize.set_data_dir(data_root)
        try:
            assert set(load_profile_runs(DISTANCES)) == set(DISTANCES)
        finally:
            serialize.set_data_dir()


@contextmanager
def _root(path):
    serialize.set_data_dir(path)
    try:
        yield
    finally:
        serialize.set_data_dir()


def _sweep_into(root, label, ler, *, distance=3):
    """Save a one-placement profiling run under `root` as `ProfilingExp.sweep` names it."""
    exp = ProfilingExp(chip=Chip(10, 10), tile=SCTile(distance))
    exp.config["shots"] = 1_000
    exp.results = {
        exp.profile[0]: {"shots": 1_000, "errors": round(ler * 1_000), "ler": ler}
    }
    name = profile_label(label, distance, exp.chip)
    with _root(root):
        exp.save(label=name)
        exp.save_results(label=name)
    return exp


class TestProfileRun:
    def test_lers_use_the_stored_ler_key(self, data_root):
        run = load_profile_runs([3], data_root)[3]

        assert sorted(run.lers) == pytest.approx([0.001, 0.002, 0.003, 0.004])

    def test_lers_fall_back_to_errors_over_shots(self, tmp_path, save_sweep):
        serialize.set_data_dir(tmp_path / "legacy")
        try:
            save_sweep(3, [0.001, 0.002], shots=1_000, ler_key=False)
            run = load_profile_runs([3], tmp_path / "legacy")[3]

            assert sorted(run.lers) == pytest.approx([0.001, 0.002])
        finally:
            serialize.set_data_dir()

    def test_shots_come_from_the_run_config(self, data_root):
        assert load_profile_runs([3], data_root)[3].shots == 1_000

    def test_error_counts_are_raw_counts(self, data_root):
        run = load_profile_runs([3], data_root)[3]

        assert sorted(run.error_counts) == pytest.approx([1.0, 2.0, 3.0, 4.0])

    def test_values_selects_scope(self, data_root):
        run = load_profile_runs([3], data_root)[3]

        assert np.array_equal(run.values("ler"), run.lers)
        assert np.array_equal(run.values("errors"), run.error_counts)

    def test_ler_intervals_bracket_the_point_estimates(self, data_root):
        run = load_profile_runs([3], data_root)[3]

        low, high = run.ler_intervals()

        assert low.shape == high.shape == run.lers.shape
        assert np.all(low < run.lers)
        assert np.all(run.lers < high)

    def test_ler_intervals_narrow_with_more_confidence_given_up(self, data_root):
        run = load_profile_runs([3], data_root)[3]

        low95, high95 = run.ler_intervals()
        low68, high68 = run.ler_intervals(confidence=0.68)

        assert np.all(low68 > low95)
        assert np.all(high68 < high95)

    def test_ler_intervals_of_a_zero_error_placement(self, tmp_path, save_sweep):
        serialize.set_data_dir(tmp_path / "zeros")
        try:
            save_sweep(3, [0.0, 0.002], shots=1_000)
            run = load_profile_runs([3], tmp_path / "zeros")[3]
        finally:
            serialize.set_data_dir()

        low, high = run.ler_intervals()
        zero = np.flatnonzero(run.error_counts == 0)[0]

        assert low[zero] == 0.0
        # the rule of three: 0 events in N shots bounds the rate at ~3/N (95%)
        assert high[zero] == pytest.approx(3 / 1_000, rel=0.3)

    def test_stats_spread(self, data_root):
        s = load_profile_runs([3], data_root)[3].stats()

        assert s["n"] == 4
        assert s["range"] == pytest.approx(0.003)
        assert s["ratio"] == pytest.approx(4.0)
        assert s["zeros"] == 0

    def test_stats_ratio_is_inf_when_a_placement_saw_no_errors(
        self, tmp_path, save_sweep
    ):
        serialize.set_data_dir(tmp_path / "zeros")
        try:
            save_sweep(3, [0.0, 0.002])
            s = load_profile_runs([3], tmp_path / "zeros")[3].stats()
        finally:
            serialize.set_data_dir()

        assert s["ratio"] == float("inf")
        assert s["zeros"] >= 1

    def test_stats_on_a_single_placement_does_not_raise(self, tmp_path):
        serialize.set_data_dir(tmp_path / "single")
        try:
            exp = ProfilingExp(chip=Chip(10, 10), tile=SCTile(3))
            exp.config["shots"] = 100
            exp.results = {exp.profile[0]: {"shots": 100, "errors": 5, "ler": 0.05}}
            exp.save(label="profiling_d3")
            exp.save_results(label="profiling_d3")

            s = load_profile_runs([3], tmp_path / "single")[3].stats()
        finally:
            serialize.set_data_dir()

        assert s["n"] == 1
        assert s["stdev"] == 0.0

    def test_show_opens_the_experiment_view_with_this_runs_results(self, data_root):
        run = load_profile_runs([3], data_root)[3]
        seen = {}
        run.experiment.show = lambda results, **kw: seen.update(
            results=results, kwargs=kw
        )

        run.show()

        assert seen["results"] is run.results

    def test_show_threads_extra_styles_through(self, data_root):
        run = load_profile_runs([3], data_root)[3]
        seen = {}
        run.experiment.show = lambda results, **kw: seen.update(kw)
        styles = {"custom": object()}

        run.show(extra_styles=styles)

        assert seen["extra_styles"] is styles

    def test_chip_only_shows_the_chip_not_the_experiment(self, data_root):
        run = load_profile_runs([3], data_root)[3]
        called = []
        run.experiment.show = lambda *a, **k: called.append("experiment")
        run.chip.show = lambda **kw: called.append(("chip", kw.get("interactive")))

        run.show(chip_only=True)

        assert called == [("chip", True)]

    def test_show_falls_back_to_the_chip_when_the_experiment_has_no_view(
        self, data_root
    ):
        run = load_profile_runs([3], data_root)[3]
        called = []

        def unimplemented(*a, **k):
            raise NotImplementedError

        run.experiment.show = unimplemented
        run.chip.show = lambda **kw: called.append("chip")

        run.show()

        assert called == ["chip"]

    def test_export_passes_the_results_alongside_the_experiment(
        self, data_root, tmp_path
    ):
        run = load_profile_runs([3], data_root)[3]
        out = tmp_path / "exp.html"

        written = run.export(out, include_plotlyjs="cdn")

        assert written == out
        assert out.stat().st_size > 0

    def test_export_chip_only_writes_the_chip_page(self, data_root, tmp_path):
        run = load_profile_runs([3], data_root)[3]
        out = tmp_path / "chip.html"

        written = run.export(out, chip_only=True, include_plotlyjs="cdn")

        assert written == out
        assert out.stat().st_size > 0

    def test_chip_raises_when_the_experiment_has_none(self):
        from qsnow.experiments.experiment import Experiment, ExperimentResults

        run = ProfileRun(
            distance=3,
            experiment=Experiment(),
            results=ExperimentResults(experiment_ref=None, run_config={}, results={}),
        )

        with pytest.raises(AttributeError, match="no chip"):
            run.chip


class TestProfileNames:
    def test_label_names_the_sweep_distance_and_chip_size(self):
        assert profile_label("Quilt", 3, Chip(5, 4)) == "Quilt_d3_5x4"

    def test_without_a_sweep_label_the_name_starts_at_the_distance(self):
        assert profile_label("", 7, Chip(5, 5)) == "d7_5x5"


class TestRuntimes:
    def test_a_run_without_recorded_timings_reads_zero_for_every_phase(self, data_root):
        run = load_profile_runs([3], data_root)[3]

        assert run.runtimes() == {phase: 0.0 for phase in RUNTIME_PHASES}
        assert run.stats()["runtime"] == 0.0

    def test_recorded_timings_are_read_per_phase_and_summed_in_stats(self, chip):
        swept = ProfilingExp.sweep(chip, [SCTile(3)], save=False, **_QUICK)
        run = swept[3]

        assert set(run.runtimes()) == set(RUNTIME_PHASES)
        assert run.runtimes()["generation"] > 0
        assert run.stats()["runtime"] == pytest.approx(sum(run.runtimes().values()))


# Enough to exercise the sampler without spending time on statistics.
_QUICK = {"shots": 10, "max_errors": 10, "min_errors": 0}


class TestSweep:
    def test_one_run_per_tile_keyed_by_distance(self, lg_chip):
        swept = ProfilingExp.sweep(
            lg_chip, [SCTile(3), SCTile(5)], save=False, **_QUICK
        )

        assert set(swept) == {3, 5}
        assert all(isinstance(r, ProfileRun) for r in swept.values())
        assert all(r.lers.size == len(r.experiment.profile) for r in swept.values())

    def test_a_saved_sweep_reloads_as_the_same_runs(self, lg_chip, tmp_path):
        swept = ProfilingExp.sweep(
            lg_chip, [SCTile(3), SCTile(5)], label="Quilt", directory=tmp_path, **_QUICK
        )
        loaded = load_profile_runs([3, 5], tmp_path)

        for d in (3, 5):
            assert loaded[d].results.results == swept[d].results.results
            assert loaded[d].results.experiment_ref == swept[d].results.experiment_ref

    def test_flakes_are_saved_under_the_profile_label(self, chip, tmp_path):
        ProfilingExp.sweep(
            chip, [SCTile(3)], label="Quilt", directory=tmp_path, **_QUICK
        )

        names = [p.name for p in tmp_path.rglob("*.flake")]
        assert any(n.startswith("experiment_Quilt_d3_5x5_") for n in names)
        assert any(n.startswith("results_Quilt_d3_5x5_") for n in names)

    def test_each_experiment_is_named_by_the_profile_label(self, chip):
        swept = ProfilingExp.sweep(
            chip, [SCTile(3)], label="Quilt", save=False, **_QUICK
        )

        assert swept[3].experiment.tag.name == profile_label("Quilt", 3, chip)

    def test_a_labelled_sweep_reloads_by_its_label_beside_another(
        self, lg_chip, tmp_path
    ):
        for label in ("Quilt", "Grid"):
            ProfilingExp.sweep(
                lg_chip, [SCTile(3)], label=label, directory=tmp_path, **_QUICK
            )

        loaded = load_profile_runs([3], tmp_path, label="Quilt")

        assert loaded[3].experiment.tag.name == profile_label("Quilt", 3, lg_chip)

    def test_the_data_root_is_left_as_it_was(self, chip, tmp_path):
        before = serialize.get_data_dir()

        ProfilingExp.sweep(chip, [SCTile(3)], directory=tmp_path, **_QUICK)

        assert serialize.get_data_dir() == before

    def test_an_unsaved_sweep_writes_nothing(self, chip, tmp_path):
        ProfilingExp.sweep(chip, [SCTile(3)], directory=tmp_path, save=False, **_QUICK)

        assert not list(tmp_path.rglob("*.flake"))

    def test_the_callers_chip_is_left_untouched(self, chip):
        ProfilingExp.sweep(chip, [SCTile(3)], save=False, **_QUICK)

        assert chip.tiles == []

    def test_a_tile_without_a_distance_is_rejected(self, chip, logical_tile):
        with pytest.raises(ValueError, match="distance"):
            ProfilingExp.sweep(chip, [logical_tile], save=False, **_QUICK)

    def test_two_tiles_of_one_distance_are_rejected(self, lg_chip):
        with pytest.raises(ValueError, match="distance"):
            ProfilingExp.sweep(lg_chip, [SCTile(3), SCTile(3)], save=False, **_QUICK)
