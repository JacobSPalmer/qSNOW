import json
import os
from pathlib import Path
from statistics import mean

import pytest

from qsnow.experiments.experiment import Experiment, ExperimentResults
from qsnow.helpers import paths
from qsnow.helpers.serialize import (
    export_flake,
    from_dict,
    import_flake,
    import_latest,
    list_exports,
    set_data_dir,
    to_dict,
)
from qsnow.interface.chip import Chip, LogicalTile
from qsnow.interface.codes.rsc import SCTile
from qsnow.interface.lattice import CHECKERBOARD, SQUARE
from qsnow.interface.noise import (
    NormalContour,
    RandomGaussian,
    RandomUniform,
    SkewContour,
    Uniform,
)
from qsnow.interface.quilt import QuiltedChip
from qsnow.interface.rules import InjectionRule, Ruleset, Source


@pytest.fixture
def data_dir(tmp_path):
    set_data_dir(tmp_path / "data")
    yield tmp_path / "data"
    set_data_dir()  # restore repo-root default


def _as_legacy(data, version):
    """Restamp an export the way flakes before v0.9.0 were: a single integer version."""
    data.pop("written_by", None)
    data["format_version"] = version
    return data


class TestTileRoundTrip:
    def test_unplaced_tile_round_trips(self, logical_tile):
        restored = from_dict(to_dict(logical_tile))

        assert isinstance(restored, LogicalTile)
        assert str(restored.base_circuit) == str(logical_tile.base_circuit)
        assert restored.origin == logical_tile.origin
        assert restored.length == logical_tile.length
        assert restored.height == logical_tile.height

    def test_tag_round_trips(self, logical_tile):
        logical_tile.tag.name = "my_tile"
        logical_tile.tag.metadata = {"note": "hello"}

        restored = from_dict(to_dict(logical_tile))

        assert restored.tag.name == "my_tile"
        assert restored.tag.metadata == {"note": "hello"}

    def test_ruleset_round_trips(self):
        tile = SCTile(distance=3)
        restored = from_dict(to_dict(tile))

        assert repr(restored._ruleset) == repr(tile._ruleset)

    def test_custom_ruleset_survives_subclass_import(self):
        # regression: the SCTile importer rebuilt from generator args and ignored
        # the exported ruleset, so any non-default ruleset came back as SI1000
        tile = SCTile(distance=3)
        tile.ruleset = Ruleset(
            [InjectionRule("H", "any", before=[], after=[], name="custom")]
        )
        restored = from_dict(to_dict(tile))

        assert isinstance(restored, SCTile)
        assert [r.name for r in restored.ruleset.rules] == ["custom"]
        assert repr(restored.ruleset) == repr(tile.ruleset)

    def test_custom_source_warns_on_export(self):
        tile = SCTile(distance=3)
        tile.ruleset.add_source(Source("always_half", lambda t, q, c: 0.5))

        with pytest.warns(UserWarning, match="always_half"):
            to_dict(tile)

    def test_sc_tile_restores_subclass(self):
        tile = SCTile(distance=3, rounds=2, task="memory_x")
        restored = from_dict(to_dict(tile))

        assert isinstance(restored, SCTile)
        assert restored.spec.distance == 3
        assert restored.spec.rounds == 2
        assert str(restored.base_circuit) == str(tile.base_circuit)


class TestChipRoundTrip:
    def test_empty_chip_round_trips(self, chip):
        chip.generate_random_noise()
        restored = from_dict(to_dict(chip))

        assert isinstance(restored, Chip)
        assert restored.length == chip.length
        assert restored.height == chip.height
        assert {c: q.noise.p for c, q in restored.grid.items()} == {
            c: q.noise.p for c, q in chip.grid.items()
        }

    def test_chip_with_tile_restores_placement_and_statuses(self, chip):
        chip.generate_random_noise()
        tile = SCTile(distance=3)
        assert chip.add_tile(tile, (2, 2)) is True

        restored = from_dict(to_dict(chip))

        assert len(restored.tiles) == 1
        assert restored.tiles[0].origin == (2, 2)
        assert {c: (q.status, q.type) for c, q in restored.grid.items()} == {
            c: (q.status, q.type) for c, q in chip.grid.items()
        }

    def test_placed_tile_circuit_matches_after_reimport(self, chip):
        chip.generate_random_noise()
        tile = SCTile(distance=3)
        chip.add_tile(tile, (0, 0))

        restored = from_dict(to_dict(chip))

        assert str(restored.tiles[0].circuit) == str(chip.tiles[0].circuit)

    def test_square_lattice_chip_round_trips(self, square_chip, dense_circuit):
        square_chip.generate_random_noise()
        tile = LogicalTile(dense_circuit, lattice=SQUARE)
        assert square_chip.add_tile(tile, (1, 0)) is True

        restored = from_dict(to_dict(square_chip))

        assert restored.lattice == SQUARE
        assert (restored.length, restored.height) == (5, 5)
        assert len(restored.qubits) == 25
        assert restored.tiles[0].origin == (1, 0)
        assert restored.tiles[0].lattice == SQUARE
        assert {c: q.noise.p for c, q in restored.grid.items()} == {
            c: q.noise.p for c, q in square_chip.grid.items()
        }


@pytest.fixture
def quilt() -> QuiltedChip:
    """Two 5x5 modules side by side with contour site noise and their own seam rates."""
    quilt = QuiltedChip({(0, 0): Chip(5, 5), (10, 0): Chip(5, 5)})
    quilt.generate_noise(NormalContour(0.01, 0.003, seed=3))
    quilt.generate_seam_noise(Uniform(0.02))
    return quilt


def _rates(chip: Chip):
    """Every qubit and coupler rate on `chip`, keyed by coordinate / endpoint pair."""
    return (
        {c: q.noise.p for c, q in chip.grid.items()},
        {k: n.p for k, n in chip.coupler_map.items()},
    )


class TestQuiltRoundTrip:
    def test_quilt_round_trips_as_a_quilt(self, quilt):
        restored = from_dict(to_dict(quilt))

        assert isinstance(restored, QuiltedChip)
        assert list(restored.module_map) == [(0, 0), (10, 0)]
        assert all(type(o[0]) is int for o in restored.module_map)
        assert [m.unit_dims for m in restored.modules] == [(5, 5), (5, 5)]
        assert restored.lattice == quilt.lattice
        assert _rates(restored) == _rates(quilt)
        assert restored.seam_map == quilt.seam_map

    def test_hand_set_seam_is_not_re_derived(self, quilt):
        quilt.coupler((9, 1), (10, 0)).noise.p = 0.05

        restored = from_dict(to_dict(quilt))

        assert restored.coupler((9, 1), (10, 0)).noise.p == 0.05

    def test_tile_across_the_seam_restores_placement_and_statuses(self, quilt):
        assert quilt.add_tile(SCTile(distance=3), (8, 0))

        restored = from_dict(to_dict(quilt))

        assert [t.origin for t in restored.tiles] == [(8, 0)]
        assert {c: (q.status, q.type) for c, q in restored.grid.items()} == {
            c: (q.status, q.type) for c, q in quilt.grid.items()
        }
        for offset, module in restored.module_map.items():
            assert [q.status for q in module.qubits] == [
                q.status for q in quilt.module_map[offset].qubits
            ]

    def test_placed_tile_circuit_matches_after_reimport(self, quilt):
        quilt.add_tile(SCTile(distance=3), (8, 0))

        restored = from_dict(to_dict(quilt))

        assert str(restored.tiles[0].circuit) == str(quilt.tiles[0].circuit)

    def test_tag_and_spec_round_trip(self, quilt):
        quilt.tag.name = "two-module quilt"
        quilt.module_map[(10, 0)].tag.name = "right module"

        restored = from_dict(to_dict(quilt))

        assert restored.tag.name == "two-module quilt"
        assert restored.module_map[(10, 0)].tag.name == "right module"
        assert restored.spec.noise_model == quilt.spec.noise_model

    def test_l_shaped_quilt_keeps_its_hole(self):
        quilt = QuiltedChip(
            {(0, 0): Chip(4, 4), (0, 8): Chip(4, 4), (8, 8): Chip(4, 4)}
        )

        restored = from_dict(to_dict(quilt))

        assert set(restored.grid) == set(quilt.grid)
        assert set(restored.coupler_map) == set(quilt.coupler_map)

    def test_export_names_it_a_quilt_and_import_rebuilds_one(self, data_dir, quilt):
        path = export_flake(quilt)

        assert path.parent == data_dir / "chips"
        assert path.name.startswith("quilt_10x5_")
        assert isinstance(import_flake(path), QuiltedChip)

    def test_profiling_exp_on_a_quilt_keeps_the_quilt(self, quilt):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=quilt, tile=SCTile(distance=3))

        restored = from_dict(to_dict(exp))

        assert isinstance(restored.chip, QuiltedChip)
        assert restored.chip.seam_map == exp.chip.seam_map
        assert restored.profile == exp.profile


class TestExperimentRoundTrip:
    def test_profiling_exp_round_trips(self, chip):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        chip.generate_random_noise()
        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        exp.desc = "profiling on a 5x5 chip"

        restored = from_dict(to_dict(exp))

        assert isinstance(restored, ProfilingExp)
        assert restored.desc == "profiling on a 5x5 chip"
        assert restored.profile == exp.profile
        assert {c: q.noise.p for c, q in restored.chip.grid.items()} == {
            c: q.noise.p for c, q in chip.grid.items()
        }

    def test_profiling_profile_survives_json_round_trip(self, chip):
        # to_dict/from_dict alone keeps tuples in memory; only a real JSON
        # round-trip (as in export_flake/import_flake) degrades Coords to lists
        import json

        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))

        restored = from_dict(json.loads(json.dumps(to_dict(exp))))

        assert restored.profile == exp.profile
        assert all(isinstance(loc, tuple) for loc in restored.profile)

    def test_profiling_payload_nests_under_experiment_headings(self, chip):
        from qsnow.experiments.experiment import Experiment
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        assert isinstance(exp, Experiment)

        data = to_dict(exp)

        assert set(data.keys()) == {
            "__qsnow__",
            "format_version",
            "written_by",
            "tag",
            "config",
            "results_refs",
            "exp",
        }
        assert set(data["exp"].keys()) == {"chip", "tile", "profile"}

    def test_generic_experiment_round_trips(self):
        from qsnow.experiments.experiment import Experiment

        exp = Experiment(desc="a note", shots=1000, decoder="pymatching")
        restored = from_dict(to_dict(exp))

        assert isinstance(restored, Experiment)
        assert restored.desc == "a note"
        assert restored.config == {"shots": 1000, "decoder": "pymatching"}


class TestTagAnnotations:
    def test_chip_tag_round_trips(self, chip):
        chip.tag.name = "baseline"
        chip.tag.desc = "5x5 chip for BAD sweeps"
        chip.tag.metadata = {"campaign": 1}

        restored = from_dict(to_dict(chip))

        assert restored.tag.name == "baseline"
        assert restored.tag.desc == "5x5 chip for BAD sweeps"
        assert restored.tag.metadata == {"campaign": 1}

    def test_tile_tag_desc_round_trips(self):
        tile = SCTile(distance=3)
        tile.tag.desc = "d3 memory-z tile"

        restored = from_dict(to_dict(tile))

        assert restored.tag.desc == "d3 memory-z tile"

    def test_export_json_desc_persists_through_reimport(self, data_dir, chip):
        path = export_flake(chip, desc="written at export time")

        restored = import_flake(path)

        assert chip.tag.desc == "written at export time"
        assert restored.tag.desc == "written at export time"

    def test_experiment_desc_lives_on_tag(self, chip):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        exp.desc = "via the property"

        assert exp.tag.desc == "via the property"
        assert from_dict(to_dict(exp)).desc == "via the property"

    def test_summarize_exports_maps_paths_to_descs(self, data_dir, chip):
        from qsnow.helpers.serialize import summarize_exports

        chip_path = export_flake(chip, desc="a described chip")
        tile_path = export_flake(SCTile(distance=3))

        summary = summarize_exports()

        assert summary[chip_path] == "a described chip"
        assert summary[tile_path] is None


class TestResultsFlow:
    def test_save_run_save_results_round_trip(self, data_dir, chip):
        from qsnow.experiments.experiment import ExperimentResults
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        setup_path = exp.save()
        assert exp.source == setup_path

        # reimport the setup, fake a run, save its results separately
        restored = import_flake(setup_path)
        assert restored.source == setup_path
        restored.results = {(0.0, 0.0): {"ler": 0.001, "shots": 1000}}
        restored.config.update(shots=1000, max_errors=100)
        results_path = restored.save_results()

        record = import_flake(results_path)

        assert isinstance(record, ExperimentResults)
        assert record.experiment_ref == setup_path.name
        assert record.results == {(0, 0): {"ler": 0.001, "shots": 1000}}
        assert record.run_config["shots"] == 1000
        # the setup file itself was never replaced by the results export
        assert results_path != setup_path

    def test_sampling_settings_persist_to_both_flakes(self, data_dir, chip):
        """Every knob the sampler ran with -- including the error floor and the
        top-up ceiling -- has to survive into the setup flake *and* the results
        flake, so a stored error rate can be read back with the sampling effort
        that produced it."""
        import json

        from qsnow.experiments.sampling import ErrorFloorSampler
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        # sourced from the sampler itself, so this breaks if run_config drops a key
        exp.config.update(
            **ErrorFloorSampler(
                shots=1_000, min_errors=3, max_topup_shots=5_000
            ).run_config()
        )
        exp.results = {(0, 0): {"ler": 0.001, "shots": 1000, "errors": 1}}

        setup_path = exp.save()
        results_path = exp.save_results()

        setup_config = json.loads(setup_path.read_text())["config"]
        results_config = json.loads(results_path.read_text())["run_config"]

        for config in (
            setup_config,
            results_config,
            import_flake(results_path).run_config,
        ):
            assert config["min_errors"] == 3
            assert config["max_topup_shots"] == 5_000
            assert config["shots"] == 1_000

    def test_disabled_error_floor_persists_as_no_ceiling(self, data_dir, chip):
        from qsnow.experiments.sampling import ErrorFloorSampler
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        exp.config.update(**ErrorFloorSampler(shots=1_000, min_errors=0).run_config())
        exp.results = {(0, 0): {"ler": 0.0, "shots": 1000, "errors": 0}}
        exp.save()

        record = import_flake(exp.save_results())

        assert record.run_config["min_errors"] == 0
        assert record.run_config["max_topup_shots"] is None

    def test_save_with_desc_updates_description(self, data_dir, chip):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        path = exp.save(desc="testing desc at save time")

        assert exp.desc == "testing desc at save time"
        assert import_flake(path).desc == "testing desc at save time"

    def test_save_results_backlinks_saved_setup(self, data_dir, chip):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        setup_path = exp.save()
        exp.results = {(0.0, 0.0): {"ler": 0.001}}
        results_path = exp.save_results()

        assert exp.results_refs == [results_path.name]
        # the additive re-export refreshed the on-disk setup's refs
        assert import_flake(setup_path).results_refs == [results_path.name]

    def test_save_results_without_saved_setup_warns(self, data_dir, chip):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        exp.results = {(0.0, 0.0): {"ler": 0.001}}

        with pytest.warns(UserWarning, match="call exp.save"):
            results_path = exp.save_results()

        assert import_flake(results_path).experiment_ref is None


class TestResultsLinkage:
    """A setup flake and its results flakes name each other relative to their own
    locations, so the link survives any working directory and a moved data folder."""

    @staticmethod
    def _saved_pair(chip):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        exp.results = {(0, 0): {"ler": 0.001, "shots": 1000, "errors": 1}}
        setup_path = exp.save()
        results_path = exp.save_results()
        return exp, setup_path, results_path

    def test_reimported_setup_carries_its_results_from_any_cwd(
        self, data_dir, chip, tmp_path, monkeypatch
    ):
        # regression: refs were bare filenames resolved against the cwd, so a setup
        # imported from anywhere but the data folder silently came back with no results
        exp, setup_path, _ = self._saved_pair(chip)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        assert import_flake(setup_path).results == exp.results

    def test_moved_data_folder_keeps_the_pair_linked(self, data_dir, chip, tmp_path):
        import shutil

        exp, setup_path, _ = self._saved_pair(chip)
        moved = shutil.move(str(data_dir), str(tmp_path / "archive"))
        set_data_dir(tmp_path / "unrelated")

        restored = import_flake(Path(moved) / "experiments" / setup_path.name)

        assert restored.results == exp.results

    def test_newest_results_flake_wins(self, data_dir, chip):
        exp, setup_path, _ = self._saved_pair(chip)
        exp.results = {(0, 0): {"ler": 0.5, "shots": 10, "errors": 5}}
        exp.save_results(path=data_dir / "experiments" / "results_later.flake")

        assert import_flake(setup_path).results == exp.results

    def test_bare_filename_refs_from_older_flakes_resolve_beside_the_setup(
        self, data_dir, chip
    ):
        # pre-fix setups recorded only the filename; that is the sibling-relative
        # form, so it resolves without a migration
        exp, setup_path, results_path = self._saved_pair(chip)
        assert exp.results_refs == [results_path.name]

        assert import_flake(setup_path).results == exp.results

    def test_results_flake_names_its_setup_relative_to_itself(self, data_dir, chip):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        exp.results = {(0, 0): {"ler": 0.001}}
        setup_path = exp.save()
        results_path = exp.save_results(
            path=data_dir / "experiments" / "runs" / "r.flake"
        )

        record = import_flake(results_path)

        assert record.experiment_ref == f"../{setup_path.name}"
        assert exp.results_refs == ["runs/r.flake"]

    def test_missing_results_flake_leaves_results_empty(self, data_dir, chip):
        exp, setup_path, results_path = self._saved_pair(chip)
        results_path.unlink()

        assert import_flake(setup_path).results == {}

    def test_flake_ref_round_trips(self, tmp_path):
        from qsnow.helpers.paths import flake_ref, resolve_flake_ref

        referrer = tmp_path / "experiments" / "setup.flake"
        target = tmp_path / "experiments" / "runs" / "r.flake"

        assert flake_ref(target, referrer) == "runs/r.flake"
        assert resolve_flake_ref(flake_ref(target, referrer), referrer) == target
        # nothing to be relative to: the absolute path is the only thing that resolves
        assert Path(flake_ref(target, None)).is_absolute()
        assert resolve_flake_ref(flake_ref(target, None), None) == target.resolve()


def test_get_timestamp_honours_its_format():
    from qsnow.helpers.paths import get_timestamp

    # regression: the argument was accepted and ignored
    assert len(get_timestamp("%Y")) == 4


class TestJsonFileRoundTrip:
    def test_export_import_json_file(self, tmp_path, chip):
        chip.generate_random_noise()
        chip.add_tile(SCTile(distance=3), (2, 2))

        path = export_flake(chip, tmp_path / "chip.flake")
        restored = import_flake(path)

        assert isinstance(restored, Chip)
        assert str(restored.tiles[0].circuit) == str(chip.tiles[0].circuit)

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError):
            from_dict({"not_qsnow": True})


class TestAutoOrganization:
    def test_auto_paths_by_kind(self, data_dir, chip):
        tile = SCTile(distance=3)

        chip_path = export_flake(chip)
        tile_path = export_flake(tile)

        assert chip_path.parent == data_dir / "chips"
        assert chip_path.name.startswith("chip_5x5_")
        assert tile_path.parent == data_dir / "tiles"
        assert tile_path.name.startswith("tile_rsc_memory_z_d3_")

    def test_custom_label_keeps_obj_name_prefix(self, data_dir, chip):
        path = export_flake(chip, label="baseline")
        assert path.name.startswith("chip_baseline_")

    def test_import_latest_finds_newest(self, data_dir, chip):
        first = export_flake(chip, label="run")
        chip.generate_random_noise()
        export_flake(chip, label="run")
        import os

        os.utime(first, (0, 0))  # force distinct mtimes

        restored = import_latest("chip_run")

        assert {c: q.noise.p for c, q in restored.grid.items()} == {
            c: q.noise.p for c, q in chip.grid.items()
        }

    def test_list_exports_filters_by_kind_and_pattern(self, data_dir, chip):
        export_flake(chip)
        export_flake(SCTile(distance=3))

        assert len(list_exports()) == 2
        assert len(list_exports(kind="tiles")) == 1
        assert len(list_exports("chip*")) == 1

    def test_label_only_pattern_falls_back_to_substring_match(self, data_dir, chip):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        exp.save(label="d3-20x20chip")

        # filename starts with "experiment_", but the bare label still matches
        restored = import_latest("d3-20x20chip", kind="experiments")

        assert isinstance(restored, ProfilingExp)

    def test_import_latest_missing_raises(self, data_dir):
        with pytest.raises(FileNotFoundError):
            import_latest("nonexistent")


class TestFormatVersioning:
    FIXTURES = Path(__file__).parent / "fixtures"

    def test_v1_chip_golden_file_imports(self):
        chip = import_flake(self.FIXTURES / "chip_v1.flake")

        assert isinstance(chip, Chip)
        assert (chip.length, chip.height) == (10, 10)
        assert len(chip.tiles) == 1
        assert chip.tiles[0].origin == (2, 2)

    def test_v1_chip_predates_lattices_and_migrates_to_checkerboard(self):
        chip = import_flake(self.FIXTURES / "chip_v1.flake")

        assert chip.lattice == CHECKERBOARD
        assert chip.unit_dims == (5, 5)
        assert len(chip.qubits) == 50

    def test_v1_tile_golden_file_imports(self):
        tile = import_flake(self.FIXTURES / "tile_v1.flake")

        assert isinstance(tile, SCTile)
        assert tile.spec.distance == 3
        assert tile.spec.rounds == 2
        assert tile.lattice == CHECKERBOARD

    def test_nested_chip_and_tile_migrate_independently(self, chip):
        """Nested objects stamp and migrate their own format_version, so a v1
        experiment's chip/tile upgrade without the experiment migration touching them."""
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = ProfilingExp(chip=chip, tile=SCTile(distance=3))
        data = to_dict(exp)

        # rewind the nested payloads to their pre-lattice v1 shape
        for nested in (data["exp"]["chip"], data["exp"]["tile"]):
            _as_legacy(nested, 1)
            del nested["lattice"]

        restored = from_dict(data)

        assert restored.chip.lattice == CHECKERBOARD
        assert restored.tile.lattice == CHECKERBOARD

    def test_v2_square_chip_golden_file_imports(self):
        chip = import_flake(self.FIXTURES / "chip_square_v2.flake")

        assert chip.lattice == SQUARE
        assert chip.unit_dims == (6, 6)
        assert (chip.length, chip.height) == (6, 6)
        assert len(chip.qubits) == 36
        assert chip.tiles[0].origin == (1, 2)
        assert chip.tiles[0].lattice == SQUARE

    def test_v1_experiment_golden_file_imports(self):
        exp = import_flake(self.FIXTURES / "experiment_v1.flake")

        assert exp.config == {"shots": 1000, "decoder": "pymatching"}

    def test_missing_version_defaults_to_v1(self, chip):
        data = to_dict(chip)
        del data["format_version"]

        restored = from_dict(data)

        assert isinstance(restored, Chip)

    def test_v7_square_packing_experiment_imports_as_profiling_exp(self):
        """v0.8.0 renamed `SquarePackingExp` to `ProfilingExp`; setups saved under the
        old name must still load."""
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = import_flake(self.FIXTURES / "experiment_v7.flake")

        assert isinstance(exp, ProfilingExp)
        assert exp.profile == [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)]
        assert exp.chip.unit_dims == (5, 5)
        assert exp.tile.spec.distance == 3

    def test_v0_9_0_chip_golden_file_imports(self):
        chip = import_flake(self.FIXTURES / "chip_v0.9.0.flake")

        assert isinstance(chip, Chip)

    def test_v0_10_0_quilt_golden_file_imports(self):
        quilt = import_flake(self.FIXTURES / "quilt_v0.10.0.flake")

        assert isinstance(quilt, QuiltedChip)
        assert list(quilt.module_map) == [(0, 0), (10, 0)]
        assert quilt.module_map[(10, 0)].tag.name == "right module"
        assert quilt.coupler((9, 1), (10, 0)).noise.p == 0.05
        assert {c.noise.p for c in quilt.seam_couplers} == {0.02, 0.05}
        assert [t.origin for t in quilt.tiles] == [(8, 0)]

    def test_v0_10_0_tile_golden_file_imports(self):
        tile = import_flake(self.FIXTURES / "tile_v0.10.0.flake")

        assert isinstance(tile, SCTile)
        assert tile.spec.distance == 3
        assert tile.tag.desc == "golden fixture for format v0.10.0"

    def test_v0_10_0_profiling_experiment_golden_file_imports(self):
        from qsnow.experiments.profiling.experiment import ProfilingExp

        exp = import_flake(self.FIXTURES / "experiment_v0.10.0.flake")

        assert isinstance(exp, ProfilingExp)
        assert exp.profile == [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)]
        assert exp.chip.spec.noise_model == NormalContour(0.01, 0.003, seed=3)
        assert exp.config == {"shots": 1000}

    def test_v0_9_0_experiment_results_golden_file_imports(self):
        record = import_flake(self.FIXTURES / "experimentresults_v0.9.0.flake")

        assert isinstance(record, ExperimentResults)
        assert record.run_config == {"shots": 50000, "max_errors": 5000}


class TestCouplerRoundTrip:
    def test_coupler_rates_survive_a_round_trip(self, chip):
        chip.generate_random_noise()
        chip.coupler((0, 0), (1, 1)).noise.p = 0.2

        restored = from_dict(to_dict(chip))

        assert {e: n.p for e, n in restored.coupler_map.items()} == {
            e: n.p for e, n in chip.coupler_map.items()
        }

    def test_a_hand_set_coupler_is_not_re_derived_on_import(self, chip):
        """The override must survive, not be recomputed from its endpoints."""
        chip.generate_uniform_noise(0.01)
        chip.coupler((0, 0), (1, 1)).noise.p = 0.2

        restored = from_dict(to_dict(chip))

        assert restored.coupler((0, 0), (1, 1)).noise.p == 0.2

    def test_channel_rule_source_round_trips(self, chip):
        chip.add_tile(SCTile(distance=3), (2, 2))

        restored = from_dict(to_dict(chip))
        cx_rule = next(
            r for r in restored.tiles[0].ruleset.rules if r.operation == "CX"
        )

        assert cx_rule.after[0].source == "coupler"


class TestChipSpecRoundTrip:
    def test_noise_model_and_coupler_mode_round_trip(self, chip):
        chip.generate_gaussian_noise(mean=0.01, deviation=0.002, seed=7)
        chip.derive_coupler_noise("max")

        restored = from_dict(to_dict(chip))

        assert restored.spec.noise_model == RandomGaussian(0.01, 0.002, seed=7)
        assert restored.spec.coupler_mode == "max"
        assert restored.has_independent_couplers is False

    def test_coupler_model_round_trips_with_its_rates(self, chip):
        chip.generate_noise(SkewContour(0.01, 0.003, 1.5, seed=3))
        chip.generate_coupler_noise(
            SkewContour(0.05, 0.01, 1.0, seed=4), correlation=0.6
        )

        restored = from_dict(to_dict(chip))

        assert restored.spec.coupler_model == SkewContour(0.05, 0.01, 1.0, seed=4)
        assert restored.spec.coupler_correlation == 0.6
        assert {e: n.p for e, n in restored.coupler_map.items()} == {
            e: n.p for e, n in chip.coupler_map.items()
        }
        assert restored.has_independent_couplers

    def test_spec_is_not_written_into_tag_metadata(self, chip):
        chip.generate_uniform_noise(0.01)

        data = to_dict(chip)

        assert "noise_model" not in data["tag"]["metadata"]
        assert data["spec"]["noise_model"] == {"name": "uniform homogeneous", "p": 0.01}

    def test_pre_v4_chip_derives_couplers_with_its_migrated_mode(self, chip):
        chip.generate_uniform_noise(0.01)
        chip.derive_coupler_noise("max")
        data = to_dict(chip)
        # rewrite as a v3 export: record in metadata, no spec, no coupler map
        _as_legacy(data, 3)
        del data["spec"]
        data["couplers"] = {}
        data["tag"]["metadata"]["noise_model"] = {
            "name": "uniform homogeneous",
            "p": 0.01,
        }
        data["tag"]["metadata"]["coupler_model"] = {"name": "derived", "mode": "max"}

        restored = from_dict(data)

        assert restored.spec.coupler_mode == "max"
        assert restored.has_independent_couplers is False


class TestCouplerFormatVersioning:
    FIXTURES = Path(__file__).parent / "fixtures"

    def test_v4_golden_file_imports_with_its_spec(self):
        chip = import_flake(self.FIXTURES / "chip_v4.flake")

        assert chip.spec.noise_model == RandomGaussian(0.01, 0.002, seed=7)
        assert chip.spec.coupler_mode == "max"
        assert chip.coupler((0, 0), (1, 1)).noise.p == 0.2
        assert chip.tag.metadata == {"note": "a human-only annotation"}

    def test_v4_chip_has_no_coupler_model(self):
        """v4 predates the coupler generator; its couplers were derived or hand-set."""
        chip = import_flake(self.FIXTURES / "chip_v4.flake")

        assert chip.spec.coupler_model is None

    def test_v5_correlated_contour_migrates_to_a_skew_contour_with_a_correlation(self):
        """v5 recorded the coupler generator as "correlated contour" with the
        correlation inside its params; v6 is `SkewContour` plus `coupler_correlation`."""
        chip = import_flake(self.FIXTURES / "chip_v5.flake")

        assert chip.spec.noise_model == SkewContour(0.01, 0.003, 1.5, seed=3)
        assert chip.spec.coupler_model == SkewContour(0.05, 0.01, 1.0, seed=4)
        assert chip.spec.coupler_correlation == 0.6
        assert chip.has_independent_couplers

    def test_v5_uniform_random_record_renames_range_to_bounds(self, chip):
        chip.generate_uniform_noise(0.01)
        data = to_dict(chip)
        _as_legacy(data, 5)
        data["spec"]["noise_model"] = {
            "name": "uniform random",
            "range": [0.01, 0.05],
            "seed": 1,
        }
        del data["spec"]["coupler_correlation"]

        restored = from_dict(data)

        assert restored.spec.noise_model == RandomUniform((0.01, 0.05), seed=1)
        assert restored.spec.coupler_correlation is None

    def test_v6_golden_file_imports_with_its_distributions(self):
        chip = import_flake(self.FIXTURES / "chip_v6.flake")

        assert chip.spec.noise_model == SkewContour(0.01, 0.003, 1.5, seed=3)
        assert chip.spec.coupler_model == SkewContour(0.05, 0.01, 1.0, seed=4)
        assert chip.spec.coupler_correlation == 0.6
        assert chip.tag.metadata == {"note": "a human-only annotation"}
        assert chip.has_independent_couplers

    def test_v6_derived_contour_record_renames_to_normal_contour(self):
        """v7 matched the record to its class: `NormalContour` was stored as
        "derived contour", which read as a coupler derivation mode."""
        chip = import_flake(self.FIXTURES / "chip_v6.flake")
        data = to_dict(chip)
        _as_legacy(data, 6)
        data["spec"]["noise_model"] = {
            "name": "derived contour",
            "mean": 0.01,
            "deviation": 0.003,
            "slope": 5,
            "seed": 3,
        }

        restored = from_dict(data)

        assert restored.spec.noise_model == NormalContour(0.01, 0.003, seed=3)

    def test_v6_derived_contour_coupler_record_migrates_too(self):
        """The rename lands on whichever record held it, sites or couplers."""
        chip = import_flake(self.FIXTURES / "chip_v6.flake")
        data = to_dict(chip)
        _as_legacy(data, 6)
        data["spec"]["coupler_model"] = {
            "name": "derived contour",
            "mean": 0.05,
            "deviation": 0.01,
            "slope": 5,
            "seed": 4,
        }

        restored = from_dict(data)

        assert restored.spec.coupler_model == NormalContour(0.05, 0.01, seed=4)

    def test_v7_golden_file_imports_with_its_distributions(self):
        chip = import_flake(self.FIXTURES / "chip_v7.flake")

        assert chip.spec.noise_model == NormalContour(0.01, 0.003, seed=3)
        assert chip.spec.coupler_model == SkewContour(0.05, 0.01, 1.0, seed=4)
        assert chip.spec.coupler_correlation == 0.6
        assert chip.has_independent_couplers

    def test_v3_chip_lifts_its_record_out_of_metadata(self):
        """Pre-v4 exports recorded the noise model and coupler mode in `tag.metadata`;
        the migration moves both onto `chip.spec` and leaves metadata free text."""
        chip = import_flake(self.FIXTURES / "chip_v3.flake")

        assert chip.spec.noise_model == Uniform(0.01)
        assert chip.spec.coupler_mode == "mean"
        assert "noise_model" not in chip.tag.metadata
        assert "coupler_model" not in chip.tag.metadata

    def test_v3_golden_file_imports_with_its_couplers(self):
        chip = import_flake(self.FIXTURES / "chip_v3.flake")

        assert chip.coupler((0, 0), (1, 1)).noise.p == 0.2
        assert chip.coupler((2, 2), (3, 3)).noise.p == 0.01

    def test_v2_chip_predates_couplers_and_derives_them_on_import(self):
        """Pre-v3 exports carry no coupler rates, so they are derived from the restored
        qubit noise - which reproduces the endpoint mean those chips were built under."""
        chip = import_flake(self.FIXTURES / "chip_square_v2.flake")

        # a 6x6 dense lattice: 2 * 6 * 5 cardinal links
        assert len(chip.couplers) == 60
        assert all(
            c.noise.p == pytest.approx(mean([chip.loc(e).noise.p for e in c.ends]))
            for c in chip.couplers
        )

    def test_v1_chip_migrates_through_to_couplers(self):
        chip = import_flake(self.FIXTURES / "chip_v1.flake")

        assert len(chip.couplers) == 81


class TestExportTimestamps:
    """Auto-named exports never overwrite each other, and sort in the order written."""

    STAMP = "2026-01-01_00-00-00"

    @pytest.fixture
    def frozen_clock(self, monkeypatch):
        monkeypatch.setattr(paths, "get_timestamp", lambda *_: self.STAMP)

    def test_same_second_exports_both_survive(self, data_dir, chip, frozen_clock):
        chip.generate_noise(Uniform(0.01))
        first = export_flake(chip)
        chip.generate_noise(Uniform(0.02))
        second = export_flake(chip)

        assert first != second
        assert second.name == f"chip_5x5_{self.STAMP}_1.flake"
        assert {q.noise.p for q in import_flake(first).grid.values()} == {0.01}
        assert {q.noise.p for q in import_flake(second).grid.values()} == {0.02}

    def test_same_second_results_exports_both_survive(self, data_dir, frozen_clock):
        exp = Experiment()
        exp.save()
        exp.results = {(0, 0): {"ler": 0.1}}
        first = exp.save_results()
        exp.results = {(0, 0): {"ler": 0.2}}
        second = exp.save_results()

        assert import_flake(first).results == {(0, 0): {"ler": 0.1}}
        assert import_flake(second).results == {(0, 0): {"ler": 0.2}}

    def test_old_and_counter_stamps_sort_in_the_order_written(self, data_dir):
        folder = data_dir / "chips"
        folder.mkdir(parents=True)
        written = [
            "chip_a_2026-01-01_00-00-00.flake",
            "chip_a_2026-01-01_00-00-00_1.flake",
            "chip_a_2026-01-01_00-00-00_2.flake",
            "chip_a_2026-01-01_00-00-00_10.flake",
            "chip_a_2026-01-01_00-00-01.flake",
        ]
        for age, name in enumerate(reversed(written)):
            (folder / name).write_text("{}")
            # modification times run opposite to the stamps, so only names decide
            os.utime(folder / name, (age, age))

        assert [p.name for p in list_exports("chip_a")] == written[::-1]

    def test_import_latest_takes_the_last_export_of_the_second(
        self, data_dir, chip, frozen_clock
    ):
        export_flake(chip, label="run")
        chip.generate_noise(Uniform(0.03))
        export_flake(chip, label="run")

        restored = import_latest("chip_run", silent=True)

        assert {q.noise.p for q in restored.grid.values()} == {0.03}

    def test_sweep_loader_reads_counter_stamps(
        self, data_dir, save_sweep, frozen_clock
    ):
        from qsnow.experiments.profiling.runs import load_profile_runs

        save_sweep(3, [0.001, 0.002, 0.003, 0.004])
        save_sweep(3, [0.01, 0.02, 0.03, 0.04])

        run = load_profile_runs([3], data_dir)[3]

        assert run.experiment.source.name.endswith(f"{self.STAMP}_1.flake")
        assert sorted(run.lers) == [0.01, 0.02, 0.03, 0.04]


class TestResultsRecord:
    """A live results record and the one reloaded from its flake are the same record."""

    def test_live_and_reloaded_records_match_with_mixed_keys(self, data_dir):
        exp = Experiment()
        exp.results = {
            (2, 0): {"ler": 0.3},
            "summary": {"ler": 0.2},
            (0, 0): {"ler": 0.1},
            "notes": {"ler": 0.0},
        }
        exp.save()
        path = exp.save_results()

        live, reloaded = exp._results_record(), import_flake(path)

        assert reloaded == live
        assert list(reloaded.results) == list(live.results)

    def test_records_order_mixed_key_types_without_raising(self):
        record = ExperimentResults(
            experiment_ref=None,
            run_config={},
            results={"b": 1, (1, 0): 2, "a": 3, (0, 0): 4},
        )

        assert list(record.results) == ["a", "b", (0, 0), (1, 0)]


class TestMalformedFlakes:
    """A corrupt flake fails with a ValueError naming the file and what is wrong."""

    @staticmethod
    def _write(tmp_path, data):
        path = tmp_path / "broken.flake"
        path.write_text(json.dumps(data))
        return path

    def test_missing_field_names_the_file_and_the_field(self, tmp_path, chip):
        data = to_dict(chip)
        del data["length"]

        with pytest.raises(ValueError, match=r"broken\.flake.*'length'"):
            import_flake(self._write(tmp_path, data))

    def test_wrongly_typed_field_names_the_file(self, tmp_path, chip):
        data = to_dict(chip)
        data["noise"] = []

        with pytest.raises(ValueError, match=r"broken\.flake"):
            import_flake(self._write(tmp_path, data))

    def test_invalid_json_names_the_file(self, tmp_path):
        path = tmp_path / "broken.flake"
        path.write_text('{"__qsnow__": "Chip",')

        with pytest.raises(ValueError, match=r"broken\.flake"):
            import_flake(path)

    def test_quilt_lattice_must_match_its_modules(self, quilt):
        data = to_dict(quilt)
        data["lattice"] = SQUARE.name

        with pytest.raises(ValueError, match="lattice"):
            from_dict(data)
