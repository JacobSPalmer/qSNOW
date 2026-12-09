import pytest

from qsnow.cli import (
    MODEL_CHOICES,
    distribution_from_flags,
    main,
    resolve_model,
    run_and_serialize_profiling_experiment,
    save_configuration,
)
from qsnow.experiments import load_profile_runs
from qsnow.helpers import serialize
from qsnow.interface.chip import Chip
from qsnow.interface.noise import (
    LogSkewContour,
    NormalContour,
    RandomGaussian,
    SkewContour,
    Uniform,
)

SMALL = dict(
    distances=[3],
    shots=50,
    max_errors=None,
    min_errors=1,
    shot_ceiling=None,
    additional_label="t",
)


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path):
    yield
    serialize.set_data_dir()


def _run(chip, tmp_path, **kw):
    params = dict(
        location=0.01, deviation=0.003, skew=1.5, seed=3, noise_model="skewed-contour"
    )
    params.update(kw)
    return run_and_serialize_profiling_experiment(
        chip, data_directory=tmp_path / "data", **SMALL, **params
    )


class TestDistributionFromFlags:
    @pytest.mark.parametrize(
        "model, expected",
        [
            ("gaussian", RandomGaussian(0.01, 0.003, seed=3)),
            ("normal-contour", NormalContour(0.01, 0.003, seed=3)),
            ("skewed-contour", SkewContour(0.01, 0.003, 1.5, "median", seed=3)),
            ("uniform", Uniform(0.01)),
            ("log-skewed-contour", LogSkewContour(0.01, 0.003, 1.5, "median", seed=3)),
        ],
    )
    def test_maps_each_model_name_to_its_class(self, model, expected):
        assert distribution_from_flags(model, 0.01, 0.003, 1.5, "median", 3) == expected

    def test_retired_model_name_still_resolves(self):
        """`@config.txt` files written before the rename must keep running."""
        assert resolve_model("derived-contour") == "normal-contour"

    def test_retired_model_name_builds_the_same_distribution(self):
        assert distribution_from_flags(
            "derived-contour", 0.01, 0.003, seed=3
        ) == NormalContour(0.01, 0.003, seed=3)

    def test_canonical_names_pass_through_unchanged(self):
        assert [resolve_model(m) for m in MODEL_CHOICES] == list(MODEL_CHOICES)

    @pytest.mark.parametrize(
        "model, center", [("skewed-contour", "mean"), ("log-skewed-contour", "median")]
    )
    def test_no_center_takes_the_class_default(self, model, center):
        # regression: a fixed 'mean' default made log-skewed-contour unusable without --center
        assert distribution_from_flags(model, 0.01, 0.3, 1.0).center == center

    def test_unknown_model_raises_listing_the_choices(self):
        with pytest.raises(ValueError, match="gaussian"):
            distribution_from_flags("lognormal", 0.01)


class TestSweep:
    def test_leaves_the_data_root_unchanged(self, tmp_path):
        before = serialize.get_data_dir()
        _run(Chip(5, 5), tmp_path)
        assert serialize.get_data_dir() == before

    def test_flakes_load_back_by_label(self, tmp_path):
        _run(Chip(5, 5), tmp_path)
        runs = load_profile_runs([3], tmp_path / "data", label="t")
        assert list(runs) == [3]

    def test_runs_without_a_name(self, tmp_path):
        run_and_serialize_profiling_experiment(
            Chip(5, 5),
            data_directory=tmp_path / "data",
            location=0.01,
            seed=3,
            noise_model="uniform",
            deviation=0.0,
            **{**SMALL, "additional_label": None},
        )
        assert list(load_profile_runs([3], tmp_path / "data")) == [3]


class TestCouplerFlags:
    def test_a_loaded_chip_keeps_its_rates(self, tmp_path):
        """A chip from `--chip` has no recipe to compare against once its rates were
        set by hand, cut from a parent or quilted, so its rates must be used as saved."""
        chip = Chip(5, 5)
        chip.set_noise_map({c: 0.002 for c in chip.grid})
        couplers = [c.noise.p for c in chip.couplers]

        _run(
            chip,
            tmp_path,
            keep_noise=True,
            coupler_model="uniform",
            coupler_location=0.05,
        )

        assert {q.noise.p for q in chip.qubits} == {0.002}
        assert [c.noise.p for c in chip.couplers] == couplers

    def test_default_keeps_couplers_derived(self, tmp_path):
        chip = _run(Chip(5, 5), tmp_path)
        assert chip.spec.coupler_model is None
        assert not chip.has_independent_couplers

    def test_coupler_model_and_correlation_are_applied_and_recorded(self, tmp_path):
        chip = _run(
            Chip(5, 5),
            tmp_path,
            coupler_model="skewed-contour",
            coupler_location=0.05,
            coupler_deviation=0.01,
            coupler_skew=1.0,
            coupler_seed=4,
            correlation=0.6,
        )
        assert chip.spec.coupler_model == SkewContour(0.05, 0.01, 1.0, seed=4)
        assert chip.spec.coupler_correlation == 0.6
        assert chip.has_independent_couplers

    def test_saved_experiment_carries_the_coupler_record(self, tmp_path):
        _run(
            Chip(5, 5),
            tmp_path,
            coupler_model="gaussian",
            coupler_location=0.05,
            coupler_deviation=0.01,
            coupler_seed=4,
            correlation=0.5,
        )
        serialize.set_data_dir(tmp_path / "data")
        exp = serialize.import_latest("*t_d3*")
        assert exp.chip.spec.coupler_model == RandomGaussian(0.05, 0.01, seed=4)
        assert exp.chip.spec.coupler_correlation == 0.5

    def test_a_chip_with_its_own_coupler_model_is_not_regenerated(self, tmp_path):
        chip = Chip(5, 5)
        chip.generate_noise(SkewContour(0.01, 0.003, 1.5, seed=3))
        chip.generate_coupler_noise(Uniform(0.2))
        before = [c.noise.p for c in chip.couplers]
        _run(
            chip,
            tmp_path,
            keep_noise=True,
            coupler_model="gaussian",
            coupler_location=0.05,
            coupler_deviation=0.01,
        )
        assert [c.noise.p for c in chip.couplers] == before
        assert chip.spec.coupler_model == Uniform(0.2)

    def test_missing_coupler_location_raises(self, tmp_path):
        with pytest.raises(ValueError, match="coupler_location"):
            _run(Chip(5, 5), tmp_path, coupler_model="gaussian")


class TestSaveConfiguration:
    def test_records_the_resolved_seeds_and_every_coupler_flag(self, tmp_path):
        chip = _run(
            Chip(5, 5),
            tmp_path,
            seed=None,
            coupler_model="skewed-contour",
            coupler_location=0.05,
            coupler_deviation=0.01,
            coupler_skew=1.0,
            coupler_seed=None,
            correlation=0.6,
        )
        args = {
            "name": "cfg",
            "model": "skewed-contour",
            "location": 0.01,
            "seed": None,
            "center": None,
            "coupler_model": "skewed-contour",
            "coupler_location": 0.05,
            "coupler_seed": None,
            "correlation": 0.6,
            "max_errors": None,
        }
        save_configuration(dict(args), chip, "cfg", tmp_path / "data")

        text = (tmp_path / "data" / "cfg.txt").read_text().split()
        assert text[text.index("--seed") + 1] == str(chip.spec.noise_model.seed)
        assert text[text.index("--coupler_seed") + 1] == str(
            chip.spec.coupler_model.seed
        )
        assert (
            text[text.index("--center") + 1] == "mean"
        )  # resolved, not the None that was passed
        assert text[text.index("--correlation") + 1] == "0.6"
        assert (
            "--max_errors" not in text
        )  # a None flag is omitted, not written as "None"

    def test_list_flags_write_one_value_per_line(self, tmp_path):
        """`--distances 3 5 7` must come back as one token per line: argparse reads an
        `@config.txt` a line at a time, so a joined line would arrive as a single
        malformed token."""
        chip = _run(Chip(5, 5), tmp_path, seed=1)

        save_configuration(
            {"name": "cfg", "distances": [3, 5, 7]}, chip, "cfg", tmp_path / "data"
        )

        lines = (tmp_path / "data" / "cfg.txt").read_text().splitlines()
        at = lines.index("--distances")
        assert lines[at + 1 : at + 4] == ["3", "5", "7"]

    def test_scalar_flags_write_a_single_line(self, tmp_path):
        chip = _run(Chip(5, 5), tmp_path, seed=1)

        save_configuration(
            {"name": "cfg", "shots": 200_000}, chip, "cfg", tmp_path / "data"
        )

        lines = (tmp_path / "data" / "cfg.txt").read_text().splitlines()
        assert lines[lines.index("--shots") + 1] == "200000"

    def test_a_saved_config_replays(self, tmp_path, monkeypatch):
        """`qsnow profile @cfg.txt` must rerun what `--save_config` wrote, defaults
        included."""
        runs = []
        monkeypatch.setattr(
            "qsnow.cli.run_and_serialize_profiling_experiment",
            lambda chip, **kwargs: runs.append(kwargs) or chip,
        )
        flags = ["--location", "0.01", "--deviation", "0.002", "--distances", "3"]
        flags += ["--directory", str(tmp_path), "--logger", "False"]
        main(["profile", "--name", "cfg", *flags, "--save_config", "True"])

        main(["profile", f"@{tmp_path / 'cfg.txt'}"])

        assert runs[0] == runs[1]


class TestMainValidation:
    def _main(self, argv):
        with pytest.raises(SystemExit) as info:
            main(["profile", *argv])
        return info.value.code

    def test_coupler_model_without_location_is_a_parser_error(self):
        code = self._main(
            ["--location", "0.01", "--distances", "3", "--coupler_model", "gaussian"],
        )
        assert code == 2

    def test_location_is_required_without_a_chip(self):
        assert self._main(["--deviation", "0.002", "--distances", "3"]) == 2

    def test_the_default_model_without_a_deviation_is_a_parser_error(self):
        assert self._main(["--location", "0.01", "--distances", "3"]) == 2

    def test_a_coupler_model_without_a_deviation_is_a_parser_error(self):
        code = self._main(
            [
                "--location",
                "0.01",
                "--deviation",
                "0.002",
                "--distances",
                "3",
                "--coupler_model",
                "gaussian",
                "--coupler_location",
                "0.05",
            ]
        )
        assert code == 2

    def test_unreadable_boolean_flag_is_a_parser_error(self):
        code = self._main(
            ["--location", "0.01", "--distances", "3", "--save_config", "maybe"]
        )
        assert code == 2

    def test_boolean_flags_read_false_as_false(self, monkeypatch):
        """Saved configs write booleans as `True`/`False`; `False` must switch the flag
        off rather than read as a non-empty, truthy string."""
        saved = []
        monkeypatch.setattr(
            "qsnow.cli.run_and_serialize_profiling_experiment",
            lambda chip, **kwargs: chip,
        )
        monkeypatch.setattr(
            "qsnow.cli.save_configuration", lambda *args: saved.append(args)
        )
        main(
            [
                "profile",
                "--location",
                "0.01",
                "--deviation",
                "0.002",
                "--distances",
                "3",
                "--save_config",
                "False",
                "--logger",
                "False",
            ]
        )
        assert saved == []

    def test_correlation_outside_unit_interval_is_a_parser_error(self, monkeypatch):
        # `--mean` on purpose: the alias saved configs still use must keep parsing
        code = self._main(
            ["--mean", "0.01", "--distances", "3", "--correlation", "1.5"]
        )
        assert code == 2
