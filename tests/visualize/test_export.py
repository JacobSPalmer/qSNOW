import pytest

from qsnow.experiments.experiment import ExperimentResults
from qsnow.experiments.profiling.experiment import ProfilingExp
from qsnow.helpers.serialize import set_data_dir
from qsnow.visualize.export import _format_stat_rows, export_html, export_profiling
from qsnow.visualize.interactive import default_interactive_styles


class TestExportHtml:
    def test_explicit_path(self, tmp_path, chip):
        path = export_html(chip, tmp_path / "my_chip.html", include_plotlyjs="cdn")
        assert path == tmp_path / "my_chip.html"
        text = path.read_text()
        assert "<title>qSNOW - Chip</title>" in text
        assert "updatemenus" in text

    def test_default_path_uses_data_dir(self, tmp_path, chip):
        set_data_dir(tmp_path)
        try:
            path = export_html(chip, include_plotlyjs="cdn")
        finally:
            set_data_dir()
        assert path.parent == tmp_path / "html"
        assert path.name.startswith("chip_5x5_")
        assert path.suffix == ".html"

    def test_page_header_has_stats_and_desc(self, tmp_path, chip):
        chip.tag.desc = "conftest test chip"
        path = export_html(chip, tmp_path / "chip.html", include_plotlyjs="cdn")
        text = path.read_text()
        assert "<dt>Qubits</dt><dd>50</dd>" in text
        assert "<dt>Size</dt>" in text
        assert '<p class="desc">conftest test chip</p>' in text

    def test_export_leaves_the_chip_noise_model_intact(self, tmp_path, chip):
        # regression: the stats strip popped `name` out of the chip's live metadata
        chip.generate_gaussian_noise(0.01, 0.002, seed=1)
        before = chip.summary()["noise_model"]

        path = export_html(chip, tmp_path / "chip.html", include_plotlyjs="cdn")

        assert chip.summary()["noise_model"] == before
        assert "<dt>type</dt><dd>gaussian</dd>" in path.read_text()

    def test_default_styles_are_bundled(self, tmp_path, chip):
        path = export_html(chip, tmp_path / "chip.html", include_plotlyjs="cdn")
        text = path.read_text()
        for name in default_interactive_styles(chip):
            assert name in text


@pytest.fixture
def profiling_exp(chip, logical_tile) -> ProfilingExp:
    return ProfilingExp(chip=chip, tile=logical_tile)


@pytest.fixture
def profiling_results(profiling_exp) -> ExperimentResults:
    return ExperimentResults(
        experiment_ref=None,
        run_config={"shots": 1000, "max_errors": 100, "decoder": "pymatching"},
        results={loc: {"ler": 0.01} for loc in profiling_exp.profile},
    )


class TestExportProfiling:
    def test_explicit_path(self, tmp_path, profiling_exp, profiling_results):
        path = export_profiling(
            profiling_exp,
            profiling_results,
            tmp_path / "profiling.html",
            include_plotlyjs="cdn",
        )
        assert path == tmp_path / "profiling.html"
        text = path.read_text()
        assert "updatemenus" in text
        assert "<dt>Placements</dt>" in text
        assert "<dt>Shots</dt><dd>1000</dd>" in text

    def test_default_path_uses_data_dir(
        self, tmp_path, profiling_exp, profiling_results
    ):
        set_data_dir(tmp_path)
        try:
            path = export_profiling(
                profiling_exp, profiling_results, include_plotlyjs="cdn"
            )
        finally:
            set_data_dir()
        assert path.parent == tmp_path / "html"
        assert path.name.startswith("experiment_profiling_")
        assert path.suffix == ".html"

    def test_via_export_html_dispatch(self, tmp_path, profiling_exp, profiling_results):
        path = export_html(
            profiling_exp,
            tmp_path / "profiling.html",
            results=profiling_results,
            include_plotlyjs="cdn",
        )
        assert path == tmp_path / "profiling.html"

    def test_export_html_requires_results_kwarg(self, tmp_path, profiling_exp):
        with pytest.raises(AttributeError, match="results"):
            export_html(profiling_exp, tmp_path / "profiling.html")

    def test_stats_include_chip_tile_and_experiment(
        self, tmp_path, profiling_exp, profiling_results
    ):
        path = export_profiling(
            profiling_exp,
            profiling_results,
            tmp_path / "profiling.html",
            include_plotlyjs="cdn",
        )
        text = path.read_text()
        assert "<dt>Size</dt>" in text
        assert "<dt>Distance</dt>" in text


class TestFormatStatRows:
    def test_strings_pass_through(self):
        html = _format_stat_rows({"Size": "5 x 5"})
        assert "<dt>Size</dt><dd>5 x 5</dd>" in html

    def test_floats_formatted_to_three_sig_figs(self):
        html = _format_stat_rows({"p": 0.0012345})
        assert "<dd>0.00123</dd>" in html

    def test_escapes_html_special_characters(self):
        html = _format_stat_rows({"<tag>": "<script>"})
        assert "<script>" not in html
        assert "&lt;script&gt;" in html
