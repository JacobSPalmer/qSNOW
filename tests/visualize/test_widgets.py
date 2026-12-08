import sys

import matplotlib
import pytest

matplotlib.use("Agg")  # never open a window from the test suite

pytest.importorskip("ipywidgets")

import IPython.display

from qsnow.interface.chip import Chip
from qsnow.visualize import widgets as explorers


@pytest.fixture
def shown(monkeypatch):
    """What the explorers hand to `display`, and the calls their views make."""
    record = {"displayed": [], "ler_cdf": [], "visualize": []}
    monkeypatch.setattr(
        IPython.display, "display", lambda *w: record["displayed"].extend(w)
    )
    monkeypatch.setattr(explorers, "ler_cdf", lambda **kw: record["ler_cdf"].append(kw))

    class _Figure:
        def show(self):
            pass

    def fake_visualize(chip, style):
        record["visualize"].append(chip)
        return _Figure()

    monkeypatch.setattr(explorers, "visualize", fake_visualize)
    yield record
    explorers._live_widgets.clear()


@pytest.fixture
def run_sets(suppressed_runs):
    return {"Grid": suppressed_runs(2.0), "Tatami": suppressed_runs(1.5)}


class TestLerCdfExplorer:
    def test_offers_every_run_set_and_an_optional_baseline(self, shown, run_sets):
        explorers.ler_cdf_explorer(run_sets)
        controls = shown["displayed"][0]

        assert list(controls.top_left.options) == ["Grid", "Tatami"]
        assert controls.bottom_left.options[0] == ("None", None)

    def test_draws_the_first_run_set_without_a_baseline(self, shown, run_sets):
        explorers.ler_cdf_explorer(run_sets, descriptions={"Grid": "low seams"})
        call = shown["ler_cdf"][-1]

        assert call["result_set"] is run_sets["Grid"]
        assert call["baseline_set"] is None
        assert call["add_title"] == "LER Dist. CDF - low seams"

    def test_picking_a_baseline_pairs_it_with_the_primary(self, shown, run_sets):
        explorers.ler_cdf_explorer(run_sets)
        shown["displayed"][0].bottom_left.value = "Tatami"
        call = shown["ler_cdf"][-1]

        assert call["baseline_set"] is run_sets["Tatami"]
        assert call["labels"] == ("Grid", "Tatami")


class TestChipHeatmapExplorer:
    def test_a_sequence_is_labelled_by_tag_name(self, shown):
        named, unnamed = Chip(2, 2), Chip(2, 2)
        named.tag.name = "CHIP_0"

        explorers.chip_heatmap_explorer([named, unnamed])
        dropdown = shown["displayed"][0].children[0]

        assert [label for label, _ in dropdown.options] == ["CHIP_0", "chip 1"]

    def test_switching_chips_redraws_the_selected_one(self, shown):
        chips = {"a": Chip(2, 2), "b": Chip(2, 2)}

        explorers.chip_heatmap_explorer(chips)
        shown["displayed"][0].children[0].value = chips["b"]

        assert shown["visualize"][-1] is chips["b"]


@pytest.mark.parametrize(
    "explorer", [explorers.ler_cdf_explorer, explorers.chip_heatmap_explorer]
)
def test_an_explorer_with_nothing_to_show_says_so(shown, explorer):
    with pytest.raises(ValueError, match="at least one"):
        explorer({})


def test_a_blank_cdf_limit_box_leaves_only_that_end_on_auto(shown, run_sets):
    explorers.ler_cdf_explorer(run_sets)
    shown["displayed"][0].top_right.value = 0.1

    assert shown["ler_cdf"][-1]["limits"] == (None, 0.1)


def test_a_new_explorer_closes_the_previous_ones_widgets():
    class Widget:
        closed = False

        def close(self):
            self.closed = True

    old = [Widget(), Widget()]
    explorers._replace_live_widgets("probe", old)
    explorers._replace_live_widgets("probe", [Widget()])

    assert all(w.closed for w in old)
    explorers._live_widgets.clear()


@pytest.mark.parametrize(
    "lo, hi, pair", [(0.0, 0.0, None), (0.01, 0.0, None), (0.01, 0.1, (0.01, 0.1))]
)
def test_limits_apply_only_when_both_boxes_are_set(lo, hi, pair):
    assert explorers._limit_pair(lo, hi) == pair


def test_without_ipywidgets_the_error_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "ipywidgets", None)

    with pytest.raises(ImportError, match=r"qsnow\[notebook\]"):
        explorers.ler_cdf_explorer({})
