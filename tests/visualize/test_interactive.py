from dataclasses import replace

import pytest

from qsnow.interface.chip import Chip
from qsnow.interface.quilt import QuiltedChip
from qsnow.visualize.interactive import (
    default_interactive_styles,
    visualize_interactive,
)
from qsnow.visualize.visualize import (
    VisualizationStyle,
    _default_qubit_style_by_status,
    css_style,
    default_style,
)

DEFAULT_NAMES = ["Status", "CSS Type", "Noise"]
# what a dropdown button may change: never the keys that size the figure
SWAPPED_KEYS = {"shapes", "annotations", "xaxis.showticklabels", "yaxis.showticklabels"}


def visible_flags(fig):
    return [trace.visible for trace in fig.data]


class TestDefaultInteractiveStylesDesc:
    def test_bundled_styles_all_have_desc(self, chip):
        styles = default_interactive_styles(chip)
        assert all(style.desc for style in styles.values())

    def test_shared_style_instances_untouched(self, chip):
        # `default_interactive_styles` must not mutate the shared module-level
        # `default_style`/`css_style` instances when attaching a description.
        default_interactive_styles(chip)
        assert default_style.desc is None
        assert css_style.desc is None

    def test_modules_view_only_for_stitched_chips(self, chip):
        quilt = QuiltedChip({(0, 0): Chip(5, 5), (10, 0): Chip(5, 5)})

        assert "Modules" in default_interactive_styles(quilt)
        assert "Modules" not in default_interactive_styles(chip)


class TestStyleDescCaption:
    def test_caption_present_for_active_style_with_desc(self, chip):
        fig = visualize_interactive(chip, active="Noise")
        texts = [a.text for a in fig.layout.annotations]
        desc = default_interactive_styles(chip)["Noise"].desc
        assert desc in texts

    def test_caption_absent_for_style_without_desc(self, chip):
        no_desc = VisualizationStyle(style_fn=_default_qubit_style_by_status)
        fig = visualize_interactive(chip, {"Bare": no_desc})
        assert fig.layout.annotations == ()

    def test_caption_swaps_per_button(self, chip):
        fig = visualize_interactive(chip)
        styles = default_interactive_styles(chip)
        menu = fig.layout.updatemenus[0]
        for button in menu.buttons:
            _, relayout = button.args
            texts = [a["text"] for a in relayout["annotations"]]
            expected = styles[button.label].desc
            assert expected in texts

    def test_no_desc_bundle_matches_prior_geometry(self, chip):
        # regression: reserving room for the caption row must be opt-in - a
        # bundle where no style has a `desc` should render with exactly the
        # same figure height as before this feature existed.
        described = visualize_interactive(chip)
        no_desc = VisualizationStyle(style_fn=_default_qubit_style_by_status)
        undescribed = visualize_interactive(chip, {"Bare": no_desc})
        assert undescribed.layout.height < described.layout.height


class TestVisualizeInteractive:
    def test_one_trace_per_style_only_active_visible(self, chip):
        fig = visualize_interactive(chip)
        assert [trace.name for trace in fig.data] == DEFAULT_NAMES
        assert visible_flags(fig) == [True, False, False]

    def test_updatemenus_wiring(self, chip):
        fig = visualize_interactive(chip)
        assert len(fig.layout.updatemenus) == 1
        menu = fig.layout.updatemenus[0]
        assert [button.label for button in menu.buttons] == DEFAULT_NAMES
        assert menu.active == 0
        for i, button in enumerate(menu.buttons):
            assert button.method == "update"
            restyle, relayout = button.args
            assert restyle["visible"] == [j == i for j in range(len(DEFAULT_NAMES))]
            assert len(relayout["shapes"]) == len(chip.qubits)
            assert "annotations" in relayout

    def test_each_view_applies_its_own_axis_labels_setting(self, chip):
        bare = replace(default_style, axis_labels=False)
        fig = visualize_interactive(chip, styles={"bare": bare, "css": css_style})
        assert fig.layout.xaxis.showticklabels is False
        bare_button, css_button = fig.layout.updatemenus[0].buttons
        assert bare_button.args[1]["yaxis.showticklabels"] is False
        assert css_button.args[1]["xaxis.showticklabels"] is True

    def test_initial_state_matches_active_button(self, chip):
        fig = visualize_interactive(chip)
        button_shapes = fig.layout.updatemenus[0].buttons[0].args[1]["shapes"]
        assert len(fig.layout.shapes) == len(button_shapes)

    def test_constant_geometry_across_views(self, chip):
        # colorbar strip reserved for the whole figure; buttons never touch
        # the sizing keys
        fig = visualize_interactive(chip)
        assert fig.layout.xaxis.domain[1] < 1.0
        for button in fig.layout.updatemenus[0].buttons:
            assert set(button.args[1]) == SWAPPED_KEYS

    def test_active_by_name(self, chip):
        fig = visualize_interactive(chip, active="Noise")
        assert visible_flags(fig) == [False, False, True]
        assert fig.layout.updatemenus[0].active == 2

    def test_unknown_active_raises(self, chip):
        with pytest.raises(ValueError, match="Unknown active style"):
            visualize_interactive(chip, active="nope")

    def test_empty_styles_raises(self, chip):
        with pytest.raises(ValueError, match="at least one style"):
            visualize_interactive(chip, {})

    def test_tile_annotations_swap_with_style(self, chip, logical_tile):
        chip.add_tile(logical_tile, (0, 0))
        no_logical = VisualizationStyle(style_fn=_default_qubit_style_by_status)
        fig = visualize_interactive(chip, {"Status": default_style, "Bare": no_logical})
        status_button, bare_button = fig.layout.updatemenus[0].buttons
        assert len(status_button.args[1]["annotations"]) == 1
        assert len(bare_button.args[1]["annotations"]) == 0
        # the tile outline shape rides along with the qubit shapes
        assert len(status_button.args[1]["shapes"]) == len(chip.qubits) + 1
        assert len(bare_button.args[1]["shapes"]) == len(chip.qubits)

    def test_default_title_and_subtitle(self, chip):
        fig = visualize_interactive(chip)
        assert fig.layout.title.text == "Chip 5x5"
        assert "50 qubits" in fig.layout.title.subtitle.text

    def test_title_and_subtitle_suppressed(self, chip):
        fig = visualize_interactive(chip, title="", subtitle="")
        assert fig.layout.title.text is None

    def test_write_html_keeps_dropdown(self, tmp_path, chip):
        path = tmp_path / "fig.html"
        visualize_interactive(chip).write_html(path, include_plotlyjs="cdn")
        assert "updatemenus" in path.read_text()


class TestCouplerView:
    def test_derived_couplers_add_no_view(self, chip):
        """While couplers restate the noise heatmap, the dropdown stays as it was."""
        chip.generate_gaussian_noise(0.01, 0.002)

        styles = default_interactive_styles(chip)

        assert list(styles) == DEFAULT_NAMES

    def test_independent_couplers_add_a_view(self, chip):
        chip.generate_gaussian_noise(0.01, 0.002)
        chip.coupler((0, 0), (1, 1)).noise.p = 0.2

        styles = default_interactive_styles(chip)

        assert list(styles) == [*DEFAULT_NAMES, "Coupler Noise", "Qubit + Coupler"]
        assert all(styles[n].desc for n in ("Coupler Noise", "Qubit + Coupler"))

    def test_single_bar_views_still_map_one_to_one_onto_traces(self, chip):
        """A coupler layer sharing the qubit colorbar rides the existing trace, so those
        views keep their 1:1 style-to-trace correspondence."""
        chip.generate_gaussian_noise(0.01, 0.002)
        chip.coupler((0, 0), (1, 1)).noise.p = 0.2

        fig = visualize_interactive(chip)
        single_bar = list(default_interactive_styles(chip))[:4]

        assert [t.name for t in fig.data][:4] == single_bar
        assert visible_flags(fig)[0] is True
        for i in range(len(single_bar)):
            assert sum(fig.layout.updatemenus[0].buttons[i].args[0]["visible"]) == 1

    def test_coupler_view_shapes_include_the_edges(self, chip):
        chip.generate_gaussian_noise(0.01, 0.002)
        chip.coupler((0, 0), (1, 1)).noise.p = 0.2

        fig = visualize_interactive(chip)
        button = next(
            b for b in fig.layout.updatemenus[0].buttons if b.label == "Coupler Noise"
        )

        assert len(button.args[1]["shapes"]) == len(chip.qubits) + len(chip.couplers)
        # buttons never touch the keys that size the figure
        assert set(button.args[1]) == SWAPPED_KEYS


class TestCombinedView:
    def measured(self, chip):
        chip.generate_uniform_noise(0.004)
        chip.set_coupler_noise_map({c.ends: 0.02 for c in chip.couplers})
        return chip

    def test_combined_view_joins_the_bundle_when_couplers_are_independent(self, chip):
        names = list(default_interactive_styles(self.measured(chip)))

        assert names == [*DEFAULT_NAMES, "Coupler Noise", "Qubit + Coupler"]

    def test_a_dual_colorbar_view_contributes_two_traces(self, chip):
        fig = visualize_interactive(self.measured(chip))

        # four single-bar views plus the combined view's pair
        assert len(fig.data) == 6

    def test_each_button_shows_exactly_its_own_traces(self, chip):
        """Visibility is tracked per style *span*, so the combined view lights both of
        its traces while every single-trace view lights exactly one."""
        fig = visualize_interactive(self.measured(chip))
        flags = [b.args[0]["visible"] for b in fig.layout.updatemenus[0].buttons]

        assert [sum(f) for f in flags] == [1, 1, 1, 1, 2]
        assert all(len(f) == len(fig.data) for f in flags)
        # every trace is claimed by exactly one view
        assert [sum(col) for col in zip(*flags)] == [1] * len(fig.data)

    def test_buttons_still_only_swap_shapes_and_annotations(self, chip):
        fig = visualize_interactive(self.measured(chip))

        for button in fig.layout.updatemenus[0].buttons:
            assert set(button.args[1]) == SWAPPED_KEYS

    def test_geometry_is_sized_for_the_widest_view(self, chip):
        """Two colorbars on one view must not resize the plot when others are shown."""
        from qsnow.interface.chip import Chip

        fig = visualize_interactive(self.measured(chip))
        plain = visualize_interactive(Chip(5, 5))

        from qsnow.visualize.visualize import (
            _colorbar_strip_px,
            _font_px,
            device_heatmap_style,
        )

        # the plain view already carries the qubit bar's strip; the measured chip adds
        # the coupler bar's
        device = device_heatmap_style(self.measured(Chip(5, 5)))
        assert fig.layout.width - plain.layout.width == _colorbar_strip_px(
            device.coupler_colorbar, _font_px()
        )
