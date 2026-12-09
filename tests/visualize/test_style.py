import matplotlib
import plotly.io as pio
import pytest

matplotlib.use("Agg")  # never open a window from the test suite

import matplotlib.pyplot as plt

from qsnow.visualize.style import PAPER_STYLE, PAPER_TEMPLATE, use_paper_style


@pytest.fixture
def restored_styles():
    """Run the test inside a throwaway rcParams and plotly default."""
    default = pio.templates.default
    with plt.rc_context():
        yield
    pio.templates.default = default


def test_the_style_sheet_ships_with_the_package():
    assert PAPER_STYLE.is_file()


def test_sets_the_matplotlib_paper_fonts(restored_styles):
    use_paper_style()

    assert plt.rcParams["font.size"] == 20
    assert plt.rcParams["legend.fontsize"] == 18
    assert plt.rcParams["font.serif"][0] == "Times New Roman"


def test_makes_the_plotly_paper_template_the_default(restored_styles):
    use_paper_style()

    assert pio.templates.default == PAPER_TEMPLATE
    assert pio.templates[PAPER_TEMPLATE].layout.font.family == "Times New Roman"


def test_leaves_plotlys_own_template_alone(restored_styles):
    use_paper_style()

    assert pio.templates["plotly"].layout.font.family is None


def test_the_plotly_template_can_be_used_per_figure():
    import plotly.graph_objects as go

    fig = go.Figure(layout={"template": PAPER_TEMPLATE})

    assert fig.layout.template.layout.font.family == "Times New Roman"


def test_importing_registers_the_template_without_changing_the_default():
    import subprocess
    import sys

    script = (
        "import plotly.io as pio; import qsnow.visualize.style as s; "
        "print(s.PAPER_TEMPLATE in pio.templates, pio.templates.default)"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout.split()

    assert out == ["True", "plotly"]


def test_the_style_sheet_names_each_serif_font_once():
    fonts = matplotlib.rc_params_from_file(PAPER_STYLE, use_default_template=False)

    assert len(fonts["font.serif"]) == len(set(fonts["font.serif"]))
