# qSNOW

**Chip-wide quantum error correction experiments under non-uniform noise.**

[![Tests](https://github.com/JacobSPalmer/qSNOW/actions/workflows/tests.yaml/badge.svg?branch=main)](https://github.com/JacobSPalmer/qSNOW/actions/workflows/tests.yaml)
[![PyPI](https://img.shields.io/pypi/v/qsnow)](https://pypi.org/project/qsnow/)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://github.com/JacobSPalmer/qSNOW/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/JacobSPalmer/qSNOW/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

qSNOW (quantum Simulated Noise Orchestration Workflow) simulates quantum error-correcting
codes across a whole chip whose noise is not uniform. You lay a chip out on a lattice,
give its qubits and couplers a noise landscape, and place logical tiles, which are
[Stim](https://github.com/quantumlib/Stim) circuits anchored to a spot on the chip. Each
tile's circuit is rewritten with noise from the qubits and couplers it sits on, using a
set of injection rules you can change. A profiling sweep moves a tile to every valid
placement and samples its logical error rate with
[sinter](https://pypi.org/project/sinter/), so you can see how one chip's noise shapes
code performance from region to region.

<img src="https://raw.githubusercontent.com/JacobSPalmer/qSNOW/main/demo/images/demo_packing.png" style="display: block; margin: 0 auto;" alt="Rotated surface code tiles placed on a 12 x 12 chip" width="90%">

## Features

- **Chips on a lattice.** Checkerboard and square lattices, with a noise rate on every
  qubit and on every coupler between them. Chips can be cut, divided, and stitched from
  smaller chiplets into a `QuiltedChip` whose seams carry noise of their own.
- **Noise landscapes.** Uniform, independent random, and spatially correlated contour
  landscapes with normal, skewed or log-skewed marginals, or a map of measured rates.
  Couplers follow their two qubits or get a landscape of their own.
- **Rule-based noise injection.** A tile's Stim circuit is rewritten with noise channels
  chosen by injection rules and priced by the qubits or couplers each gate touches.
  The rotated surface code ships as `SCTile` with the SI1000 noise model.
- **Profiling sweeps.** Sample a tile's logical error rate at every valid placement on a
  chip, across code distances, with sinter and PyMatching.
- **Analysis and figures.** The spread of logical error rate across placements, the
  error-suppression factor Λ, interactive chip views and publication figures.
- **Reproducible results.** Chips, tiles and experiments save to versioned JSON files
  that keep loading as the format evolves, and a `qsnow profile` command runs sweeps
  from flags or a config file.

## Installation

qSNOW needs Python 3.11 to 3.14. Install it into a new environment rather than your
system Python or conda's `base`:

```bash
python -m venv .venv && source .venv/bin/activate
# or: conda create -n qsnow python=3.13 && conda activate qsnow
pip install qsnow
```

Optional extras:

| Install | Adds |
|---|---|
| `pip install "qsnow[notebook]"` | a Jupyter kernel and the `ipywidgets` explorers in `qsnow.visualize.widgets` |
| `pip install kaleido` | saving chip figures as images, e.g. `visualize(chip).write_image("chip.png")` |

Figures display in a notebook without the `notebook` extra. Kaleido is plotly's image
exporter; it needs Google Chrome, which `plotly_get_chrome` installs. Matplotlib
figures, such as `ler_cdf`, save without it.

## Quickstart

```python
from qsnow import Chip, SCTile
from qsnow.visualize import css_style

chip = Chip(12, 12)  # 12 x 12 unit cells on the default checkerboard lattice
chip.generate_gaussian_noise(mean=0.001, deviation=0.0006, seed=1)

d3 = SCTile(distance=3)
d5 = SCTile(distance=5)

chip.add_tile(d3, loc=(0, 0))
chip.add_tile(d3.copy(), loc=(8, 0))
chip.add_tile(d3.copy(), loc=(16, 0))
chip.add_tile(d5, loc=(0, 8))
chip.add_tile(d5.copy(), loc=(12, 8))

chip.show(css_style)  # colour each qubit by its role in its code
print(d3.circuit)     # the tile's Stim circuit, with noise from where it sits
```

`add_tile` returns whether the tile was placed; a tile that overlaps another or runs off
the chip is refused with a warning. Locations are coordinates, while `Chip(12, 12)`
counts unit cells, and a checkerboard cell is two coordinates wide.

Other noise landscapes are a method call away, for example a spatially correlated,
right-skewed one:

```python
chip.generate_skewed_contour_noise(location=0.001, deviation=0.0006, skew=1.5, seed=1)
```

## Profiling a chip

`ProfilingExp.sweep` places a tile at every valid position on the chip, samples each
placement's logical error rate, and saves the results:

```python
from qsnow import Chip, ProfilingExp, SCTile
from qsnow.visualize import ler_cdf

if __name__ == "__main__":
    chip = Chip(10, 10)
    chip.generate_skewed_contour_noise(location=0.002, deviation=0.001, skew=1.5, seed=1)

    runs = ProfilingExp.sweep(
        chip, [SCTile(3), SCTile(5)], label="first_sweep", shots=10_000
    )
    ler_cdf(result_set=runs)  # the spread of logical error rate across placements
```

Keep the `if __name__ == "__main__":` guard in scripts. sinter samples in worker
processes, and each worker re-imports your script; without the guard, every worker
would start the sweep again. qSNOW stops with an error if the guard is missing.
Notebooks do not need it.

Reload a saved sweep with `qsnow.load_profile_runs([3, 5], label="first_sweep")`.
`qsnow.experiments.scaling_summary` tabulates the median logical error rate and Λ per
distance, and `qsnow.visualize` has the matching scaling plots.

## Changing the noise model

A tile's noise comes from its `Ruleset`: each `InjectionRule` matches a Stim operation
and adds `ChannelRule`s before or after it. Edit a preset, or add rules of your own:

```python
from qsnow import ChannelRule, InjectionRule, SCTile, si1000

rules = si1000()

# Double the two-qubit depolarizing error after every CX gate.
cx = next(r for r in rules.rules if r.operation == "CX")
cx.after[0].scalar *= 2

# Add a dephasing error after every Hadamard.
rules.add_rule(InjectionRule("H", "any", after=[ChannelRule("Z_ERROR", "active")]))

tile = SCTile(distance=5, ruleset=rules)
```

Each channel's probability is a rate read from the chip, times the rule's `scalar`. By
default the rate is the mean of the qubits a gate acts on; SI1000's two-qubit channel
reads the coupler between them instead.

## Saving and loading

Chips, tiles and experiments save as flakes, qSNOW's JSON files:

```python
from qsnow import export_flake, import_flake

path = export_flake(chip, label="pilot")
same_chip = import_flake(path)
```

Flakes are written under `./qsnow_data`. To put them elsewhere, set the
`QSNOW_DATA_DIR` environment variable or call `qsnow.set_data_dir(path)`. Flakes from
older qSNOW versions are upgraded as they load.

## Command line

The `qsnow profile` command runs the same sweep without writing a script:

```bash
qsnow profile --name first_sweep --dimensions 10 10 \
    --model skewed-contour --location 0.002 --deviation 0.001 --skew 1.5 --seed 1 \
    --distances 3 5 --shots 10000
```

Arguments can also be read from a file, one per line, with `qsnow profile @config.txt`;
`--save_config True` writes one for the sweep you just ran. `qsnow profile --help` lists
every argument, including the coupler noise model and the sampling limits.

## Learn more

- The [demo notebook](https://github.com/JacobSPalmer/qSNOW/blob/main/demo/demo.ipynb)
  walks through lattices, noise landscapes, noise injection rules, couplers, profiling
  and saving results.
- The [changelog](https://github.com/JacobSPalmer/qSNOW/blob/main/CHANGELOG.md) lists
  what each release changed.
- Questions and bug reports go to the
  [issue tracker](https://github.com/JacobSPalmer/qSNOW/issues).

## Contributing

Clone the repository and install it in editable mode with the test dependencies:

```bash
git clone https://github.com/JacobSPalmer/qSNOW.git && cd qSNOW
pip install -e ".[test,dev]"
pytest
```

The code is linted and formatted with [Ruff](https://github.com/astral-sh/ruff)
(`ruff check src tests` and `ruff format src tests`), and docstrings follow the Google
style. CI runs the tests on Python 3.11 to 3.14.

## License

qSNOW is released under the MIT License. See
[LICENSE](https://github.com/JacobSPalmer/qSNOW/blob/main/LICENSE).
