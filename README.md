# qSNOW

qSNOW (quantum Simulated Noise Orchestration Workflow) simulates quantum error-correcting
codes across a whole chip whose noise is not uniform. You lay a chip out on a lattice,
give its qubits and couplers a noise landscape, and place logical tiles, which are
[Stim](https://github.com/quantumlib/Stim) circuits anchored to a spot on the chip. Each
tile's circuit is rewritten with noise from the qubits and couplers it sits on, using a
set of injection rules you can change. A profiling sweep moves a tile to every valid
placement and samples its logical error rate with
[sinter](https://pypi.org/project/sinter/), so you can see how one chip's noise shapes
code performance from region to region.

The rotated surface code ships as `SCTile`. Other codes subclass `LogicalTile` and
assign their own qubit roles and default noise rules.

## Installation

qSNOW needs Python 3.11 to 3.14. Install it into a new environment rather than your
system Python or conda's `base`:

```bash
python -m venv .venv && source .venv/bin/activate
# or: conda create -n qsnow python=3.13 && conda activate qsnow
pip install qsnow
```

For Jupyter, install the `notebook` extra:

```bash
pip install "qsnow[notebook]"
```

Figures display in a notebook without it. The extra adds a Jupyter kernel and the
`ipywidgets` explorers in `qsnow.visualize.widgets`.

To save chip figures as images (`visualize(chip).write_image("chip.png")`, with
`visualize` from `qsnow.visualize`), we recommend
[Kaleido](https://pypi.org/project/kaleido/), plotly's image exporter:
`pip install kaleido`. It needs Google Chrome; `plotly_get_chrome` installs one.
Matplotlib figures, such as `ler_cdf`, save without it.

To work on qSNOW itself, clone the repository and run `pip install -e ".[test]"`.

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

<img src="https://raw.githubusercontent.com/JacobSPalmer/qSNOW/main/demo/images/demo_packing.png" style="display: block; margin: 0 auto;" alt="Rotated surface code tiles placed on a 12 x 12 chip" width="90%">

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

### Where results are saved

Flakes (qSNOW's JSON exports) are written under `./qsnow_data`. To put them elsewhere,
set the `QSNOW_DATA_DIR` environment variable or call `qsnow.set_data_dir(path)`. Reload
a sweep with `qsnow.load_profile_runs([3, 5], label="first_sweep")`.

## Command line

The `qsnow profile` command runs the same sweep without writing a script:

```bash
qsnow profile --name first_sweep --dimensions 10 10 \
    --model skewed-contour --location 0.002 --deviation 0.001 --skew 1.5 --seed 1 \
    --distances 3 5 --shots 10000
```

Arguments can also be read from a file, one per line, with `qsnow profile @config.txt`.
`qsnow profile --help` lists them all, including the coupler noise model and the
sampling limits.

## Learn more

The [demo notebook](https://github.com/JacobSPalmer/qSNOW/blob/main/demo/demo.ipynb) walks through lattices, noise landscapes, noise
injection rules, couplers, profiling and saving results.

## License

MIT. See [LICENSE](https://github.com/JacobSPalmer/qSNOW/blob/main/LICENSE).
