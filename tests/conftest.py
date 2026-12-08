import pytest
import stim

from qsnow.interface.chip import Chip, LogicalTile
from qsnow.interface.codes.rsc import SCTile
from qsnow.interface.lattice import SQUARE


@pytest.fixture(autouse=True)
def _default_data_root(tmp_path, monkeypatch):
    """Send default-located exports to a temporary folder, never into the repo."""
    monkeypatch.setenv("QSNOW_DATA_DIR", str(tmp_path / "qsnow_data"))


@pytest.fixture
def chip() -> Chip:
    return Chip(5, 5)


@pytest.fixture
def lg_chip() -> Chip:
    return Chip(10, 10)


@pytest.fixture
def wide_chip() -> Chip:
    """A non-square checkerboard chip: 24x20 coordinates, so width != height."""
    return Chip(12, 10)


@pytest.fixture
def square_chip() -> Chip:
    """A dense integer lattice: 5x5 coordinates, a qubit at every one of them."""
    return Chip(5, 5, lattice=SQUARE)


@pytest.fixture
def dense_circuit() -> stim.Circuit:
    """A circuit on adjacent integer coordinates - illegal on a checkerboard."""
    return stim.Circuit("""
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        QUBIT_COORDS(0, 1) 2
        QUBIT_COORDS(1, 1) 3
        R 0 1 2 3
        CX 0 1 2 3
        M 0 1 2 3
    """)


@pytest.fixture
def surface_code_circuit() -> stim.Circuit:
    return stim.Circuit.generated(
        code_task="surface_code:rotated_memory_z", distance=3, rounds=3
    )


@pytest.fixture
def logical_tile(surface_code_circuit) -> LogicalTile:
    return LogicalTile(surface_code_circuit)


# ------------------------------------------------------------------
# Saved profiling sweeps
# ------------------------------------------------------------------


def _save_sweep(distance: int, lers, *, shots: int = 1_000, ler_key: bool = True):
    """Persist a synthetic profiling sweep as a real experiment/results flake pair."""
    from qsnow.experiments.profiling.experiment import ProfilingExp

    exp = ProfilingExp(chip=Chip(10, 10), tile=SCTile(distance))
    exp.config["shots"] = shots
    exp.results = {}
    for loc, ler in zip(exp.profile, lers):
        errors = round(ler * shots)
        entry = {"shots": shots, "errors": errors}
        if ler_key:
            entry["ler"] = ler
        exp.results[loc] = entry

    exp.save(label=f"profiling_d{distance}")
    exp.save_results(label=f"profiling_d{distance}")
    return exp


@pytest.fixture
def sweeps(tmp_path):
    """Two saved sweeps (d3, d5) under an isolated data root, which stays the data root
    until the test ends."""
    from qsnow.helpers import serialize

    previous = serialize.get_data_dir()
    serialize.set_data_dir(tmp_path / "data")
    try:
        saved = {
            3: _save_sweep(3, [0.001, 0.002, 0.003, 0.004]),
            5: _save_sweep(5, [0.0005, 0.0010, 0.0015]),
        }
        yield tmp_path / "data", saved
    finally:
        serialize.set_data_dir(previous)


@pytest.fixture
def data_root(sweeps):
    root, _ = sweeps
    return root


@pytest.fixture
def save_sweep():
    """`_save_sweep`, for tests that persist a sweep of their own under their own root."""
    return _save_sweep


# ------------------------------------------------------------------
# Profiling runs built in memory
# ------------------------------------------------------------------


def _profile_run(distance, lers, *, shots=1_000, runtime=None):
    """A `ProfileRun` built in memory: one placement per LER, `shots` shots each."""
    from qsnow.experiments.experiment import ExperimentResults
    from qsnow.experiments.profiling.runs import ProfileRun

    results = {
        (i, 0): {"shots": shots, "errors": round(ler * shots), "ler": ler}
        for i, ler in enumerate(lers)
    }
    config = {"stats": {"runtime": runtime}} if runtime else {}
    return ProfileRun(
        distance=distance,
        experiment=None,
        results=ExperimentResults(
            experiment_ref=None, run_config=config, results=results
        ),
    )


def _suppressed_runs(lam, distances=(3, 5, 7, 9), eps3=1e-2):
    """Runs whose single placement follows ε_d = ε_3 · Λ^-(d-3)/2 exactly."""
    return {
        d: _profile_run(d, [eps3 * lam ** (-(d - 3) / 2)], shots=10**9)
        for d in distances
    }


@pytest.fixture
def make_run():
    """`_profile_run`: a `ProfileRun` built in memory from per-placement LERs."""
    return _profile_run


@pytest.fixture
def suppressed_runs():
    """`_suppressed_runs`: a `ProfileRunSet` decaying by exactly Λ per +2 in distance."""
    return _suppressed_runs
