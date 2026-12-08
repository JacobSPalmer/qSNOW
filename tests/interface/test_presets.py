import pytest

from qsnow.interface.chip import Chip
from qsnow.interface.codes.rsc import SCTile
from qsnow.interface.presets import si1000, si1000_site_scaled
from qsnow.interface.rules import InjectionRule


def _flat(ruleset):
    """Every channel of `ruleset` as `(operation, trigger, side, channel, filter, scalar, name, source)`."""
    return [
        (r.operation, r.trigger, side, c.channel, c.filter, c.scalar, c.name, c.source)
        for r in ruleset.rules
        for side, channels in (("before", r.before), ("after", r.after))
        for c in channels
    ]


# SI1000 (Gidney, Newman, Fowler & Broughton 2021) in units of the two-qubit rate p.
SI1000 = [
    ("R", "all_qubits", "after", "X_ERROR", "all_qubits", 2.0, "Init", "qubit_mean"),
    (
        "H",
        "x_measures",
        "after",
        "DEPOLARIZE1",
        "active",
        0.1,
        "Clifford1",
        "qubit_mean",
    ),
    ("H", "x_measures", "after", "DEPOLARIZE1", "idle", 0.1, "Idle", "qubit_mean"),
    ("CX", "any", "after", "DEPOLARIZE2", "active", 1.0, "Clifford2", "coupler"),
    ("CX", "any", "after", "DEPOLARIZE1", "idle", 0.1, "Idle", "qubit_mean"),
    (
        "MR",
        "all_measures",
        "before",
        "X_ERROR",
        "all_measures",
        5.0,
        "Measure",
        "qubit_mean",
    ),
    (
        "MR",
        "all_measures",
        "before",
        "DEPOLARIZE1",
        "idle",
        2.0,
        "ResonatorIdle",
        "qubit_mean",
    ),
    ("MR", "all_measures", "before", "DEPOLARIZE1", "idle", 0.1, "Idle", "qubit_mean"),
    (
        "MR",
        "all_measures",
        "after",
        "X_ERROR",
        "all_measures",
        2.0,
        "Init",
        "qubit_mean",
    ),
    (
        "MR",
        "all_measures",
        "after",
        "DEPOLARIZE1",
        "idle",
        2.0,
        "ResonatorIdle",
        "qubit_mean",
    ),
    ("MR", "all_measures", "after", "DEPOLARIZE1", "idle", 0.1, "Idle", "qubit_mean"),
    ("M", "data", "before", "X_ERROR", "all_qubits", 5.0, None, "qubit_mean"),
    ("M", "data", "before", "DEPOLARIZE1", "idle", 2.0, None, "qubit_mean"),
]


def test_si1000_prices_each_operation_as_the_standard_model():
    assert _flat(si1000()) == SI1000


def test_site_scaled_prices_single_qubit_channels_at_ten_times_si1000():
    scaled = _flat(si1000_site_scaled())

    for base, row in zip(SI1000, scaled):
        factor = 1 if base[3] == "DEPOLARIZE2" else 10
        assert row[:5] == base[:5] and row[6:] == base[6:]
        assert row[5] == pytest.approx(factor * base[5])


def test_sctile_injects_si1000_by_default():
    assert _flat(SCTile(3).ruleset) == _flat(si1000())


def test_each_call_builds_a_ruleset_of_its_own():
    first, second = si1000(), si1000()
    first.add_rule(InjectionRule("H", "any", [], []))

    assert len(second.rules) == len(SI1000_OPERATIONS)


SI1000_OPERATIONS = ["R", "H", "CX", "MR", "M"]


class TestSiteScaledRates:
    def _circuit_at(self, p):
        chip = Chip(5, 5)
        chip.generate_uniform_noise(p)
        tile = SCTile(3)
        tile.ruleset = si1000_site_scaled()
        chip.add_tile(tile, (0, 0))
        return tile.circuit

    def test_builds_a_circuit_up_to_the_largest_valid_site_rate(self):
        assert "X_ERROR(1)" in str(self._circuit_at(0.02))

    def test_a_site_rate_that_overflows_a_channel_names_the_rule(self):
        with pytest.raises(ValueError, match="'Measure'.*not a probability"):
            self._circuit_at(0.03)
