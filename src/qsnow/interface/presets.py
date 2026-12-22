"""Named noise-injection rulesets, ready to hand to a tile.

`tile.ruleset = si1000()`
"""

from __future__ import annotations

from .rules import ChannelRule, InjectionRule, Ruleset

__all__ = ["si1000", "si1000_site_scaled"]


def _si1000(single_qubit: float) -> Ruleset:
    """Return SI1000 with every single-qubit channel scaled by `single_qubit`.

    SI1000 prices a circuit in units of one rate p: two-qubit gates at p, single-qubit
    Cliffords and idling at p/10, initialisation and resonator idling at 2p, and
    measurement at 5p. Here p is read per operation: the coupler for a two-qubit gate,
    the qubits it acts on otherwise. As in the paper's Table 1, the rules stack: a qubit
    idling while others are measured or reset gets both Idle and ResonatorIdle.
    Preparation and readout are covered in both bases: `R`/`M` get X flips and `RX`/`MX`
    get Z flips, so `memory_x` and `memory_z` tiles carry the same noise.

    Args:
        single_qubit: The multiplier on every single-qubit channel; 1 is SI1000 itself.
    """

    def rate(scalar: float) -> float:
        return scalar * single_qubit

    return Ruleset(
        [
            InjectionRule(
                "R",
                "all_qubits",
                before=[],
                after=[ChannelRule("X_ERROR", "all_qubits", rate(2.0), name="Init")],
            ),
            InjectionRule(
                "RX",
                "data",
                before=[],
                after=[ChannelRule("Z_ERROR", "active", rate(2.0), name="Init")],
            ),
            InjectionRule(
                "H",
                "x_measures",
                before=[],
                after=[
                    ChannelRule("DEPOLARIZE1", "active", rate(0.1), name="Clifford1"),
                    ChannelRule("DEPOLARIZE1", "idle", rate(0.1), name="Idle"),
                ],
            ),
            InjectionRule(
                "CX",
                "any",
                before=[],
                after=[
                    ChannelRule(
                        "DEPOLARIZE2", "active", 1.0, name="Clifford2", source="coupler"
                    ),
                    ChannelRule("DEPOLARIZE1", "idle", rate(0.1), name="Idle"),
                ],
            ),
            InjectionRule(
                "MR",
                "all_measures",
                before=[
                    ChannelRule("X_ERROR", "all_measures", rate(5.0), name="Measure"),
                    ChannelRule("DEPOLARIZE1", "idle", rate(2.0), name="ResonatorIdle"),
                    ChannelRule("DEPOLARIZE1", "idle", rate(0.1), name="Idle"),
                ],
                after=[
                    ChannelRule("X_ERROR", "all_measures", rate(2.0), name="Init"),
                    ChannelRule("DEPOLARIZE1", "idle", rate(2.0), name="ResonatorIdle"),
                    ChannelRule("DEPOLARIZE1", "idle", rate(0.1), name="Idle"),
                ],
            ),
            InjectionRule(
                "M",
                "data",
                before=[
                    ChannelRule("X_ERROR", "all_qubits", rate(5.0)),
                    ChannelRule("DEPOLARIZE1", "idle", rate(2.0)),
                ],
                after=[],
            ),
            InjectionRule(
                "MX",
                "data",
                before=[
                    ChannelRule("Z_ERROR", "active", rate(5.0), name="Measure"),
                    ChannelRule("DEPOLARIZE1", "idle", rate(2.0), name="ResonatorIdle"),
                ],
                after=[],
            ),
        ]
    )


def si1000() -> Ruleset:
    """Return the SI1000 ruleset, `SCTile`'s default.

    From Gidney, Newman, Fowler & Broughton, "A Fault-Tolerant Honeycomb Memory",
    Quantum 5, 605 (2021). The rate p is the two-qubit gate rate, so single-qubit
    operations cost fractions of it.
    """
    return _si1000(single_qubit=1.0)


def si1000_site_scaled() -> Ruleset:
    """Return SI1000 with the site rate as the single-qubit unit.

    Single-qubit operations cost 10x their SI1000 share of the site rate p_q, and
    two-qubit gates the coupler rate p_c. Suited to chips whose sites and couplers
    carry separately calibrated rates, where p_q already is a single-qubit error rate
    rather than a two-qubit one.

    Measurement costs 50 p_q, so site rates must stay at or below 0.02; above that
    the ruleset raises when a circuit is built.
    """
    return _si1000(single_qubit=10.0)
