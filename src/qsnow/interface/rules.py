"""Noise-injection rules and the `Ruleset` that applies them to a tile's circuit.

An `InjectionRule` fires on a named STIM operation when its trigger passes, then
applies `ChannelRule`s before or after it to the qubits a filter selects, each priced
by a rate source.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, List, Literal, Optional, TypeAlias, Union

from .models import Coord, Coupler, Qubit

__all__ = [
    "ChannelRule",
    "CouplerLookup",
    "Filter",
    "FilterFunc",
    "InjectionRule",
    "RateFunc",
    "Ruleset",
    "Source",
    "Trigger",
    "TriggerFunc",
    "is_annotation",
    "is_collapsing",
    "is_measurement",
    "is_noise_channel",
    "is_reset",
    "is_single_qubit",
    "is_two_qubit",
    "is_two_qubit_noise_channel",
]

# ------------------------------------------------------------------
# Relevant gate name refs
# ------------------------------------------------------------------
# TODO - move these into a the default typing/object file for the when refactor to the /rules subfolder
_NOISE_CHANNEL_OPS = [
    "CORRELATED_ERROR",
    "DEPOLARIZE1",
    "DEPOLARIZE2",
    "E",
    "ELSE_CORRELATED_ERROR",
    "PAULI_CHANNEL_1",
    "PAULI_CHANNEL_2",
    "X_ERROR",
    "Y_ERROR",
    "Z_ERROR",
]
_MULTI_Q_NOISE_CHANNEL_OPS = ["CORRELATED_ERROR", "DEPOLARIZE2", "PAULI_CHANNEL_2"]
# Depolarizing rates past full mixing, which STIM cannot build an error model from.
_MAX_RATE = {"DEPOLARIZE1": 3 / 4, "DEPOLARIZE2": 15 / 16}
_TWO_CLIFFORD_OPS = [
    "CNOT",
    "CX",
    "CY",
    "CZ",
    "ISWAP",
    "ISWAP_DAG",
    "SQRT_XX",
    "SQRT_XX_DAG",
    "SQRT_YY",
    "SQRT_YY_DAG",
    "SQRT_ZZ",
    "SQRT_ZZ_DAG",
    "SWAP",
    "XCX",
    "XCY",
    "XCZ",
    "YCX",
    "YCY",
    "YCZ",
    "ZCX",
    "ZCY",
    "ZCZ",
]
_SINGLE_CLIFFORD_OPS = [
    "C_XYZ",
    "C_ZYX",
    "H",
    "H_XY",
    "H_XZ",
    "H_YZ",
    "S",
    "SQRT_X",
    "SQRT_X_DAG",
    "SQRT_Y",
    "SQRT_Y_DAG",
    "SQRT_Z",
    "SQRT_Z_DAG",
    "S_DAG",
]
_PAULI_OPS = ["I", "X", "Y", "Z"]
_MEASURE_OPS = ["M", "MPP", "MR", "MRX", "MRY", "MRZ", "MX", "MY", "MZ"]
_RESETS_OPS = ["R", "RX", "RY", "RZ", "MR", "MRX", "MRY", "MRZ"]
_ANNOTATION_OPS = [
    "DETECTOR",
    "OBSERVABLE_INCLUDE",
    "QUBIT_COORDS",
    "SHIFT_COORDS",
    "TICK",
    "REPEAT",
]

# ------------------------------------------------------------------
# Operational bool helpers
# ------------------------------------------------------------------


def is_noise_channel(name) -> bool:
    """Whether `name` is a STIM noise channel."""
    return name in _NOISE_CHANNEL_OPS


def is_two_qubit_noise_channel(name) -> bool:
    """Whether `name` is a noise channel on two or more qubits at once."""
    return name in _MULTI_Q_NOISE_CHANNEL_OPS


def is_two_qubit(name) -> bool:
    """Whether `name` is a two-qubit Clifford gate."""
    return name in _TWO_CLIFFORD_OPS


def is_single_qubit(name) -> bool:
    """Whether `name` is a single-qubit Clifford or Pauli gate."""
    return name in _SINGLE_CLIFFORD_OPS or name in _PAULI_OPS


def is_reset(name) -> bool:
    """Whether `name` resets its qubits, measure-and-reset included."""
    return name in _RESETS_OPS


def is_measurement(name) -> bool:
    """Whether `name` measures its qubits, measure-and-reset included."""
    return name in _MEASURE_OPS


def is_collapsing(name) -> bool:
    """Whether `name` measures or resets its qubits."""
    return name in _RESETS_OPS or name in _MEASURE_OPS


def is_annotation(name) -> bool:
    """Whether `name` is an annotation or `REPEAT` rather than an operation."""
    return name in _ANNOTATION_OPS


# ------------------------------------------------------------------
# Rule triggers -> When to trigger the rule
# ------------------------------------------------------------------


# TODO - move these to a _default_triggers/_default_filters file or something along those lines
def _blank_trigger(targ_indexes: List[List[int]], qubits: Dict[int, Qubit]) -> bool:
    return False


def _any_qubits_trigger(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> bool:
    return True


def _all_qubits_trigger(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> bool:
    return all(all(k in qubits for k in i) for i in targ_indexes)


def _data_trigger(targ_indexes: List[List[int]], qubits: Dict[int, Qubit]) -> bool:
    return all(all(qubits.get(t, Qubit()).is_data() for t in i) for i in targ_indexes)


def _all_measures_trigger(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> bool:
    return all(
        all(qubits.get(t, Qubit()).is_measure() for t in i) for i in targ_indexes
    )


def _x_measures_trigger(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> bool:
    return all(
        all(qubits.get(t, Qubit()).is_x_measure() for t in i) for i in targ_indexes
    )


def _z_measures_trigger(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> bool:
    return all(
        all(qubits.get(t, Qubit()).is_z_measure() for t in i) for i in targ_indexes
    )


# -----------------------------------------------------------------------
# Rule filters -> What the qubits specific channels should be applied to
# -----------------------------------------------------------------------


def _blank_filter(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> List[List[int]]:
    return []


def _all_qubits_filter(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> List[List[int]]:
    return [[k] for k in qubits]


def _active_filter(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> List[List[int]]:
    return targ_indexes


def _idle_filter(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> List[List[int]]:
    active = {t for group in targ_indexes for t in group}
    return [[k] for k in qubits if k not in active]


def _all_measures_filter(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> List[List[int]]:
    return [[k] for k, v in qubits.items() if v.is_measure()]


def _data_filter(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> List[List[int]]:
    return [[k] for k, v in qubits.items() if v.is_data()]


def _x_measures_filter(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> List[List[int]]:
    return [[k] for k, v in qubits.items() if v.is_x_measure()]


def _z_measures_filter(
    targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
) -> List[List[int]]:
    return [[k] for k, v in qubits.items() if v.is_z_measure()]


# -----------------------------------------------------------------------
# Rate sources -> Where a channel's error rate is read from
# -----------------------------------------------------------------------
# A channel rule already says *what* channel and *which* qubits; a source says where its
# rate comes from. Keeping that a named, swappable axis is what lets an edge-owned rate
# (a Coupler) coexist with the endpoint-derived rates every single-qubit rule still wants.


def _qubit_mean_source(targets, qubits, coupler_at) -> float:
    """The mean rate of the qubits in the group; the default source."""
    return mean([qubits[i].noise.p for i in targets])


def _qubit_max_source(targets, qubits, coupler_at) -> float:
    """The worst rate among the qubits in the group."""
    return max(qubits[i].noise.p for i in targets)


def _coupler_source(targets, qubits, coupler_at) -> float:
    """The rate owned by the coupler joining a pair of qubits.

    Raises rather than falling back to an endpoint average: a two-qubit gate on a pair the
    chip does not physically couple is a modelling error, and silently averaging it would
    hide exactly the defect this source exists to expose. Register a custom source if you
    want lenient behavior.
    """
    if len(targets) != 2:
        raise ValueError(
            f"The 'coupler' rate source needs exactly 2 target qubits, got {len(targets)}. "
            "Pair it with a filter that preserves operand groups, such as 'active'."
        )
    a, b = (qubits[i].loc for i in targets)
    coupler = coupler_at(a, b)
    if coupler is None:
        raise ValueError(
            f"No coupler joins {a} and {b}, so the 'coupler' rate source cannot price an "
            "operation across them. The gate spans a non-adjacent pair."
        )
    return coupler.noise.p


# ------------------------------------------------------------------
# Basic rule setups
# ------------------------------------------------------------------


# TODO - move these to a rule_types or something along those lines
TriggerFunc: TypeAlias = Callable[
    [List[List[int]], Dict[int, Qubit]], bool
]  # specifies when to trigger rule
FilterFunc: TypeAlias = Callable[
    [List[List[int]], Dict[int, Qubit]], List[List[int]]
]  # specifies what (qubits) to trigger the rule on
CouplerLookup: TypeAlias = Callable[
    [Coord, Coord], Optional[Coupler]
]  # resolves the coupler joining two chip coordinates, or None
RateFunc: TypeAlias = Callable[
    [List[int], Dict[int, Qubit], CouplerLookup], float
]  # specifies where the rule's error rate is read from


@dataclass
class Filter:
    """A named selector of the qubits a channel is applied to.

    Attributes:
        name: The name `ChannelRule.filter` refers to.
        func: Maps an operation's target groups and the tile's qubits (by STIM index)
            to the target groups the channel is applied to. The default selects
            nothing.
    """

    name: str = "empty"
    func: FilterFunc = _blank_filter


@dataclass
class Trigger:
    """A named predicate deciding whether an `InjectionRule` fires on an operation.

    Attributes:
        name: The name `InjectionRule.trigger` refers to.
        func: Maps an operation's target groups and the tile's qubits (by STIM index)
            to whether the rule fires. The default never fires.
    """

    name: str = "empty"
    func: TriggerFunc = _blank_trigger


@dataclass
class Source:
    """A named rate axis: where a channel's unscaled error rate is read from.

    Attributes:
        name: The name `ChannelRule.source` refers to.
        func: Maps one target group, the tile's qubits (by STIM index) and a
            `CouplerLookup` to a rate. The default is the qubit mean, so an
            unrecognized source name still prices a channel, where an unknown
            trigger or filter matches nothing.
    """

    name: str = "qubit_mean"
    func: RateFunc = _qubit_mean_source


@dataclass
class ChannelRule:
    """A noise channel to emit around an operation, on the qubits a filter selects.

    Attributes:
        channel: The STIM noise channel to emit.
        filter: The name of the `Filter` choosing which qubits the channel is applied
            to.
        scalar: The multiplier on the source's rate.
        name: An optional label, used in `repr` and error messages.
        source: The name of the `Source` the unscaled rate is read from.
    """

    channel: Literal[
        "CORRELATED_ERROR",
        "DEPOLARIZE1",
        "DEPOLARIZE2",
        "E",
        "ELSE_CORRELATED_ERROR",
        "PAULI_CHANNEL_1",
        "PAULI_CHANNEL_2",
        "X_ERROR",
        "Y_ERROR",
        "Z_ERROR",
    ]
    filter: Union[
        Literal[
            "active",
            "idle",
            "all_qubits",
            "all_measures",
            "data",
            "x_measures",
            "z_measures",
        ],
        str,
    ]
    scalar: float = 1.0
    name: Optional[str] = None
    # Declared last so no positional caller of the fields above breaks.
    source: Union[
        Literal["qubit_mean", "qubit_max", "coupler"],
        str,
    ] = "qubit_mean"

    def __repr__(self) -> str:
        return f"ChannelRule({f'name={self.name},' if self.name is not None else ''}channel={self.channel}, on_qubits={self.filter}, rate={self.scalar}p, from={self.source})"


@dataclass
class InjectionRule:
    """Noise channels to emit around each instance of one STIM operation.

    Attributes:
        operation: The STIM operation the rule matches.
        trigger: The name of the `Trigger` deciding whether the rule fires on an
            instance; the channels are applied only if it passes.
        before: Channels emitted before the operation.
        after: Channels emitted after the operation.
        exclusive: Once this rule fires, no lower-priority rule is checked for that
            instruction.
        name: An optional label, used in `repr`.
    """

    operation: str
    trigger: Union[
        Literal[
            "any", "all_qubits", "all_measures", "data", "x_measures", "z_measures"
        ],
        str,
    ]
    before: List[ChannelRule] = field(default_factory=list)
    after: List[ChannelRule] = field(default_factory=list)
    exclusive: bool = False
    name: Optional[str] = None

    def __repr__(self) -> str:
        return f"InjectionRule({f'name={self.name},' if self.name is not None else ''}gate={self.operation}, on_qubits={self.trigger}, before = [{', '.join([str(r) for r in self.before])}], after = [{','.join([str(r) for r in self.after])}])"


_DEFAULT_FILTERS: List[Filter] = [
    Filter("active", _active_filter),
    Filter("idle", _idle_filter),
    Filter("all_qubits", _all_qubits_filter),
    Filter("all_measures", _all_measures_filter),
    Filter("data", _data_filter),
    Filter("x_measures", _x_measures_filter),
    Filter("z_measures", _z_measures_filter),
]
_DEFAULT_SOURCES: List[Source] = [
    Source("qubit_mean", _qubit_mean_source),
    Source("qubit_max", _qubit_max_source),
    Source("coupler", _coupler_source),
]
_DEFAULT_TRIGGERS: List[Trigger] = [
    Trigger("any", _any_qubits_trigger),
    Trigger("all_qubits", _all_qubits_trigger),
    Trigger("all_measures", _all_measures_trigger),
    Trigger("data", _data_trigger),
    Trigger("x_measures", _x_measures_trigger),
    Trigger("z_measures", _z_measures_trigger),
]


# The built-in triggers and filters that select qubits by their CSS type.
_CSS_TYPED_NAMES = frozenset({"all_measures", "data", "x_measures", "z_measures"})


class Ruleset:
    """Ordered `InjectionRule`s plus the triggers, filters and sources they name.

    Order is priority: index 0 is checked first. The built-in triggers, filters and
    sources are registered on construction; custom ones are added by name.

    Args:
        injection_rules: The rules, highest priority first.
    """

    def __init__(self, injection_rules: Optional[List[InjectionRule]] = None):
        # Copied, so neither a constructor default nor a caller's list is ever aliased
        # between rulesets: adding a rule to one tile must not add it to every other.
        self._rules: List[InjectionRule] = (
            list(injection_rules) if injection_rules else []
        )
        self._filters: Dict[str, Filter] = {f.name: f for f in _DEFAULT_FILTERS}
        self._triggers: Dict[str, Trigger] = {t.name: t for t in _DEFAULT_TRIGGERS}
        self._sources: Dict[str, Source] = {s.name: s for s in _DEFAULT_SOURCES}

    def custom_names(self) -> List[str]:
        """Names of the triggers, filters and sources registered beyond the built-ins.

        These hold arbitrary callables, so a serialized ruleset cannot carry them.
        """
        return sorted(
            (self._triggers.keys() - {t.name for t in _DEFAULT_TRIGGERS})
            | (self._filters.keys() - {f.name for f in _DEFAULT_FILTERS})
            | (self._sources.keys() - {s.name for s in _DEFAULT_SOURCES})
        )

    def needs_css_types(self) -> bool:
        """Whether any rule selects qubits by CSS type (data, X or Z measure).

        Such rules match nothing on a tile whose qubits have no CSS type.
        """
        return any(
            rule.trigger in _CSS_TYPED_NAMES
            or any(c.filter in _CSS_TYPED_NAMES for c in [*rule.before, *rule.after])
            for rule in self._rules
        )

    # ------------------------------------------------------------------
    # Triggers
    # ------------------------------------------------------------------
    @property
    def triggers(self) -> List[Trigger]:
        """The registered triggers."""
        return list(self._triggers.values())

    def add_trigger(self, new_trigger: Trigger):
        """Register `new_trigger`, replacing any trigger of the same name."""
        self._triggers[new_trigger.name] = new_trigger

    def remove_trigger(self, trigger_name: str):
        """Unregister the trigger named `trigger_name`.

        Raises:
            KeyError: If no trigger has that name.
        """
        self._triggers.pop(trigger_name)

    def check_trigger(
        self, name: str, targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
    ) -> bool:
        """Whether the trigger named `name` passes; an unregistered name never does.

        Args:
            name: The trigger's name.
            targ_indexes: The operation's targets by STIM index, one group per gate
                application.
            qubits: The tile's qubits by STIM index.
        """
        return self._triggers.get(name, Trigger()).func(targ_indexes, qubits)

    # ------------------------------------------------------------------
    # Filters
    # ------------------------------------------------------------------
    @property
    def filters(self) -> List[Filter]:
        """The registered filters."""
        return list(self._filters.values())

    def add_filter(self, new_filter: Filter):
        """Register `new_filter`, replacing any filter of the same name."""
        self._filters[new_filter.name] = new_filter

    def remove_filter(self, filter_name: str):
        """Unregister the filter named `filter_name`.

        Raises:
            KeyError: If no filter has that name.
        """
        self._filters.pop(filter_name)

    def apply_filter(
        self, name: str, targ_indexes: List[List[int]], qubits: Dict[int, Qubit]
    ) -> List[List[int]]:
        """Return the target groups the filter named `name` selects.

        An unregistered name selects nothing.

        Args:
            name: The filter's name.
            targ_indexes: The operation's targets by STIM index, one group per gate
                application.
            qubits: The tile's qubits by STIM index.
        """
        return self._filters.get(name, Filter()).func(targ_indexes, qubits)

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------
    @property
    def sources(self) -> List[Source]:
        """The registered rate sources."""
        return list(self._sources.values())

    def add_source(self, new_source: Source):
        """Register `new_source`, replacing any source of the same name."""
        self._sources[new_source.name] = new_source

    def remove_source(self, source_name: str):
        """Unregister the source named `source_name`.

        Raises:
            KeyError: If no source has that name.
        """
        self._sources.pop(source_name)

    def uses_source(self, source_name: str) -> bool:
        """Whether any channel rule is priced from the source named `source_name`."""
        return any(
            channel.source == source_name
            for rule in self._rules
            for channel in (*rule.before, *rule.after)
        )

    def rate_for(
        self,
        channel_rule: ChannelRule,
        targets: List[int],
        qubits: Dict[int, Qubit],
        coupler_at: CouplerLookup,
    ) -> float:
        """Return the rate a channel rule emits: its source's value times its scalar.

        The single place a rate is decided, so scaling and sourcing stay one concern
        that a ruleset owns rather than something the circuit emitter open-codes.

        Args:
            channel_rule: The rule being priced.
            targets: The STIM qubit indices the operation acts on.
            qubits: STIM index to chip qubit, for the qubits the rule reads.
            coupler_at: Looks up the coupler joining two chip coordinates.

        Returns:
            The channel's probability.

        Raises:
            ValueError: If the scaled rate is negative or past the channel's maximum
                (`_MAX_RATE`), naming the rule, so the failure surfaces here rather
                than inside STIM later.
        """
        base = self._sources.get(channel_rule.source, Source()).func(
            targets, qubits, coupler_at
        )
        rate = base * channel_rule.scalar
        cap = _MAX_RATE.get(channel_rule.channel, 1.0)
        if not 0.0 <= rate <= cap:
            raise ValueError(
                f"Rule {channel_rule.name or channel_rule.channel!r} prices its "
                f"{channel_rule.channel} at {rate:.4g} ({channel_rule.scalar:g} x the "
                f"{channel_rule.source} rate {base:.4g}), outside the [0, {cap:g}] "
                f"{channel_rule.channel} accepts. Lower the chip's rates or the rule's "
                "scalar."
            )
        return rate

    # ------------------------------------------------------------------
    # Rules
    # ------------------------------------------------------------------
    @property
    def rules(self):
        """The injection rules, highest priority first."""
        return self._rules

    def add_rule(
        self, injection_rule: InjectionRule, priority_index: Optional[int] = None
    ) -> None:
        """Insert `injection_rule` at `priority_index`, or append it when None.

        Raises:
            ValueError: If `priority_index` is outside `0` to `len(rules)`; the upper
                end appends, as None does.
        """
        if not (self._validate_rule_index(priority_index, inserting=True)):
            raise ValueError(
                f"Priority index {priority_index} is out of range for "
                f"{len(self._rules)} rules; leave it as None to add the rule last."
            )
        if priority_index is not None:
            self._rules.insert(priority_index, injection_rule)
        else:
            self._rules.append(injection_rule)

    def pop_rule(self, priority_index: int) -> InjectionRule:
        """Remove and return the rule at `priority_index`.

        Raises:
            ValueError: If `priority_index` is not the index of an existing rule.
        """
        if not (self._validate_rule_index(priority_index)):
            raise ValueError(
                f"Priority index {priority_index} is out of range for "
                f"{len(self._rules)} rules."
            )
        return self._rules.pop(priority_index)

    def _validate_rule_index(
        self, index: Optional[int], *, inserting: bool = False
    ) -> bool:
        # `is None`, not truthiness: index 0 is the highest priority, not "no index".
        # An insertion may also land one past the last rule.
        return index is None or 0 <= index < len(self._rules) + inserting

    # ------------------------------------------------------------------
    # Misc.
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return "\n".join([f"{i}:{r}" for i, r in enumerate(self.rules)])
