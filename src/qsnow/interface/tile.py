"""Logical tiles: Stim circuits anchored to a coordinate frame, and their noise."""

from __future__ import annotations

import logging
from copy import deepcopy
from functools import cached_property
from typing import TYPE_CHECKING, Dict, FrozenSet, List, Literal, Optional, Tuple, Union
from warnings import warn

from stim import Circuit, CircuitRepeatBlock, gate_data

from .grid import Grid
from .lattice import CHECKERBOARD, Lattice
from .models import Coord, CSSType, Qubit, ShiftFunction, Status, Tag, TileSpec
from .rules import Ruleset

if TYPE_CHECKING:
    from .chip import Chip

__all__ = [
    "LogicalTile",
]

logger = logging.getLogger(__name__)


class LogicalTile(Grid):
    """A Stim circuit anchored to a coordinate frame.

    To place a tile on a chip, use `chip.add_tile` with a specified origin coordinate.
    The tile keeps the noiseless circuit it was built from (`base_circuit`) and a
    working copy that shifts rewrite, whose qubit positions `_c2i` maps to their Stim
    indices.

    Args:
        base_circuit: The circuit the tile is built from; any noise in it is dropped.
        origin: An offset added to every qubit coordinate of the circuit.
        initial_shift: Re-expresses the circuit's coordinate plane once, before
            `origin` applies, e.g. mapping a half-step grid onto integers:
            `lambda *yx: (yx[1]*2, yx[0]*2)`. Copies keep the shifted circuit.
        x_buffer: Coordinate columns of buffer added past the circuit's extent.
        y_buffer: Coordinate rows of buffer added past the circuit's extent.
        ruleset: The noise-injection rules; the tile type's default if not given.
        tag: The tile's annotation.
        spec: The reconstruction fields read by the serialize importers and `copy`; by
            default a `TileSpec` naming the tile's type.
        lattice: The lattice the tile's qubits lie on, or `"auto"` to infer it from the
            circuit's coordinates.

    Raises:
        ValueError: If either buffer is negative.
    """

    spec: TileSpec

    def __init__(
        self,
        base_circuit: Circuit,
        origin: Coord = (0, 0),
        *,
        initial_shift: Optional[ShiftFunction] = None,
        x_buffer: int = 1,
        y_buffer: int = 1,
        ruleset: Optional[Ruleset] = None,
        tag: Optional[Tag] = None,
        spec: Optional[TileSpec] = None,
        lattice: Union[Lattice, Literal["auto"]] = CHECKERBOARD,
    ):
        if x_buffer < 0 or y_buffer < 0:
            raise ValueError(
                f"Buffer values cannot be lower than 0. Given x_buffer of {x_buffer} and y_buffer of {y_buffer}"
            )

        if lattice == "auto":
            lattice = Lattice.infer(base_circuit.get_final_qubit_coordinates().values())
        # buffers are kept so copy()/serialization can rebuild an identical tile
        self._x_buffer, self._y_buffer = x_buffer, y_buffer

        # Resolved before Grid.__init__ so they are usable during init; Grid stores
        # this same tag object.
        self.tag = tag if tag is not None else Tag()
        self.spec = (
            spec if spec is not None else TileSpec(tile_type=type(self).__name__)
        )

        # Initialized outside _update, as the circuit must exist first.
        self._base_circuit = base_circuit.without_noise().copy()
        self._circuit = base_circuit.without_noise().copy()
        self._c2i = self._extract_c2i_map()

        # `initial_shift` is the only change ever made to _base_circuit, which copies
        # use as their template. It re-expresses the circuit's coordinate plane, e.g.
        # mapping a half-step grid onto integers: lambda *yx: (yx[1]*2, yx[0]*2).
        if initial_shift:
            self._base_circuit = self._shift_circuit_level_coordinates(initial_shift)
            self._update(new_circuit=self._base_circuit.copy(), new_qubits=None)
        if any(origin):
            self._update(
                new_circuit=self._shift_circuit_level_coordinates(
                    lambda *yx: (yx[0] + origin[0], yx[1] + origin[1])
                ),
                new_qubits=None,
                new_origin=origin,
            )

        self._chip = None

        # TODO add this as an accessible property
        self._ruleset = ruleset if ruleset else self._init_ruleset()

        # The circuit's own extent, then the buffer around it.
        length, height = (int(b + 1) for b in self.circuit_bound)

        super().__init__(
            length=length + x_buffer,
            height=height + y_buffer,
            origin=self.circuit_origin,
            tag=self.tag,
            lattice=lattice,
        )

    def _init_tile_qubit_status(self):
        for c in self._qubits.keys():
            self.chip.loc(c).status = Status.ANCILLA
        for c in self._c2i.keys():
            self.chip.loc(c).status = Status.LOGICAL

    # TODO - formalize the inheritance structure/relation between parent class (LogicalTile) and child (implementable code-specific tiles)
    # NOTE - default logicaltile does not deal with typing. typing is dependent on specific code constructions. this could change, likely to use a default noise ruleset like the `SCTile`
    def _init_tile_qubit_types(self):
        pass

    def _init_ruleset(self) -> Ruleset:
        return Ruleset()

    # ------------------------------------------------------------------
    # Tile properties
    # ------------------------------------------------------------------
    @property
    def circuit(self) -> Circuit:
        """The tile's circuit, with noise injected from its placement on the chip.

        The noise is re-injected on every access: the tile's ruleset prices it from the
        rates of the chip qubits and couplers the tile covers.

        Raises:
            AttributeError: If the tile is not placed on a chip; read `base_circuit`
                before placement.
        """
        if not self.initialized():
            raise AttributeError(
                "Tile has not been initialized to a chip. To access underlying circuit before initialization, use `tile.base_circuit`."
            )
        return self._inject_circuit_noise()

    @property
    def base_circuit(self) -> Circuit:
        """The noiseless circuit the tile was built from, after any `initial_shift`."""
        return self._base_circuit

    @cached_property
    def gate_offsets(self) -> FrozenSet[Coord]:
        """The coordinate steps between the two qubits of each two-qubit gate.

        A chip can run the tile only if its couplers join sites these steps apart.
        Shifting the tile leaves them unchanged, so they are read once, from the base
        circuit.
        """
        coords = self._base_circuit.get_final_qubit_coordinates()

        def offsets(circuit: Circuit):
            for instr in circuit:
                if isinstance(instr, CircuitRepeatBlock):
                    yield from offsets(instr.body_copy())
                elif gate_data(instr.name).is_two_qubit_gate:
                    targets = instr.targets_copy()
                    for a, b in zip(targets[::2], targets[1::2]):
                        if all(t.is_qubit_target and t.value in coords for t in (a, b)):
                            (ax, ay), (bx, by) = (coords[t.value][:2] for t in (a, b))
                            yield (int(bx - ax), int(by - ay))

        return frozenset(offsets(self._base_circuit))

    @staticmethod
    def _origin_of(circuit: Circuit) -> Coord:
        """The upper-leftmost qubit coordinate a circuit is expressed in."""
        coords = list(circuit.get_final_qubit_coordinates().values())
        return tuple(min(coord) for coord in zip(*coords))[:2]

    @property
    def circuit_origin(self) -> Coord:
        """The upper-leftmost qubit coordinate within the tile's circuit."""
        return self._origin_of(self._circuit)

    @property
    def circuit_bound(self) -> Coord:
        """The bottom-rightmost qubit coordinate within the tile's circuit."""
        coords = list(self._circuit.get_final_qubit_coordinates().values())
        return tuple(max(coord) for coord in zip(*coords))[:2]

    @property
    def chip(self) -> Chip:
        """The chip the tile is placed on.

        Raises:
            AttributeError: If the tile is not placed on a chip.
        """
        if not self._chip:
            raise AttributeError("Chip not assigned for the requested tile.")
        return self._chip

    @property
    def qubits(self) -> List[Qubit]:
        """The chip qubits the tile covers, buffer included, as a flat list.

        Raises:
            AttributeError: If the tile is not placed on a chip.
        """
        if not self.initialized():
            raise AttributeError(
                "Tile has no underlying qubits as the tile has not been assigned a chip"
            )
        return super().qubits

    @property
    def dims(self) -> Tuple[int, int]:
        """The tile's size in unit cells, as `unit_dims` gives it."""
        return self.unit_dims

    @property
    def ruleset(self) -> Ruleset:
        """The noise-injection rules applied whenever `circuit` is read."""
        return self._ruleset

    @ruleset.setter
    def ruleset(self, rs: Ruleset):
        self._ruleset = rs

    def summary(self) -> Dict[str, object]:
        """Compact facts about the tile, for display surfaces."""
        return {
            "type": "Generic",
            "dims": self.dims,
            "distance": self.spec.distance or "N/A",
        }

    def qubit_at_index(self, index: int) -> Optional[Qubit]:
        """The qubit at circuit-level `index`, or None if it has no coordinates."""
        coord = self._circuit.get_final_qubit_coordinates().get(index)
        if coord:
            return self.loc((coord[0], coord[1]))
        return None

    def initialized(self) -> bool:
        """Whether the tile is placed on a chip."""
        return self._chip is not None

    # ------------------------------------------------------------------
    # Circuit manipulation
    # ------------------------------------------------------------------
    def _format_instruction_to_str(
        self,
        name: str,
        targets: List[int],
        arg: Optional[List] = None,
        *,
        tag: Optional[str] = None,
    ) -> str:
        arg_s = f"({', '.join(map(str, arg))})" if arg else ""
        targ_s = " ".join(map(lambda x: str(int(x)), targets))
        tag_s = f"[{tag}]" if tag else ""
        return f"{name}{tag_s}{arg_s} {targ_s}"

    # NOTE - All updates to the underlying _circuit and _qubits map are routed through this function
    #       This ensures that all dependent objects (e.g., _c2i) properly reflect any changes to circuit and
    #       that pointers are properly carried through and new objects are not created accidentally (e.g., _qubits)
    def _update(
        self,
        new_circuit: Optional[Circuit] = None,
        new_qubits: Optional[Dict[Coord, Qubit]] = None,
        new_origin: Optional[Coord] = None,
        new_c2i: Optional[Dict[Coord, int]] = None,
    ):
        # A caller that already knows the coord->index map (a translation preserves
        # indices) passes `new_c2i` to skip re-walking the circuit.
        if new_circuit:
            self._circuit = new_circuit
            self._c2i = new_c2i if new_c2i is not None else self._extract_c2i_map()
        # The spatial index is over the old qubits, so it is dropped with them. An
        # empty map (a reset tile) is a real update.
        if new_qubits is not None:
            self._qubits = new_qubits
            self._invalidate_index()
        if new_origin:
            self.origin = new_origin

    # TODO - cleanup
    def _transfer_qubit_metadata(self, o2n_map: Dict[Coord, Coord]):
        # Every old qubit is read and reset before any new one is written, since the
        # old and new footprints overlap.
        o_metadata = {}
        for o in o2n_map:
            q = self.chip.loc(o)
            o_metadata[o] = (q.status, q.type)
            q.reset()
        for o, n in o2n_map.items():
            q = self.chip.loc(n)
            q.status, q.type = o_metadata[o]

    def _scrub_qubits(self):
        for q in self.qubits:
            q.reset()

    def _extract_c2i_map(self) -> Dict[Coord, int]:
        i2c = self._circuit.get_final_qubit_coordinates()
        return {(value[0], value[1]): key for key, value in i2c.items()}

    def _extract_i2q_map(self) -> Dict[int, Qubit]:
        i2c = self._circuit.get_final_qubit_coordinates()
        return {key: self.chip.loc((value[0], value[1])) for key, value in i2c.items()}

    def _shift_map(self, shift_function: ShiftFunction) -> Dict[Coord, Coord]:
        return {coord: shift_function(*coord) for coord in list(self._qubits.keys())}

    def _shift_circuit_level_coordinates(
        self, shift_function: ShiftFunction
    ) -> Circuit:
        circ_arr = []
        # NOTE - Issue with STIM where the circuit iterator does not update type exclusivity to CircuitInstructions when flattening
        for instr in self._circuit:
            match instr.name:
                case "QUBIT_COORDS":
                    circ_arr.append(
                        self._format_instruction_to_str(
                            name=instr.name,
                            targets=[q.qubit_value for q in instr.targets_copy()],  # type: ignore
                            arg=list(shift_function(*instr.gate_args_copy())),  # type: ignore
                        )
                    )
                case "REPEAT":
                    # TODO - probably handle this recursively (since it could be the case that a repeat in a repeat)
                    circ_arr.append(f"REPEAT {instr.repeat_count} {{")
                    circ_arr.extend([str(i) for i in instr.body_copy()])
                    circ_arr.append("}")
                case _:
                    circ_arr.append(str(instr))

        return Circuit("\n".join(circ_arr))

    # ------------------------------------------------------------------
    # General functions
    # ------------------------------------------------------------------

    def assign_chip(self, chip: Chip, new_origin: Coord):
        """Attach the tile to `chip` at `new_origin` and mark the chip qubits it covers.

        `Chip.add_tile` calls this once the placement is validated; place tiles through
        it rather than calling this directly.

        Raises:
            ValueError: If the chip rejects the tile at `new_origin`.
        """
        self._chip = chip

        # shift_by even for a zero shift, which shift_to skips: it selects the qubits
        x0, y0 = self.origin
        x1, y1 = new_origin
        self.shift_by(int(x1 - x0), int(y1 - y0))

        self._init_tile_qubit_status()
        self._init_tile_qubit_types()

    def _carried_state(self) -> Dict[str, object]:
        return {"ruleset": deepcopy(self._ruleset), "tag": deepcopy(self.tag)}

    def copy(self) -> LogicalTile:
        """Return a fresh uninitialized copy: same circuit, ruleset, and annotations."""
        return type(self)(
            self.base_circuit,
            x_buffer=self._x_buffer,
            y_buffer=self._y_buffer,
            spec=deepcopy(self.spec),
            lattice=self.lattice,
            **self._carried_state(),
        )

    def reset(self) -> None:
        """Return the tile to its unplaced state and detach it from its chip.

        The chip qubits it covered are scrubbed, and its circuit and origin are restored
        from the base circuit. The chip's `tiles` list is left as it is; remove a placed
        tile with `Chip.pop_tile` or `Chip.remove_tile`, which call this.
        """
        if self.initialized():
            self._scrub_qubits()
        # A reset tile holds no chip qubits, so a re-placement transfers no statuses.
        # TODO - remove _c2i as a property and just use extract_c2i_map when necessary. It could technically save time to not have to remake the map everytime but
        #       it's hardly being used as is except just to keep track of updating it when necessary so lil bit of a headache for no purpose as is
        # The origin follows the circuit back: every shift preserves
        # `origin == circuit_origin`, and a re-placement shifts from `origin`.
        base = self._base_circuit.copy()
        self._update(new_circuit=base, new_qubits={}, new_origin=self._origin_of(base))
        self._chip = None

    # ------------------------------------------------------------------
    # Tile spatial movements
    # ------------------------------------------------------------------

    # TODO - at some point, just need to start tracking the shifts while only making the shifts on the returned object (i.e., when the circuit is "compiled")
    def shift_by(self, x: int, y: int):
        """Move the placed tile by `(x, y)` coordinate units.

        The new position is judged by `Chip.placement_rejection`, discounting the region
        the tile already holds so that it never overlaps itself. Qubit statuses and
        types move with the tile.

        Raises:
            ValueError: If the chip rejects the new position.
        """
        new_origin, new_bound = self.footprint_for(
            (self.origin[0] + x, self.origin[1] + y), self.length, self.height
        )

        def shift(*coords) -> Coord:
            return (coords[0] + x, coords[1] + y)

        # The region this tile already holds is discounted so it does not overlap
        # itself. A rejected shift of a placed tile is a programming error: it raises.
        rejection = self.chip.placement_rejection(
            self, new_origin, ignoring=(self.origin, self.bound)
        )
        if rejection is not None:
            logger.debug(
                f"Current (O:{self.origin}, B:{self.bound}) ->  New (O:{new_origin}, B:{new_bound})"
            )
            raise ValueError(f"Invalid shift by ({x}, {y}). {rejection.reason}")

        new_qubits = self.chip.select_rect(*new_origin, *new_bound)
        new_circuit = self._shift_circuit_level_coordinates(shift)
        # A translation keeps every circuit index and only moves its coordinate.
        new_c2i = {shift(*c): idx for c, idx in self._c2i.items()}

        if self._qubits:
            self._transfer_qubit_metadata(self._shift_map(shift))

        self._update(
            new_circuit=new_circuit,
            new_qubits=new_qubits,
            new_origin=new_origin,
            new_c2i=new_c2i,
        )

    def shift_to(self, new_origin: Coord):
        """Move the placed tile so that its origin is `new_origin`.

        Raises:
            ValueError: If the chip rejects the new position.
        """
        if new_origin != self.origin:
            x0, y0 = self.origin
            x1, y1 = new_origin
            self.shift_by(int(x1 - x0), int(y1 - y0))

    # ------------------------------------------------------------------
    # Noise channel injection
    # ------------------------------------------------------------------

    # TODO - make debug_tags a global configuration flag when that refactor is up
    def _inject_circuit_noise(self, debug_tags=False) -> Circuit:
        if self._ruleset.needs_css_types() and all(
            q.type == CSSType.UNASSIGNED for q in self.qubits
        ):
            warn(
                "This tile's ruleset has rules for data or measure qubits, but none of "
                "its qubits has a CSS type, so those rules never fire and their noise "
                "is missing from the circuit. Use a code tile such as SCTile, or "
                "subclass LogicalTile and assign types in _init_tile_qubit_types().",
                stacklevel=3,
            )
        i2q = self._extract_i2q_map()
        return Circuit("\n".join(self._process_circuit(self._circuit, i2q, debug_tags)))

    # TODO - the non-flattening of the circuit offers speedups but limits the power of the rulesets in determining rule exclusivity, which will need to be revisted
    def _emit_channels(
        self, channels, operation_targs, i2q, rule, debug_tags
    ) -> List[str]:
        """The noise instructions for one side of an operation.

        One instruction per group the channel's filter selects, priced by the ruleset -
        which is what lets a channel read its rate from a `Coupler` rather than from the
        qubits it lands on.
        """
        emitted: List[str] = []
        for c in channels:
            # debug tags spell out what fired; otherwise the rule's own name, which is
            # None for an unnamed rule and so leaves the instruction untagged
            tag = (
                f"{rule.operation}:{rule.trigger} -> {c.channel}:{c.filter}"
                if debug_tags
                else rule.name
            )
            channel_targs = self._ruleset.apply_filter(c.filter, operation_targs, i2q)
            for targs in channel_targs:
                rate = self._ruleset.rate_for(c, targs, i2q, self.chip.find_coupler)
                emitted.append(
                    self._format_instruction_to_str(
                        name=c.channel, targets=targs, arg=[rate], tag=tag
                    )
                )
        return emitted

    def _process_circuit(self, circuit, i2q, debug_tags=False) -> List[str]:
        circ_arr: List[str] = []
        for instr in circuit:
            if isinstance(instr, CircuitRepeatBlock):
                circ_arr.append(f"REPEAT {instr.repeat_count} {{")
                circ_arr.extend(
                    self._process_circuit(instr.body_copy(), i2q, debug_tags)
                )
                circ_arr.append("}")
            else:
                before = []
                after = []
                for rule in self._ruleset.rules:
                    if instr.name != rule.operation:
                        continue
                    operation_targs = [
                        [t.value for t in a] for a in instr.target_groups()
                    ]  # type: ignore
                    if not self._ruleset.check_trigger(
                        rule.trigger, operation_targs, i2q
                    ):
                        continue
                    before.extend(
                        self._emit_channels(
                            rule.before, operation_targs, i2q, rule, debug_tags
                        )
                    )
                    after.extend(
                        self._emit_channels(
                            rule.after, operation_targs, i2q, rule, debug_tags
                        )
                    )
                    # Exclusivity is a property of a rule that *fired*: one whose
                    # trigger failed said nothing, so lower-priority rules get a turn.
                    if rule.exclusive:
                        break
                circ_arr.extend(before)
                circ_arr.append(str(instr))
                circ_arr.extend(after)

        return circ_arr
