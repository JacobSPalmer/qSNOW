"""JSON import/export for qSNOW objects as flakes.

A flake (`.flake`) is a human-readable JSON file holding everything needed to rebuild
a qSNOW object with the exact same setup, so other tooling or pipelines can read it
without depending on qSNOW itself.

`Chip`, `QuiltedChip`, `LogicalTile` (and code subclasses like `SCTile`),
`ProfilingExp` and the generic `Experiment` all round-trip through flakes:

    from qsnow.helpers.serialize import export_flake, import_flake, import_latest

    export_flake(chip)                # -> qsnow_data/chips/chip_5x5_<timestamp>.flake
    export_flake(quilt)               # -> qsnow_data/chips/quilt_10x5_<timestamp>.flake
    export_flake(tile)                # -> qsnow_data/tiles/tile_rsc_memory_z_d3_<timestamp>.flake
    export_flake(exp, label="exp1")   # -> qsnow_data/experiments/experiment_exp1_<timestamp>.flake
    chip = import_latest("chip")      # newest matching export
    chip = import_flake("qsnow_data/chips/chip_5x5_2026-07-10_12-00-00.flake")
    export_flake(chip, "somewhere/else.flake")  # explicit path, no default naming

Auto-named exports go under the data root, `qsnow_data/` in the working directory
unless `QSNOW_DATA_DIR` or `set_data_dir` names another (see `get_data_dir`).

Exports made within the same second are kept apart by a counter after the timestamp
(`..._12-00-00_1.flake`), so an auto-named export never overwrites another.

Notes:
  - Ruleset injection rules are fully serialized and restored on every tile type,
    code subclasses included. Custom triggers/filters/sources (beyond the built-in
    defaults) hold arbitrary callables and cannot be serialized; a warning is
    raised if any are present at export.
  - Code subclasses (e.g. `SCTile`) are rebuilt through their own constructor
    using the spec's `generator_args`; `tile_from_dict` then restores the stored
    tag and ruleset on top. Additional subclasses are registered with
    `register_tile_type()` and get the same treatment.
  - Exports are stamped with a MAJOR.MINOR.PATCH `format_version` and the qsnow
    release that wrote them (`written_by`); older flakes are upgraded in memory on
    import. Versioning and every migration live in `qsnow.helpers.migrations`, which
    also lists what an export-structure change must do.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from warnings import warn

from stim import Circuit

from qsnow.experiments.experiment import Experiment, ExperimentResults
from qsnow.experiments.profiling.experiment import ProfilingExp
from qsnow.helpers.migrations import _export_stamp, _is_tile_record, _migrate
from qsnow.helpers.paths import (
    claim_stamped_path,
    export_order,
    flake_ref,
    get_data_dir,
    resolve_flake_ref,
    set_data_dir,
)
from qsnow.interface.chip import Chip, LogicalTile
from qsnow.interface.codes.rsc import SCTile
from qsnow.interface.lattice import lattice_by_name
from qsnow.interface.models import ChipSpec, Coord, CouplerKey, Tag, TileSpec
from qsnow.interface.noise import NoiseDistribution
from qsnow.interface.quilt import QuiltedChip
from qsnow.interface.rules import (
    ChannelRule,
    InjectionRule,
    Ruleset,
)

__all__ = [
    "chip_from_dict",
    "chip_spec_from_dict",
    "chip_spec_to_dict",
    "chip_to_dict",
    "experiment_from_dict",
    "experiment_to_dict",
    "export_flake",
    "export_results",
    "from_dict",
    "get_data_dir",
    "import_experiment",
    "import_flake",
    "import_latest",
    "latest_results",
    "list_exports",
    "profiling_exp_from_dict",
    "profiling_exp_to_dict",
    "quilt_from_dict",
    "quilt_to_dict",
    "register_tile_type",
    "results_from_dict",
    "results_to_dict",
    "ruleset_from_dict",
    "ruleset_to_dict",
    "set_data_dir",
    "spec_from_dict",
    "spec_to_dict",
    "summarize_exports",
    "tag_from_dict",
    "tag_to_dict",
    "tile_from_dict",
    "tile_to_dict",
    "to_dict",
]

logger = logging.getLogger(__name__)


def _write_flake(
    obj: Any,
    path: Optional[Union[str, Path]],
    name: str,
    build: Callable[[Path], Dict],
    indent: Optional[int],
) -> Path:
    """Write `build(path)` to `path` as JSON and return `path`.

    The JSON is rendered before the file is opened, so a failed export never leaves
    a truncated flake behind.

    Args:
        obj: The object being exported; picks the data subfolder of an auto-named path.
        path: Where to write. None claims `<name>_<timestamp>.flake` under the data
            root with `claim_stamped_path`, which is removed again if building fails.
        name: The auto-named file's name before the timestamp.
        build: Makes the flake dict; given `path` so it can name files relative to it.
        indent: Passed to `json.dumps`.
    """
    claimed = path is None
    if claimed:
        path = claim_stamped_path(get_data_dir() / _kind(obj).folder, name)
    path = Path(path)
    try:
        text = json.dumps(build(path), indent=indent)
    except BaseException:
        if claimed:
            path.unlink(missing_ok=True)
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# ------------------------------------------------------------------
# Coordinate helpers (JSON object keys must be strings)
# ------------------------------------------------------------------


def _coord_to_key(coord: Coord) -> str:
    return ",".join(str(c) for c in coord)


def _key_to_coord(key: str) -> Coord:
    parts = [float(p) for p in key.split(",")]
    return tuple(int(p) if p.is_integer() else p for p in parts)  # type: ignore


def _coupler_to_key(ends: CouplerKey) -> str:
    return f"{_coord_to_key(ends[0])}|{_coord_to_key(ends[1])}"


def _key_to_coupler(key: str) -> CouplerKey:
    a, b = key.split("|")
    return (_key_to_coord(a), _key_to_coord(b))


# ------------------------------------------------------------------
# Ruleset
# ------------------------------------------------------------------


def ruleset_to_dict(ruleset: Ruleset) -> Dict:
    """Serialize a ruleset's injection rules.

    Warns:
        UserWarning: If the ruleset holds custom triggers, filters or sources; they
            hold callables, are not serialized, and must be re-registered after import.
    """
    custom = ruleset.custom_names()
    if custom:
        warn(
            f"Ruleset contains custom triggers/filters/sources {custom} which hold callables "
            f"and cannot be serialized. They must be re-registered manually after import.",
            stacklevel=2,
        )
    return {
        "rules": [
            {
                "operation": r.operation,
                "trigger": r.trigger,
                "before": [_channel_to_dict(c) for c in r.before],
                "after": [_channel_to_dict(c) for c in r.after],
                "exclusive": r.exclusive,
                "name": r.name,
            }
            for r in ruleset.rules
        ]
    }


def _channel_to_dict(channel: ChannelRule) -> Dict:
    return {
        "channel": channel.channel,
        "filter": channel.filter,
        "scalar": channel.scalar,
        "name": channel.name,
        "source": channel.source,
    }


def ruleset_from_dict(data: Dict) -> Ruleset:
    """Rebuild a `Ruleset` from `ruleset_to_dict` output."""
    return Ruleset(
        [
            InjectionRule(
                operation=r["operation"],
                trigger=r["trigger"],
                before=[ChannelRule(**c) for c in r["before"]],
                after=[ChannelRule(**c) for c in r["after"]],
                exclusive=r["exclusive"],
                name=r["name"],
            )
            for r in data["rules"]
        ]
    )


# ------------------------------------------------------------------
# Tag / TileSpec
# ------------------------------------------------------------------


def tag_to_dict(tag: Tag) -> Dict:
    """Serialize a `Tag`."""
    return {
        "name": tag.name,
        "desc": tag.desc,
        "metadata": tag.metadata,
    }


def tag_from_dict(data: Dict) -> Tag:
    """Rebuild a `Tag` from `tag_to_dict` output."""
    return Tag(
        name=data["name"],
        desc=data["desc"],
        metadata=data["metadata"],
    )


def chip_spec_to_dict(spec: ChipSpec) -> Dict:
    """Serialize a `ChipSpec`, each distribution as its `as_dict()` record."""
    return {
        "noise_model": spec.noise_model.as_dict() if spec.noise_model else None,
        "coupler_model": spec.coupler_model.as_dict() if spec.coupler_model else None,
        "coupler_correlation": spec.coupler_correlation,
        "coupler_mode": spec.coupler_mode,
    }


def chip_spec_from_dict(data: Dict) -> ChipSpec:
    """Rebuild a `ChipSpec` from `chip_spec_to_dict` output; absent fields default."""
    noise_model = data.get("noise_model")
    coupler_model = data.get("coupler_model")
    return ChipSpec(
        noise_model=NoiseDistribution.from_dict(noise_model) if noise_model else None,
        coupler_mode=data.get("coupler_mode", "mean"),
        coupler_model=NoiseDistribution.from_dict(coupler_model)
        if coupler_model
        else None,
        coupler_correlation=data.get("coupler_correlation"),
    )


def spec_to_dict(spec: TileSpec) -> Dict:
    """Serialize a `TileSpec` without its callables."""
    # callables (generator, initial_shift_fn) are not serialized: the generator is
    # rebuilt by code-subclass constructors and the shift is baked into base_circuit
    return {
        "tile_type": spec.tile_type,
        "distance": spec.distance,
        "rounds": spec.rounds,
        "generator_args": spec.generator_args,
    }


def spec_from_dict(data: Dict) -> TileSpec:
    """Rebuild a `TileSpec` from `spec_to_dict` output."""
    return TileSpec(
        tile_type=data["tile_type"],
        distance=data["distance"],
        rounds=data["rounds"],
        generator_args=data["generator_args"],
    )


# ------------------------------------------------------------------
# LogicalTile and code subclasses
# ------------------------------------------------------------------


def tile_to_dict(tile: LogicalTile) -> Dict:
    """Serialize a `LogicalTile` or code subclass into a flake dict."""
    # A tile's grid dimensions are fixed at construction (circuit extent at the construction origin + buffers), while `add_tile`/`shift_by` move the tile
    # without resizing it. So a placed tile is exported against its base circuit and reconstructed fresh at (0, 0); `chip_from_dict` then
    # re-places it at 'origin' via `add_tile`, mirroring the original workflow. An unplaced tile keeps its constructor origin directly.
    # TODO - consider always setting to base_circuit and standarizing this everywhere
    ref_circuit = tile._base_circuit if tile.initialized() else tile._circuit
    coords = list(ref_circuit.get_final_qubit_coordinates().values())
    dims = tuple(int(max(c) + 1) for c in zip(*coords))[:2]
    return {
        "__qsnow__": type(tile).__name__,
        **_export_stamp(),
        "base_circuit": str(tile.base_circuit),
        "origin": list(tile.origin),
        "construct_origin": [0, 0] if tile.initialized() else list(tile.origin),
        "x_buffer": tile.length - dims[0],
        "y_buffer": tile.height - dims[1],
        "lattice": tile.lattice.name,
        "tag": tag_to_dict(tile.tag),
        "spec": spec_to_dict(tile.spec),
        "ruleset": ruleset_to_dict(tile._ruleset),
    }


def _logical_tile_from_dict(data: Dict) -> LogicalTile:
    return LogicalTile(
        base_circuit=Circuit(data["base_circuit"]),
        origin=tuple(data["construct_origin"]),
        x_buffer=data["x_buffer"],
        y_buffer=data["y_buffer"],
        spec=spec_from_dict(data["spec"]),
        lattice=lattice_by_name(data["lattice"]),
    )


def _sc_tile_from_dict(data: Dict) -> SCTile:
    args = data["spec"]["generator_args"]
    return SCTile(
        distance=args["distance"],
        rounds=args["rounds"],
        task=args["task"],
        origin=tuple(data["construct_origin"]),
    )


_TILE_IMPORTERS: Dict[str, Callable[[Dict], LogicalTile]] = {
    "LogicalTile": _logical_tile_from_dict,
    "SCTile": _sc_tile_from_dict,
}


def register_tile_type(name: str, importer: Callable[[Dict], LogicalTile]) -> None:
    """Register how `from_dict` rebuilds a `LogicalTile` subclass.

    Args:
        name: The subclass's name, as written in its flake's `__qsnow__` marker.
        importer: Builds the tile from its flake dict, typically through the subclass
            constructor; the stored tag and ruleset are restored on top afterwards.
    """
    _TILE_IMPORTERS[name] = importer


def tile_from_dict(data: Dict) -> LogicalTile:
    """Rebuild a tile from its flake dict of any format version.

    The importer registered for the tile's type rebuilds it, then the stored tag and
    ruleset are restored on top.

    Warns:
        UserWarning: If the tile type is not registered; it is imported as a generic
            `LogicalTile`.
    """
    data = _migrate(data)
    tile_type = data["__qsnow__"]
    importer = _TILE_IMPORTERS.get(tile_type)
    if importer is None:
        warn(
            f"Unknown tile type '{tile_type}'; importing as a generic LogicalTile. "
            f"Use register_tile_type() to preserve the subclass.",
            stacklevel=2,
        )
        importer = _logical_tile_from_dict
    tile = importer(data)
    # Importers (built-in and `register_tile_type`d alike) rebuild through their
    # constructor, which regenerates the tag and defaults the ruleset. Restore both
    # here, once for every tile type, so they survive the round trip (the spec is
    # owned by the constructor and matches the stored one by construction).
    tile.tag = tag_from_dict(data["tag"])
    tile.ruleset = ruleset_from_dict(data["ruleset"])
    return tile


# ------------------------------------------------------------------
# Chip
# ------------------------------------------------------------------


def chip_to_dict(chip: Chip) -> Dict:
    """Serialize a `Chip` into a flake dict.

    Qubit statuses and types are not stored: the import re-derives them by placing the
    stored tiles again.
    """
    return {
        "__qsnow__": "Chip",
        **_export_stamp(),
        "tag": tag_to_dict(chip.tag),
        "spec": chip_spec_to_dict(chip.spec),
        # the original constructor arguments, in unit cells (the coordinate extent
        # they span is decided by the lattice)
        "length": chip.unit_dims[0],
        "height": chip.unit_dims[1],
        "lattice": chip.lattice.name,
        "noise": {_coord_to_key(c): q.noise.p for c, q in chip.grid.items()},
        "couplers": {
            _coupler_to_key(ends): n.p for ends, n in chip.coupler_map.items()
        },
        "tiles": [tile_to_dict(t) for t in chip.tiles],
    }


def _restore_tiles(chip: Chip, data: Dict, kind: str) -> None:
    """Re-place each stored tile, rebuilding qubit statuses/types as `add_tile` did."""
    for tile_data in data["tiles"]:
        if not chip.add_tile(tile_from_dict(tile_data), tuple(tile_data["origin"])):
            raise ValueError(
                f"Failed to re-place tile at {tile_data['origin']} during {kind} import."
            )


def chip_from_dict(data: Dict) -> Chip:
    """Rebuild a `Chip` from its flake dict of any format version.

    A record without coupler rates derives them from the qubit noise, as a freshly
    generated chip does.

    Raises:
        ValueError: If a stored tile cannot be re-placed.
    """
    data = _migrate(data)
    chip = Chip(
        data["length"], data["height"], lattice=lattice_by_name(data["lattice"])
    )
    chip.tag = tag_from_dict(data["tag"])
    chip.spec = chip_spec_from_dict(data["spec"])

    # TODO - move all this to have noise map to dict using the NoiseMap "type"
    for key, p in data["noise"].items():
        chip.loc(_key_to_coord(key)).noise.p = p

    # An export that predates couplers carries none, so derive them from the qubit noise
    # just restored - the same default a freshly generated chip gets.
    if data["couplers"]:
        for key, p in data["couplers"].items():
            chip.coupler(*_key_to_coupler(key)).noise.p = p
    else:
        chip.derive_coupler_noise(chip.spec.coupler_mode)
    # TODO - same for TileMap when/if typing becomes explicit
    _restore_tiles(chip, data, "chip")
    return chip


# ------------------------------------------------------------------
# Quilted/Modular Chips
# ------------------------------------------------------------------


def quilt_to_dict(quilt: QuiltedChip) -> Dict:
    """Serialize a `QuiltedChip`: each module as a chip record, plus seams and tiles."""
    return {
        "__qsnow__": "QuiltedChip",
        **_export_stamp(),
        "tag": tag_to_dict(quilt.tag),
        "spec": chip_spec_to_dict(quilt.spec),
        "lattice": quilt.lattice.name,
        "modules": {
            _coord_to_key(c): chip_to_dict(ch) for c, ch in quilt.module_map.items()
        },
        "seams": {_coupler_to_key(ends): n.p for ends, n in quilt.seam_map.items()},
        "tiles": [tile_to_dict(t) for t in quilt.tiles],
    }


def quilt_from_dict(data: Dict) -> QuiltedChip:
    """Rebuild a `QuiltedChip` from its flake dict of any format version.

    Raises:
        ValueError: If the quilt has no modules, a module is on a different lattice
            from the quilt, or a stored tile cannot be re-placed.
    """
    data = _migrate(data)
    modules = {
        _key_to_coord(key): chip_from_dict(c) for key, c in data["modules"].items()
    }
    lattice = lattice_by_name(data["lattice"]).name
    if not modules:
        raise ValueError("A quilt needs at least one module; this one has none.")
    mismatched = [o for o, m in modules.items() if m.lattice.name != lattice]
    if mismatched:
        raise ValueError(
            f"The quilt is on the '{lattice}' lattice, but its modules at "
            f"{mismatched} are not."
        )
    quilt = QuiltedChip(modules)

    quilt.tag = tag_from_dict(data["tag"])
    quilt.spec = chip_spec_from_dict(data["spec"])

    if data["seams"]:
        for key, p in data["seams"].items():
            quilt.coupler(*_key_to_coupler(key)).noise.p = p
    else:
        quilt.derive_seam_noise(quilt.spec.coupler_mode)
    _restore_tiles(quilt, data, "quilt")
    return quilt


# ------------------------------------------------------------------
# Experiments
# ------------------------------------------------------------------


def _experiment_headings(exp: Experiment, kind: str) -> Dict:
    """The envelope shared by every `Experiment` export.

    It holds the tag (with the freeform `desc`), the config, the references to results
    flakes, and an empty 'exp' subdict for subclass-specific state.
    """
    return {
        "__qsnow__": kind,
        **_export_stamp(),
        "tag": tag_to_dict(exp.tag),
        "config": exp.config,
        "exp": {},
        "results_refs": exp.results_refs,
    }


def profiling_exp_to_dict(exp: ProfilingExp) -> Dict:
    """Serialize a `ProfilingExp` with the chip, tile and placements it sweeps."""
    data = _experiment_headings(exp, "ProfilingExp")
    data["exp"] = {
        "chip": to_dict(exp.chip),
        "tile": tile_to_dict(exp.tile),
        "profile": exp.profile,
    }
    return data


def profiling_exp_from_dict(data: Dict) -> ProfilingExp:
    """Rebuild a `ProfilingExp` from its flake dict of any format version."""
    data = _migrate(data)
    payload = data["exp"]
    exp = ProfilingExp(
        chip=from_dict(payload["chip"]),
        tile=tile_from_dict(payload["tile"]),
        # JSON round-trips Coord tuples as lists; restore tuples so profile
        # entries stay hashable/comparable with the rest of the coord model
        profile=[tuple(loc) for loc in payload["profile"]],
    )
    exp.tag = tag_from_dict(data["tag"])
    exp.config = data["config"]
    exp.results_refs = data["results_refs"]
    return exp


def experiment_to_dict(exp: Experiment) -> Dict:
    """Serialize a base `Experiment`: its tag, config and results references."""
    return _experiment_headings(exp, "Experiment")


def experiment_from_dict(data: Dict) -> Experiment:
    """Rebuild a base `Experiment` from its flake dict of any format version."""
    data = _migrate(data)
    exp = Experiment(**data["config"])
    exp.tag = tag_from_dict(data["tag"])
    exp.results_refs = data["results_refs"]
    return exp


def latest_results(exp: Experiment) -> Optional[ExperimentResults]:
    """Load the newest results flake that `exp` references and that is on disk.

    An experiment flake names every results flake it produced (`results_refs`), each
    relative to the experiment flake's own location, so this needs `exp.source`.

    Args:
        exp: An experiment loaded from a flake, so `exp.source` is set.

    Returns:
        The newest referenced results record on disk, or None if there is none.
    """
    for ref in reversed(exp.results_refs):
        path = resolve_flake_ref(ref, exp.source)
        if path.exists():
            return import_flake(path)
        logger.debug(f"Experiment results flake {path} is not on disk; skipping.")
    return None


def _attach_results(
    exp: Experiment, path: Union[str, Path]
) -> Optional[ExperimentResults]:
    """Record where `exp` was loaded from and fill `exp.results` from its newest record.

    This is the one deliberate break from strict round-tripping: an experiment object
    holds `results`, but its flake only names the results flakes it produced (a setup
    is written once, each run writes a new results file).
    """
    exp.source = Path(path)
    record = latest_results(exp)
    if record is not None:
        exp.results = record.results
    return record


def results_to_dict(exp: Experiment, path: Optional[Union[str, Path]] = None) -> Dict:
    """Serialize an experiment's `results` as a standalone record referencing its setup.

    Args:
        exp: The experiment whose results to record.
        path: Where the record will be written, so the setup can be named relative to
            it (see `flake_ref`); None names the setup absolutely.

    Warns:
        UserWarning: If `exp` has no saved setup, so the record references none.
    """
    if exp.source is None:
        warn(
            "Experiment has no saved setup file, so these results will not reference "
            "a saved experiment; call exp.save() first to link them.",
            stacklevel=2,
        )
    record = exp._results_record()
    return {
        "__qsnow__": "ExperimentResults",
        **_export_stamp(),
        "experiment": flake_ref(exp.source, path) if exp.source is not None else None,
        "desc": record.desc,
        "run_config": record.run_config,
        "results": {_result_key_to_str(k): r for k, r in record.results.items()},
    }


def _result_key_to_str(key: Hashable) -> str:
    return _coord_to_key(key) if isinstance(key, tuple) else str(key)


def _result_key_from_str(key: str) -> Hashable:
    """A results key as written: a coordinate when it reads as one, else the string."""
    if "," in key:
        try:
            return _key_to_coord(key)
        except ValueError:
            pass
    return key


def results_from_dict(data: Dict) -> ExperimentResults:
    """Rebuild an `ExperimentResults` from its flake dict of any format version."""
    data = _migrate(data)
    return ExperimentResults(
        experiment_ref=data["experiment"],
        run_config=data["run_config"],
        results={_result_key_from_str(k): r for k, r in data["results"].items()},
        desc=data["desc"] or "",
    )


def export_results(
    exp: Experiment,
    path: Optional[Union[str, Path]] = None,
    *,
    label: Optional[str] = None,
    indent: Optional[int] = 2,
) -> Path:
    """Write an experiment's `results` to their own flake, apart from the setup export.

    Prefer `exp.save_results()`, which also records the back-link on the experiment.

    Args:
        exp: The experiment whose results to write.
        path: Where to write; defaults to
            `<data root>/experiments/results_<label>_<timestamp>.flake`.
        label: The filename descriptor; defaults to one derived from `exp`.
        indent: Passed to `json.dumps`.

    Returns:
        The written path.
    """
    name = f"results_{label or _kind(exp).label(exp)}"
    return _write_flake(exp, path, name, lambda p: results_to_dict(exp, p), indent)


# ------------------------------------------------------------------
# Top-level dispatching
# ------------------------------------------------------------------


@dataclass(frozen=True)
class _Kind:
    """How one serializable type is filed and converted.

    Attributes:
        folder: Subfolder of the data root its auto-named exports go in.
        prefix: Start of every auto-named export's filename.
        label: Descriptor used in the filename when no label is given.
        to_dict: Converter to a flake dict.
    """

    folder: str
    prefix: str
    label: Callable[[Any], str]
    to_dict: Callable[[Any], Dict]


def _size_label(chip: Chip) -> str:
    return f"{chip.unit_dims[0]}x{chip.unit_dims[1]}"


# Most specific type first: the first `isinstance` match wins.
_KINDS: Dict[type, _Kind] = {
    QuiltedChip: _Kind("chips", "quilt", _size_label, quilt_to_dict),
    Chip: _Kind("chips", "chip", _size_label, chip_to_dict),
    LogicalTile: _Kind(
        "tiles",
        "tile",
        lambda t: t.tag.name or t.spec.tile_type or type(t).__name__.lower(),
        tile_to_dict,
    ),
    ProfilingExp: _Kind(
        "experiments",
        "experiment",
        lambda e: f"profiling_{e.tile.tag.name or type(e.tile).__name__.lower()}",
        profiling_exp_to_dict,
    ),
    Experiment: _Kind(
        "experiments",
        "experiment",
        lambda e: type(e).__name__.lower(),
        experiment_to_dict,
    ),
}


def _kind(obj: Any) -> _Kind:
    for cls, kind in _KINDS.items():
        if isinstance(obj, cls):
            return kind
    raise TypeError(f"Cannot serialize object of type {type(obj).__name__}.")


def to_dict(obj: Any) -> Dict:
    """Serialize a supported qSNOW object into a JSON-safe flake dict.

    Raises:
        TypeError: If `obj` is not a type flakes support.
    """
    return _kind(obj).to_dict(obj)


def from_dict(data: Dict) -> Any:
    """Rebuild a qSNOW object from a dict produced by `to_dict`.

    Raises:
        ValueError: If the dict's `__qsnow__` type marker is missing or unrecognised.
    """
    data = _migrate(data)
    kind = data.get("__qsnow__")
    match kind:
        case "Chip":
            return chip_from_dict(data)
        case "QuiltedChip":
            return quilt_from_dict(data)
        case "ProfilingExp":
            return profiling_exp_from_dict(data)
        case "Experiment":
            return experiment_from_dict(data)
        case "ExperimentResults":
            return results_from_dict(data)
        case str() if kind in _TILE_IMPORTERS or _is_tile_record(data):
            return tile_from_dict(data)
        case _:
            raise ValueError(
                f"Unrecognized or missing '__qsnow__' type marker: {kind!r}."
            )


def export_flake(
    obj: Any,
    path: Optional[Union[str, Path]] = None,
    *,
    label: Optional[str] = None,
    desc: Optional[str] = None,
    indent: Optional[int] = 2,
) -> Path:
    """Serialize `obj` and write it as a `.flake` file.

    Args:
        obj: Any object `to_dict` supports.
        path: Where to write, used exactly as given: no default naming, and no
            `.flake` extension added. Defaults to
            `<data root>/<folder>/<type>_<label>_<timestamp>.flake`, where `<folder>`
            is the object's category (`chips`, `tiles` or `experiments`), `<type>` its
            kind (`chip`, `quilt`, `tile` or `experiment`), and `<timestamp>` when it
            was saved.
        label: The filename descriptor; defaults to one derived from the object (e.g.
            `5x5` for a chip, `rsc_memory_z_d3` for a tile).
        desc: A freeform description set on the object's tag before writing, so it is
            stored in the export and survives reimport.
        indent: Passed to `json.dumps`.

    Returns:
        The written path.

    Raises:
        TypeError: If `obj` is not a type flakes support.
    """
    if desc is not None:
        # every serializable kind carries a Tag; desc is object state so it round-trips
        # TODO - decide whether `desc` overwrites or appends to an existing description
        obj.tag.desc = desc
    kind = _kind(obj)
    name = f"{kind.prefix}_{label or kind.label(obj)}"
    return _write_flake(obj, path, name, lambda _: to_dict(obj), indent)


def _read_flake(path: Union[str, Path]) -> Any:
    """Rebuild the qSNOW object in the flake at `path`.

    Raises:
        ValueError: If the file is not valid JSON or is not a well-formed flake; the
            message names the file and, for a missing field, that field.
    """
    with open(path) as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} is not a valid flake: {e}") from e
    try:
        return from_dict(data)
    except KeyError as e:
        raise ValueError(
            f"{path} is not a valid flake: missing field {e.args[0]!r}."
        ) from e
    except (AttributeError, TypeError, ValueError) as e:
        raise ValueError(f"{path} is not a valid flake: {e}") from e


def import_flake(path: Union[str, Path]) -> Any:
    """Load a .flake file written by `export_flake` and rebuild the qSNOW object.

    An experiment also gets its newest referenced results attached (see
    `import_experiment`).

    Raises:
        ValueError: If the file is not a well-formed flake.
    """
    obj = _read_flake(path)
    if isinstance(obj, Experiment):
        _attach_results(obj, path)
    return obj


def import_experiment(
    path: Union[str, Path],
) -> tuple[Experiment, Optional[ExperimentResults]]:
    """Load an experiment flake together with the results flake it references.

    Unlike `import_flake`, this also returns the full results record (its run config
    and stats, not only the per-placement results), read once.

    Args:
        path: An experiment flake written by `Experiment.save()`.

    Returns:
        The experiment, with `results` filled in, and the newest results record its
        flake references, or None if no referenced results flake is on disk.

    Raises:
        TypeError: If the flake does not hold an experiment.
        ValueError: If the file is not a well-formed flake.
    """
    exp = _read_flake(path)
    if not isinstance(exp, Experiment):
        raise TypeError(f"{path} holds a {type(exp).__name__}, not an experiment.")
    return exp, _attach_results(exp, path)


def list_exports(pattern: str = "*", kind: Optional[str] = None) -> List[Path]:
    """List exported .flake files under the data root, newest first.

    Newest means latest timestamp in the filename (see `export_order`), so the order
    survives copying files, which resets their modification times.

    Args:
        pattern: A glob matched from the start of the filename (e.g. "chip*",
            "tile_rsc*d3"). If nothing matches, it is retried as a substring match
            (`*<pattern>*`), so a label-only search like "d3-20x20chip" finds
            `experiment_d3-20x20chip_...`.
        kind: Restricts the search to one subfolder ('chips', 'tiles', 'experiments').
    """
    root = get_data_dir() / kind if kind else get_data_dir()

    def _glob(pat: str) -> List[Path]:
        pat = pat.removesuffix(".flake")
        name = f"{pat}.flake" if pat.endswith("*") else f"{pat}*.flake"
        return list(root.glob(f"**/{name}" if kind is None else name))

    matches = _glob(pattern)
    if not matches and not pattern.startswith("*"):
        matches = _glob(f"*{pattern}")
    return sorted(matches, key=export_order, reverse=True)


def summarize_exports(
    pattern: str = "*", kind: Optional[str] = None
) -> Dict[Path, Optional[str]]:
    """Map each export matching `pattern`/`kind`, newest first, to its description.

    The description is the tag's `desc`, or a results flake's own `desc`; the map makes
    the data folder browsable without opening files. `pattern` and `kind` work as in
    `list_exports`.
    """
    summary: Dict[Path, Optional[str]] = {}
    for path in list_exports(pattern, kind):
        with open(path) as f:
            data = json.load(f)
        summary[path] = data.get("tag", {}).get("desc") or data.get("desc")
    return summary


def import_latest(pattern: str = "*", kind: Optional[str] = None) -> Any:
    """Import the most recent export whose filename matches `pattern`.

    The chosen path is logged at INFO level. `pattern` and `kind` work as in
    `list_exports`, e.g. `import_latest("chip")` or
    `import_latest("rsc*d3", kind="tiles")`.

    Raises:
        FileNotFoundError: If no export under the data root matches.
    """
    matches = list_exports(pattern, kind)
    if not matches:
        raise FileNotFoundError(
            f"No flakes matching '{pattern}'{f' in {kind}/' if kind else ''} under {get_data_dir()}/."
        )
    logger.info("Importing %s (newest of %d matches)", matches[0], len(matches))
    return import_flake(matches[0])
