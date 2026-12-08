"""
JSON import/export for qSNOW objects as flakes.

A flake (`.flake`) is a human-readable JSON file holding everything needed to rebuild
a qSNOW object with the exact same setup, so other tooling or pipelines can read it
without depending on qSNOW itself.

`Chip`, `QuiltedChip`, `LogicalTile` (and code subclasses like `SCTile`),
`ProfilingExp` and the generic `Experiment` all round-trip through flakes:

    from qsnow.helpers.serialize import export_flake, import_flake, import_latest

    export_flake(chip)                # -> data/chips/chip_5x5_<timestamp>.flake
    export_flake(quilt)               # -> data/chips/quilt_10x5_<timestamp>.flake
    export_flake(tile)                # -> data/tiles/tile_rsc_memory_z_d3_<timestamp>.flake
    export_flake(exp, label="exp1")   # -> data/experiments/experiment_exp1_<timestamp>.flake
    chip = import_latest("chip")      # newest matching export
    chip = import_flake("data/chips/chip_5x5_2026-07-10_12-00-00.flake")
    export_flake(chip, "somewhere/else.flake")  # explicit path, no default naming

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
import os
import re
from collections.abc import Callable, Hashable
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from warnings import warn

from stim import Circuit

from qsnow.experiments.experiment import Experiment, ExperimentResults
from qsnow.experiments.profiling.game import ProfilingExp
from qsnow.helpers.migrations import _export_stamp, _is_tile_record, _migrate
from qsnow.interface.chip import Chip, LogicalTile
from qsnow.interface.codes.rsc import SCTile
from qsnow.interface.lattice import lattice_by_name
from qsnow.interface.models import ChipSpec, Coord, CouplerKey, Tag, TileSpec
from qsnow.interface.noise import NoiseDistribution
from qsnow.interface.quilt import QuiltedChip
from qsnow.interface.rules import (
    _DEFAULT_FILTERS,
    _DEFAULT_SOURCES,
    _DEFAULT_TRIGGERS,
    ChannelRule,
    InjectionRule,
    Ruleset,
)

logger = logging.getLogger(__name__)


def _find_repo_root() -> Path:
    """Locate the repository root so `data/` is stable regardless of the caller's cwd."""
    for parent in [Path.cwd(), *Path.cwd().parents]:
        if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
            return parent
    # cwd is outside the repo; fall back to the source layout (src/qsnow/helpers -> root)
    return Path(__file__).resolve().parents[3]


# TODO - consider moving this to platform specific cache location
# TODO - move the default to be a part of the package-wide configuration file when refactoring for package distribution
# Default export root: `data/` at the repo root. Override with set_data_dir()
# for tests, notebooks, or an absolute location.
_DEFAULT_DATA_DIR = _find_repo_root() / "data"
_DATA_DIR = _DEFAULT_DATA_DIR

_TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
# `_<timestamp>` and an optional same-second counter, at the end of a filename stem.
_STAMP_SUFFIX = re.compile(
    r"_(?P<time>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})(?:_(?P<n>\d+))?$"
)


def get_timestamp(format: str = _TIMESTAMP_FORMAT) -> str:
    return datetime.now().strftime(format)


def _claim_stamped_path(folder: Path, name: str, suffix: str = ".flake") -> Path:
    """Create an empty `<name>_<timestamp><suffix>` file in `folder` and return it.

    Exports within one second share a timestamp, so the second and later ones take a
    counter, `<name>_<timestamp>_<n><suffix>`, which `_split_stamp` orders after the
    first. The file is created exclusively, so no other export can claim the same path.

    Args:
        folder: Directory to create the file in; created if missing.
        name: The filename before the timestamp.
        suffix: The file extension, dot included.
    """
    folder.mkdir(parents=True, exist_ok=True)
    stamp = get_timestamp()
    n = 0
    while True:
        counter = f"_{n}" if n else ""
        path = folder / f"{name}_{stamp}{counter}{suffix}"
        try:
            path.touch(exist_ok=False)
            return path
        except FileExistsError:
            n += 1


def _split_stamp(stem: str) -> Optional[Tuple[str, datetime, int]]:
    """Split an auto-named file's stem into its name, timestamp and same-second counter.

    Returns:
        `(name, time, n)`, with `n` 0 for the first export of its second, or None if
        the stem does not end in a timestamp.
    """
    match = _STAMP_SUFFIX.search(stem)
    if match is None:
        return None
    try:
        time = datetime.strptime(match["time"], _TIMESTAMP_FORMAT)
    except ValueError:
        return None
    return stem[: match.start()], time, int(match["n"] or 0)


def _export_order(path: Path) -> Tuple[datetime, int, float]:
    """Sort key putting exported files in the order they were written.

    Auto-named files sort by the timestamp in their name, then its same-second
    counter. A file whose name carries no timestamp sorts by its modification time,
    which also breaks any remaining tie.
    """
    mtime = path.stat().st_mtime
    parsed = _split_stamp(path.stem)
    if parsed is None:
        return datetime.fromtimestamp(mtime), 0, mtime
    _, time, n = parsed
    return time, n, mtime


def _write_flake(
    path: Path,
    build: Callable[[Path], Dict],
    indent: Optional[int],
    *,
    claimed: bool = False,
) -> Path:
    """Write `build(path)` to `path` as JSON and return `path`.

    The JSON is rendered before the file is opened, so a failed export never leaves
    a truncated flake behind.

    Args:
        path: Where to write.
        build: Makes the flake dict; given `path` so it can name files relative to it.
        indent: Passed to `json.dumps`.
        claimed: Whether `path` was just claimed by `_claim_stamped_path`; if so it is
            removed again when building fails.
    """
    try:
        text = json.dumps(build(path), indent=indent)
    except BaseException:
        if claimed:
            path.unlink(missing_ok=True)
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def set_data_dir(path: Optional[Union[str, Path]] = None) -> None:
    """
    Change the root folder used for automatic export paths.
    Call with no argument to restore the default (`data/` at the repo root).
    """
    global _DATA_DIR
    _DATA_DIR = Path(path) if path is not None else _DEFAULT_DATA_DIR
    logger.info(f"Data directory set to {_DATA_DIR}.")


def get_data_dir() -> Path:
    """
    The current root folder used for automatic export paths.
    """
    return _DATA_DIR


def flake_ref(target: Union[str, Path], relative_to: Optional[Union[str, Path]]) -> str:
    """
    How one flake names another on disk: a path relative to the referring flake's
    own directory (just the filename in the usual layout, where a setup and its
    results are siblings under `experiments/`), so a data folder can be moved or
    renamed as a unit without breaking the link. When the referring flake has no
    location yet, the target is named absolutely, which is the only thing that
    still resolves. `resolve_flake_ref` is the inverse.
    """
    target = Path(target).resolve()
    if relative_to is None:
        return str(target)
    return os.path.relpath(target, Path(relative_to).resolve().parent)


def resolve_flake_ref(ref: str, relative_to: Optional[Union[str, Path]]) -> Path:
    """The path a `flake_ref` written into the flake at `relative_to` points at."""
    path = Path(ref)
    if path.is_absolute() or relative_to is None:
        return path
    return Path(relative_to).parent / path


def _subfolder(obj: Any) -> str:
    match obj:
        case Chip():
            return "chips"
        case LogicalTile():
            return "tiles"
        case ProfilingExp() | Experiment():
            return "experiments"
        case _:
            raise TypeError(f"Cannot serialize object of type {type(obj).__name__}.")


def _prefix(obj: Any) -> str:
    """
    Object-kind prefix that starts every auto-generated filename.
    """
    match obj:
        case QuiltedChip():
            return "quilt"
        case Chip():
            return "chip"
        case LogicalTile():
            return "tile"
        case ProfilingExp() | Experiment():
            return "experiment"
        case _:
            raise TypeError(f"Cannot serialize object of type {type(obj).__name__}.")


def _label(obj: Any) -> str:
    """
    Default descriptor/name used when no explicit label is given.
    """
    match obj:
        case Chip():
            return f"{obj.unit_dims[0]}x{obj.unit_dims[1]}"
        case LogicalTile():
            return obj.tag.name or obj.spec.tile_type or type(obj).__name__.lower()
        case ProfilingExp():
            return f"profiling_{obj.tile.tag.name or type(obj.tile).__name__.lower()}"
        case Experiment():
            return type(obj).__name__.lower()
        case _:
            raise TypeError(f"Cannot serialize object of type {type(obj).__name__}.")


# TODO - add docstrings to public functions (and relevant private functions if appropriate)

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
    default_triggers = {t.name for t in _DEFAULT_TRIGGERS}
    default_filters = {f.name for f in _DEFAULT_FILTERS}
    default_sources = {s.name for s in _DEFAULT_SOURCES}
    custom = (
        (set(ruleset._triggers) - default_triggers)
        | (set(ruleset._filters) - default_filters)
        | (set(ruleset._sources) - default_sources)
    )
    if custom:
        warn(
            f"Ruleset contains custom triggers/filters/sources {sorted(custom)} which hold callables "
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
    return {
        "name": tag.name,
        "desc": tag.desc,
        "metadata": tag.metadata,
    }


def tag_from_dict(data: Dict) -> Tag:
    return Tag(
        name=data["name"],
        desc=data["desc"],
        metadata=data["metadata"],
    )


def chip_spec_to_dict(spec: ChipSpec) -> Dict:
    return {
        "noise_model": spec.noise_model.as_dict() if spec.noise_model else None,
        "coupler_model": spec.coupler_model.as_dict() if spec.coupler_model else None,
        "coupler_correlation": spec.coupler_correlation,
        "coupler_mode": spec.coupler_mode,
    }


def chip_spec_from_dict(data: Dict) -> ChipSpec:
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
    # callables (generator, initial_shift_fn) are not serialized: the generator is
    # rebuilt by code-subclass constructors and the shift is baked into base_circuit
    return {
        "tile_type": spec.tile_type,
        "distance": spec.distance,
        "rounds": spec.rounds,
        "generator_args": spec.generator_args,
    }


def spec_from_dict(data: Dict) -> TileSpec:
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
    task = args["task"]
    return SCTile(
        distance=args["distance"],
        rounds=args["rounds"],
        task=task,
        origin=tuple(data["construct_origin"]),
    )


_TILE_IMPORTERS: Dict[str, Callable[[Dict], LogicalTile]] = {
    "LogicalTile": _logical_tile_from_dict,
    "SCTile": _sc_tile_from_dict,
}


def register_tile_type(name: str, importer: Callable[[Dict], LogicalTile]) -> None:
    """Register an importer for a `LogicalTile` subclass so `from_dict` can rebuild it."""
    _TILE_IMPORTERS[name] = importer


def tile_from_dict(data: Dict) -> LogicalTile:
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


def chip_from_dict(data: Dict) -> Chip:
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
    # Re-placing each tile rebuilds qubit statuses/types exactly as add_tile did originally.
    # TODO - same for TileMap when/if typing becomes explicit
    for tile_data in data["tiles"]:
        tile = tile_from_dict(tile_data)
        if not chip.add_tile(tile, tuple(tile_data["origin"])):
            raise ValueError(
                f"Failed to re-place tile at {tile_data['origin']} during chip import."
            )
    return chip


# ------------------------------------------------------------------
# Quilted/Modular Chips
# ------------------------------------------------------------------


def quilt_to_dict(quilt: QuiltedChip) -> Dict:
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
    data = _migrate(data)

    modules = {}
    for key, c in data["modules"].items():
        modules[_key_to_coord(key)] = chip_from_dict(c)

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

    for tile_data in data["tiles"]:
        tile = tile_from_dict(tile_data)
        if not quilt.add_tile(tile, tuple(tile_data["origin"])):
            raise ValueError(
                f"Failed to re-place tile at {tile_data['origin']} during quilt import."
            )

    return quilt


# ------------------------------------------------------------------
# Experiments
# ------------------------------------------------------------------


def _experiment_headings(exp: Experiment, kind: str) -> Dict:
    """
    The envelope shared by every `Experiment` export: the config object, the
    freeform `desc` text, and an 'exp' subdict holding subclass-specific state.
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
    data = _experiment_headings(exp, "ProfilingExp")
    data["exp"] = {
        "chip": to_dict(exp.chip),
        "tile": tile_to_dict(exp.tile),
        "profile": exp.profile,
    }
    return data


def profiling_exp_from_dict(data: Dict) -> ProfilingExp:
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
    return _experiment_headings(exp, "Experiment")


def experiment_from_dict(data: Dict) -> Experiment:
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
    """Record where `exp` was loaded from and fill `exp.results` from its newest results.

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
    """
    Serialize an experiment's `results` as a standalone record referencing its setup.
    `path` is where the record will be written, so the setup can be named relative
    to it (see `flake_ref`); without it the setup is named absolutely.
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
    """
    Write an experiment's `results` to their own flake file, separate from the
    setup export. Auto-organized as `data/experiments/results_<label>_<ts>.flake`.\n
    Prefer `exp.save_results()`, which also records the back-link on the experiment.
    """
    claimed = path is None
    if claimed:
        name = f"results_{label or _label(exp)}"
        path = _claim_stamped_path(_DATA_DIR / _subfolder(exp), name)
    return _write_flake(
        Path(path), lambda p: results_to_dict(exp, p), indent, claimed=claimed
    )


# ------------------------------------------------------------------
# Top-level dispatching
# ------------------------------------------------------------------


def to_dict(obj: Any) -> Dict:
    """Serialize a supported qSNOW object into a .flake JSON-safe dict."""
    match obj:
        case QuiltedChip():
            return quilt_to_dict(obj)
        case Chip():
            return chip_to_dict(obj)
        case LogicalTile():
            return tile_to_dict(obj)
        case ProfilingExp():
            return profiling_exp_to_dict(obj)
        case Experiment():
            return experiment_to_dict(obj)
        case _:
            raise TypeError(f"Cannot serialize object of type {type(obj).__name__}.")


def from_dict(data: Dict) -> Any:
    """Rebuild a qSNOW obj from a dict produced by `to_dict`."""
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
    """
    Serialize `obj` and export it as a `.flake` file, a JSON serialization of the qSNOW object.

    The function returns the written path.

    With no `path`, the file is auto-organized under the data root as
    `data/<kind>/<obj name>_<label>_<timestamp>.flake`, where:
     - `<kind>` is the general plural categorization of the object (e.g., chips/tiles/experiments, etc.),
     - `<obj name>`is always the object type (e.g., chip/tile/experiment)
     - `<label>` defaults to a descriptor derived from the object (e.g. `chip_5x5_...`, `tile_rsc_memory_z_d3_...`).
     - `<timestamp> is (shockingly) the timestamp of when object was saved.

    Pass `label` to override the descriptor, or `path` for full control. Importantly, if `path` is specified then the default
    naming (inc. `.flake` file extension) will not be applied.

    `desc` sets a freeform description on the object's tag before writing, so
    it is stored in the export and survives reimport within the object's tag.
    """
    if desc is not None:
        # every serializable kind carries a Tag; desc is object state so it round-trips
        # TODO - decide whether `desc` overwrites or appends to an existing description
        obj.tag.desc = desc
    claimed = path is None
    if claimed:
        name = f"{_prefix(obj)}_{label or _label(obj)}"
        path = _claim_stamped_path(_DATA_DIR / _subfolder(obj), name)
    return _write_flake(Path(path), lambda _: to_dict(obj), indent, claimed=claimed)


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
    """
    List exported .flake files under the data root, newest first.

    Newest means latest timestamp in the filename (see `_export_order`), so the order
    survives copying files, which resets their modification times.

    `pattern` glob-matches from the start of the filename (e.g. "chip*", "tile_rsc*d3").
    If nothing matches, it is retried as a substring match (`*<pattern>*`) so
    label-only searches like "d3-20x20chip" find `experiment_d3-20x20chip_...`.
    `kind` restricts the search to one subfolder ('chips', 'tiles', 'experiments').
    """
    root = _DATA_DIR / kind if kind else _DATA_DIR

    def _glob(pat: str) -> List[Path]:
        pat = pat.removesuffix(".flake")
        name = f"{pat}.flake" if pat.endswith("*") else f"{pat}*.flake"
        return list(root.glob(f"**/{name}" if kind is None else name))

    matches = _glob(pattern)
    if not matches and not pattern.startswith("*"):
        matches = _glob(f"*{pattern}")
    return sorted(matches, key=_export_order, reverse=True)


def summarize_exports(
    pattern: str = "*", kind: Optional[str] = None
) -> Dict[Path, Optional[str]]:
    """
    Map each export matching `pattern`/`kind` (newest first) to its tag `desc`,
    making the data folder browsable without opening files.
    """
    summary: Dict[Path, Optional[str]] = {}
    for path in list_exports(pattern, kind):
        with open(path) as f:
            data = json.load(f)
        summary[path] = data.get("tag", {}).get("desc") or data.get("desc")
    return summary


def import_latest(
    pattern: str = "*", kind: Optional[str] = None, *, silent: bool = False
) -> Any:
    """
    Import the most recent export whose filename matches `pattern`. If `silent` is true, no print message will be shown (useful for
    internal operations that rely on this method to not overwhelm.)

    Examples: `import_latest("chip")`, `import_latest("rsc*d3", kind="tiles")`.
    """
    matches = list_exports(pattern, kind)
    if not matches:
        raise FileNotFoundError(
            f"No flakes matching '{pattern}'{f' in {kind}/' if kind else ''} under {_DATA_DIR}/."
        )
    if matches and not silent:
        print(
            f"Found {len(matches)} matching flakes...\nImporting flake at {matches[0]}"
        )
    return import_flake(matches[0])
