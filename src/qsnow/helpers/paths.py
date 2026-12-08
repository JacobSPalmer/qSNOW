"""Where flakes and other exports go on disk, and how their names are stamped and read.

Auto-named exports live under one data root (`get_data_dir`), as
`<name>_<timestamp>.<ext>` with a same-second counter when needed, so they never
overwrite each other and sort in the order they were written. Flakes that name one
another do so relative to themselves (`flake_ref`), so a data folder moves as a unit.
"""

import logging
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Union

__all__ = [
    "PathLike",
    "claim_stamped_path",
    "export_order",
    "flake_ref",
    "get_data_dir",
    "get_timestamp",
    "resolve_flake_ref",
    "set_data_dir",
    "split_stamp",
    "using_data_dir",
]

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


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


def set_data_dir(path: Optional[PathLike] = None) -> None:
    """Change the root folder used for automatic export paths.

    Args:
        path: The new root; None restores the default (`data/` at the repo root).
    """
    global _DATA_DIR
    _DATA_DIR = Path(path) if path is not None else _DEFAULT_DATA_DIR
    logger.info(f"Data directory set to {_DATA_DIR}.")


def get_data_dir() -> Path:
    """The current root folder used for automatic export paths."""
    return _DATA_DIR


@contextmanager
def using_data_dir(directory: Optional[PathLike]) -> Iterator[None]:
    """Point the data root at `directory` for the duration of the block.

    The root is process-global state, so it is restored on the way out; otherwise
    reading one directory would silently redirect every later export in the session.

    Args:
        directory: The root to use inside the block; None leaves the root unchanged.
    """
    if directory is None:
        yield
        return
    previous = get_data_dir()
    set_data_dir(directory)
    try:
        yield
    finally:
        set_data_dir(previous)


def get_timestamp(format: str = _TIMESTAMP_FORMAT) -> str:
    return datetime.now().strftime(format)


def claim_stamped_path(folder: Path, name: str, suffix: str = ".flake") -> Path:
    """Create an empty `<name>_<timestamp><suffix>` file in `folder` and return it.

    Exports within one second share a timestamp, so the second and later ones take a
    counter, `<name>_<timestamp>_<n><suffix>`, which `split_stamp` orders after the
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


def split_stamp(stem: str) -> Optional[Tuple[str, datetime, int]]:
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


def export_order(path: Path) -> Tuple[datetime, int, float]:
    """Sort key putting exported files in the order they were written.

    Auto-named files sort by the timestamp in their name, then its same-second
    counter. A file whose name carries no timestamp sorts by its modification time,
    which also breaks any remaining tie.
    """
    mtime = path.stat().st_mtime
    parsed = split_stamp(path.stem)
    if parsed is None:
        return datetime.fromtimestamp(mtime), 0, mtime
    _, time, n = parsed
    return time, n, mtime


def flake_ref(target: PathLike, relative_to: Optional[PathLike]) -> str:
    """How one flake names another on disk; `resolve_flake_ref` is the inverse.

    The name is a path relative to the referring flake's own directory (just the
    filename in the usual layout, where a setup and its results are siblings under
    `experiments/`), so a data folder can be moved or renamed as a unit without
    breaking the link.

    Args:
        target: The flake being referred to.
        relative_to: The referring flake. None, when it has no location yet, names
            the target absolutely, which is the only thing that still resolves.
    """
    target = Path(target).resolve()
    if relative_to is None:
        return str(target)
    return os.path.relpath(target, Path(relative_to).resolve().parent)


def resolve_flake_ref(ref: str, relative_to: Optional[PathLike]) -> Path:
    """The path a `flake_ref` written into the flake at `relative_to` points at."""
    path = Path(ref)
    if path.is_absolute() or relative_to is None:
        return path
    return Path(relative_to).parent / path
