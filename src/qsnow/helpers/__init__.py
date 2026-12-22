"""Flake serialization and the data root auto-named exports are filed under."""

from .paths import get_data_dir, set_data_dir

# `serialize` imports the experiment stack, which reads `paths`; loading it on first
# use keeps `qsnow.helpers.paths` importable from anywhere in the package.
_SERIALIZE_NAMES = {
    "export_flake",
    "export_results",
    "from_dict",
    "import_flake",
    "import_latest",
    "list_exports",
    "register_tile_type",
    "summarize_exports",
    "to_dict",
}

__all__ = sorted({"get_data_dir", "set_data_dir", *_SERIALIZE_NAMES})


def __getattr__(name: str):
    if name in _SERIALIZE_NAMES:
        from . import serialize

        return getattr(serialize, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
