"""The installed qsnow release, read once from the package metadata."""

from importlib import metadata

try:
    __version__ = metadata.version("qsnow")
except metadata.PackageNotFoundError:
    # running from a source tree that was never installed
    __version__ = "unknown"
