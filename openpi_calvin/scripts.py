"""Helpers to run openpi's own CLI scripts (which live outside its package) with CALVIN configs registered."""

import importlib
import pathlib
import sys
import types

OPENPI_SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "external" / "openpi" / "scripts"


def load_openpi_script(name: str) -> types.ModuleType:
    """Imports ``external/openpi/scripts/<name>.py`` under its own module name.

    The scripts directory goes on sys.path (inherited by spawned DataLoader workers) so classes defined in
    the script, e.g. compute_norm_stats.RemoveStrings, can be unpickled in worker processes.
    """
    if str(OPENPI_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(OPENPI_SCRIPTS))
    return importlib.import_module(name)


def pop_cli_option(flag: str, default: str) -> str:
    """Removes ``--flag value`` / ``--flag=value`` from sys.argv (before tyro parses it) and returns the value."""
    argv = sys.argv
    for i, arg in enumerate(argv):
        if arg == flag and i + 1 < len(argv):
            value = argv[i + 1]
            del argv[i : i + 2]
            return value
        if arg.startswith(flag + "="):
            del argv[i]
            return arg.split("=", 1)[1]
    return default
