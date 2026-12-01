"""Machine-specific locations for the reproduction scripts.

Each location is read from the environment, then from ``.env`` at the repository
root (``KEY=VALUE`` lines; copy ``.env.example`` to start), then from the default
below. Scripts import only the names they use, so an unset location fails when a
script needs it, with a message naming the variable::

    from reproduce.paths import SAN_PLM
    pool = SAN_PLM / "ted_v6/unassigned_protocol_v1"

``ROOT`` and the folders inside it default to this checkout. The TED-scale inputs
(``SAN``, ``SAN_PLM``, ``SCRATCH``, ``TOOLS``, ``CATH_DOMPDB``) have no default,
because they live on shared storage outside the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

# name -> (environment variable, default or None)
_LOCATIONS: dict[str, tuple[str, Path | None]] = {
    "ROOT": ("CONTRASTED_ROOT", _REPO),
    "SAN": ("CONTRASTED_SAN", None),
    "SAN_PLM": ("CONTRASTED_SAN_PLM", None),
    "SCRATCH": ("CONTRASTED_SCRATCH", None),
    "TOOLS": ("CONTRASTED_TOOLS", None),
    "CATH_DOMPDB": ("CONTRASTED_CATH_DOMPDB", None),
    "SHM": ("CONTRASTED_SHM", Path("/dev/shm")),
}

__all__ = [*_LOCATIONS, "env"]


def _dotenv() -> dict[str, str]:
    path = Path(os.environ.get("CONTRASTED_ROOT", _REPO)) / ".env"
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                key = key.strip().removeprefix("export ").strip()
                values[key] = os.path.expandvars(value.strip().strip("'\""))
    return values


def env(variable: str, default: str | None = None) -> str | None:
    """Return a variable from the environment or ``.env``."""
    return os.environ.get(variable) or _dotenv().get(variable) or default


def __getattr__(name: str) -> Path:
    if name not in _LOCATIONS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    variable, default = _LOCATIONS[name]
    value = env(variable)
    if value:
        return Path(value).expanduser()
    if default is None:
        raise RuntimeError(
            f"{variable} is not set. Add it to {_REPO / '.env'} "
            "(see .env.example) or export it in the shell."
        )
    return default

