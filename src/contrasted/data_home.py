"""Locate downloaded projection heads and indexes.

Weights are not in the wheel. The usual scientific-Python layout applies:
``get_data_home()`` is ``$CONTRASTED_DATA_DIR`` or ``~/.cache/contrasted``,
and a packaged registry names the expected files and hashes. ``locate()``
turns an artifact filename into a path in that directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

from tqdm import tqdm

DATA_HOME_ENV = "CONTRASTED_DATA_DIR"
_DEFAULT_DATA_HOME = Path.home() / ".cache" / "contrasted"


@lru_cache(maxsize=1)
def registry() -> dict[str, Any]:
    """Return the packaged file registry (filenames, hashes, cutoffs)."""
    text = (files("contrasted") / "registry.json").read_text(encoding="utf-8")
    return json.loads(text)


def get_data_home() -> Path:
    """Directory for downloaded heads and indexes.

    Uses ``$CONTRASTED_DATA_DIR`` when set, otherwise ``~/.cache/contrasted``.
    Creates the directory if it does not exist.
    """
    raw = os.environ.get(DATA_HOME_ENV, "").strip()
    home = Path(raw).expanduser() if raw else _DEFAULT_DATA_HOME
    home.mkdir(parents=True, exist_ok=True)
    return home


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_registry_hash(path: Path) -> Path:
    expected = (registry().get("files", {}).get(path.name) or {}).get("sha256")
    if not expected:
        return path
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{path} sha256 {actual} does not match registry {expected} "
            f"for {path.name}. That basename is pinned in registry.json. "
            "Replace the file or pass a path whose basename is not in the "
            "registry."
        )
    return path


def locate(raw: str | Path, *, kind: str) -> Path:
    """Return an existing weights path, or raise with download instructions.

    An existing path wins. A bare filename then looks in ``get_data_home()``.
    A missing path that already names a directory is not rewritten to a
    same-basename file in the data home. A registry sha256, when present,
    must match the file on disk.
    """
    path = Path(raw).expanduser()
    if path.exists():
        return _require_registry_hash(path.resolve())
    if path.parent == Path("."):
        cached = get_data_home() / path.name
        if cached.exists():
            return _require_registry_hash(cached.resolve())
    raise FileNotFoundError(_missing_message(path, kind=kind))


def _missing_message(path: Path, *, kind: str) -> str:
    home = get_data_home()
    tried = f"{path} and {home / path.name}"
    entry = registry().get("files", {}).get(path.name, {})
    lines = [
        f"{kind} not found. Looked in {tried}.",
        f"Put the file in ${DATA_HOME_ENV} (currently {home}).",
    ]
    url = registry().get("zenodo_url")
    if url:
        lines.append(f"Run contrasted download to fetch the artifacts from {url}.")
    else:
        lines.append(
            "Run contrasted download --url <asset-base-url> or place the files "
            "in that directory."
        )
    if entry:
        lines.append(f"Expected file: {path.name}")
        sha = entry.get("sha256")
        if sha:
            lines.append(f"sha256: {sha}")
    return " ".join(lines)


def download_assets(
    files: Sequence[str] | None = None,
    *,
    base_url: str | None = None,
    dest_dir: str | Path | None = None,
    force: bool = False,
) -> list[Path]:
    """Download registered artifacts, verifying SHA-256 before publication."""
    reg = registry()
    entries = reg["files"]
    names = list(
        dict.fromkeys(
            files if files is not None else (reg["default_head"], reg["default_index"])
        )
    )
    for name in names:
        if name != Path(name).name or not entries.get(name, {}).get("sha256"):
            raise ValueError(f"Unknown or unpinned artifact: {name}")
    dest = Path(dest_dir).expanduser() if dest_dir is not None else get_data_home()
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        target = dest / name
        expected = entries[name]["sha256"]
        if not force and target.is_file() and _sha256_file(target) == expected:
            paths.append(target)
            continue
        url = (base_url or reg.get("zenodo_url") or "").rstrip("/")
        if not url:
            raise ValueError(
                "The Zenodo record is pending. Provide --url for an asset mirror."
            )
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"}:
            raise ValueError("The artifact URL must use HTTP or HTTPS.")
        if parts.hostname == "zenodo.org" and not parts.path.endswith("/files"):
            url += "/files"
        file_url = f"{url}/{quote(name)}"
        digest = hashlib.sha256()
        tmp = None
        try:
            with (
                urlopen(file_url, timeout=60) as response,
                tempfile.NamedTemporaryFile(
                    dir=dest, prefix=f".{name}.", suffix=".tmp", delete=False
                ) as stream,
            ):
                tmp = Path(stream.name)
                content_length = response.headers.get("Content-Length")
                with tqdm(
                    total=int(content_length) if content_length else None,
                    unit="B",
                    unit_scale=True,
                    desc=name,
                ) as progress:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        stream.write(chunk)
                        digest.update(chunk)
                        progress.update(len(chunk))
            if digest.hexdigest() != expected:
                raise ValueError(f"{name} sha256 does not match registry {expected}.")
            tmp.replace(target)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        paths.append(target)
    return paths
