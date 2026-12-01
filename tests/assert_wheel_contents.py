#!/usr/bin/env python3
"""Check the public API, entry point, and portability of release archives."""

from __future__ import annotations

import configparser
import re
import sys
import tarfile
import zipfile
from email import message_from_bytes
from pathlib import Path

_HOST_MARKERS = tuple(b"/" + part for part in (b"SAN/", b"scratch", b"Users/"))
_MODULES = {
    f"contrasted/{name}"
    for name in (
        "__init__.py",
        "annotate.py",
        "cli.py",
        "concat.py",
        "data.py",
        "data_home.py",
        "datamodule.py",
        "embed.py",
        "init_control.py",
        "losses.py",
        "make_db.py",
        "projection.py",
        "registry.json",
        "samplers.py",
        "search.py",
        "tmalign.py",
        "train.py",
        "utils.py",
    )
}
_RECIPES = {
    f"configs/train/{name}.yaml"
    for name in (
        "cath_s20_aa",
        "cath_s20_aa3di",
        "cath_ted_s20_aa",
        "cath_ted_s20_aa3di",
        "held_out_superfamilies_s20",
    )
}
_DEMO = {
    f"examples/demo/{name}"
    for name in (
        "README.md",
        "demo_head.pt",
        "demo_index.pt",
        "queries.fasta",
        "expected_annotations.tsv",
        "embeddings/embeddings.npy",
        "embeddings/ids.txt",
        "embeddings/lengths.npy",
        "embeddings/metadata.json",
    )
}
_REQUIRES = {"numpy", "pyyaml", "sentencepiece", "torch", "tqdm", "transformers"}


def _paths(members: dict[str, bytes]) -> list[str]:
    return [
        f"host path in {name}"
        for name, data in members.items()
        if any(marker in data or marker in name.encode() for marker in _HOST_MARKERS)
    ]


def check_wheel(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as wheel:
        members = {name: wheel.read(name) for name in wheel.namelist()}
    errors = _paths(members)
    if missing := sorted(_MODULES - members.keys()):
        errors.append(f"missing wheel modules: {missing}")
    if unexpected := sorted(
        n for n in members if n not in _MODULES and ".dist-info/" not in n
    ):
        errors.append(f"unexpected wheel content: {unexpected}")
    metadata_files = [n for n in members if n.endswith(".dist-info/METADATA")]
    if len(metadata_files) != 1:
        return [*errors, "expected a single METADATA file"]
    metadata = message_from_bytes(members[metadata_files[0]])
    mandatory = set()
    extras = set()
    for spec in metadata.get_all("Requires-Dist", []):
        name, *_ = re.split(r"[\s;<>!=~\[]", spec, maxsplit=1)
        if "extra" not in spec.partition(";")[2]:
            mandatory.add(name.lower())
        else:
            extras.add(name.lower())
    if mandatory != _REQUIRES or extras:
        errors.append(
            f"wrong dependency metadata: mandatory={mandatory}, extras={extras}"
        )

    entry_files = [n for n in members if n.endswith(".dist-info/entry_points.txt")]
    entry_points = configparser.ConfigParser()
    if len(entry_files) == 1:
        entry_points.read_string(members[entry_files[0]].decode())
    if "console_scripts" not in entry_points or dict(
        entry_points["console_scripts"]
    ) != {"contrasted": "contrasted.cli:main"}:
        errors.append("expected contrasted as the sole console script")
    return errors


def check_sdist(path: Path) -> list[str]:
    members = {}
    with tarfile.open(path) as source:
        for entry in source:
            if entry.isfile():
                _, _, name = entry.name.partition("/")
                data = source.extractfile(entry)
                assert data is not None
                members[name] = data.read()
    errors = _paths(members)
    required = {
        *("src/" + name for name in _MODULES),
        *_RECIPES,
        *_DEMO,
        "LICENSE",
        "README.md",
        "pyproject.toml",
    }
    if missing := sorted(required - members.keys()):
        errors.append(f"missing sdist content: {missing}")
    allowed_root_dirs = {"configs", "examples", "src", "tests"}
    if unexpected := sorted(
        n for n in members if "/" in n and n.split("/")[0] not in allowed_root_dirs
    ):
        errors.append(f"unexpected sdist content: {unexpected}")
    if configs := {n for n in members if n.startswith("configs/")} - _RECIPES:
        errors.append(f"unexpected configs: {sorted(configs)}")
    return errors


def main(argv: list[str]) -> int:
    if not argv:
        print("Usage: python tests/assert_wheel_contents.py dist/*.whl dist/*.tar.gz")
        return 2
    failed = False
    for arg in argv:
        path = Path(arg)
        if path.suffix == ".whl":
            errors = check_wheel(path)
        elif path.name.endswith(".tar.gz"):
            errors = check_sdist(path)
        else:
            errors = ["unrecognized artifact"]
        failed |= bool(errors)
        for error in errors:
            print(f"{path.name}: {error}")
        if not errors:
            print(f"OK {path.name}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
