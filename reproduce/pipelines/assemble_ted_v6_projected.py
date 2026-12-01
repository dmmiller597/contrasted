#!/usr/bin/env python3
"""Assemble TED v6 wave shards into one EmbeddingStore.

Streams memmap copies — never ``np.concatenate`` the full matrix in RAM.

``--kind projected`` (default) builds the 128-d store. ``--kind aa`` / ``3di``
build the fp16 ProstT5 stores. Head digest is checked only for projected.

::

    .venv/bin/python reproduce/pipelines/assemble_ted_v6_projected.py \\
      --wave-dirs $CONTRASTED_SCRATCH/ted_v6/wave00 $CONTRASTED_SCRATCH/ted_v6/wave01 \\
      --output-dir $CONTRASTED_SCRATCH/embeddings/ted_v6_projected_s40_seed40 \\
      --head _archive/2026-08-dualfilt-production/production/aa3di_s40_seed40_head.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

HEAD_SHA256 = "b4e5c2f7b01103a2510b9a12c3362eefc5458960454194f39a1b7ec3e98d7c46"
OUTPUT_DIM = 128

STORE_KINDS = {
    "projected": {
        "subdir": "projected",
        "dims": 128,
        "modality": "aa_3di_concat_projected",
    },
    "aa": {"subdir": "aa", "dims": 1024, "modality": "aa"},
    "3di": {"subdir": "3di", "dims": 1024, "modality": "3di"},
}


@dataclass(frozen=True)
class WaveCompleteness:
    raw_aa: bool
    raw_di: bool
    projected: bool

    @property
    def raw(self) -> bool:
        return self.raw_aa and self.raw_di


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shard_store_is_complete(path: Path, expected_count: int, *, dims: int) -> bool:
    """True when shard.done, metadata, ids, and npy shape ``(expected, dims)`` match."""
    done = path / "shard.done"
    meta = path / "metadata.json"
    ids = path / "ids.txt"
    emb = path / "embeddings.npy"
    if not (done.is_file() and meta.is_file() and ids.is_file() and emb.is_file()):
        return False
    try:
        metadata = json.loads(meta.read_text())
        if int(metadata.get("count", -1)) != expected_count:
            return False
        if int(metadata.get("dims", dims)) != dims:
            return False
        n_ids = sum(1 for line in ids.open() if line.strip())
        if n_ids != expected_count:
            return False
        arr = np.load(emb, mmap_mode="r")
        return arr.shape == (expected_count, dims)
    except (OSError, json.JSONDecodeError, ValueError, KeyError):
        return False


def projected_shard_is_complete(
    path: Path, expected_count: int, *, dims: int = OUTPUT_DIM
) -> bool:
    """Projected-store completeness (npy width must equal ``dims``, default 128)."""
    return shard_store_is_complete(path, expected_count, dims=dims)


def kind_wave_metas(
    root: Path, shards: list[dict], *, dims: int
) -> list[dict] | None:
    """Return per-shard metadata if every shard under ``root`` is complete."""
    metas: list[dict] = []
    for shard in shards:
        shard_i = int(shard["shard"])
        expected = int(shard["count"])
        path = root / f"shard_{shard_i:02d}"
        if not shard_store_is_complete(path, expected, dims=dims):
            return None
        meta = json.loads((path / "metadata.json").read_text())
        meta["shard"] = shard_i
        metas.append(meta)
    return metas


def projected_wave_metas(
    proj_root: Path, shards: list[dict], *, dims: int = OUTPUT_DIM
) -> list[dict] | None:
    """Return per-shard metadata if every projected shard is complete, else None."""
    return kind_wave_metas(proj_root, shards, dims=dims)


def completeness(wave_dir: Path, shards: list[dict]) -> WaveCompleteness:
    """AA, 3Di, and projected completeness for one wave directory."""

    def kind_done(kind: str) -> bool:
        spec = STORE_KINDS[kind]
        return (
            kind_wave_metas(wave_dir / spec["subdir"], shards, dims=spec["dims"])
            is not None
        )

    return WaveCompleteness(
        raw_aa=kind_done("aa"),
        raw_di=kind_done("3di"),
        projected=kind_done("projected"),
    )


def load_wave_shard_specs(prep_root: Path, wave_i: int, kind: str) -> list[dict]:
    """Per-shard counts from prepare's ``wave_XX/<kind>/manifest.json``."""
    manifest = prep_root / f"wave_{wave_i:02d}" / kind / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing prep manifest {manifest}")
    spec = json.loads(manifest.read_text())
    return list(spec["shards"])


def audit_raw_shards(
    waves_json: Path,
    embeddings_root: Path,
    *,
    expect_shards: int = 7,
    expect_n: int | None = None,
    dims: int = 1024,
) -> int:
    """Fail if any AA/3Di shard is incomplete or counts disagree with prep."""
    spec = json.loads(waves_json.read_text())
    catalog_n = int(spec["n"])
    if expect_n is not None and catalog_n != int(expect_n):
        raise RuntimeError(
            f"{waves_json}: n={catalog_n} != --expect-n {expect_n}"
        )
    prep_root = waves_json.parent
    failures: list[str] = []
    n_ok = 0
    for wave in spec["waves"]:
        wave_i = int(wave["wave"])
        wave_count = int(wave["count"])
        wave_dir = embeddings_root / f"wave_{wave_i:02d}"
        for kind in ("aa", "3di"):
            shards = load_wave_shard_specs(prep_root, wave_i, kind)
            if len(shards) != expect_shards:
                failures.append(
                    f"{wave_dir}/{kind}: {len(shards)} shards, expected {expect_shards}"
                )
                continue
            shard_sum = 0
            for shard in shards:
                shard_i = int(shard["shard"])
                expected = int(shard["count"])
                shard_sum += expected
                path = wave_dir / kind / f"shard_{shard_i:02d}"
                if shard_store_is_complete(path, expected, dims=dims):
                    n_ok += 1
                else:
                    failures.append(str(path))
            if shard_sum != wave_count:
                failures.append(
                    f"{wave_dir}/{kind}: shard counts sum to {shard_sum}, "
                    f"wave count {wave_count}"
                )
    if failures:
        preview = "\n".join(failures[:30])
        raise RuntimeError(
            f"{len(failures)} audit failure(s), {n_ok} shards ok:\n{preview}"
        )
    logger.info(
        "Audit passed: %d AA/3Di shards, n=%s", n_ok, f"{catalog_n:,}"
    )
    return n_ok


def assembled_store_is_complete(path: Path, expected_n: int, *, dims: int) -> bool:
    """True when an assembled store's metadata, ids, and npy shape match."""
    meta = path / "metadata.json"
    ids = path / "ids.txt"
    emb = path / "embeddings.npy"
    if not (meta.is_file() and ids.is_file() and emb.is_file()):
        return False
    try:
        metadata = json.loads(meta.read_text())
        if int(metadata.get("count", -1)) != expected_n:
            return False
        if int(metadata.get("dims", dims)) != dims:
            return False
        arr = np.load(emb, mmap_mode="r")
        if arr.shape != (expected_n, dims):
            return False
    except (OSError, json.JSONDecodeError, ValueError, KeyError):
        return False
    return True


def wave_dirs_from_json(
    waves_json: Path, embeddings_root: Path
) -> tuple[list[Path], int]:
    """Resolve wave_XX dirs from prepare's waves.json. Missing dirs fail."""
    spec = json.loads(waves_json.read_text())
    catalog_n = int(spec["n"])
    n_waves = int(spec["n_waves"])
    waves = list(spec["waves"])
    if len(waves) != n_waves:
        raise RuntimeError(
            f"{waves_json}: waves list has {len(waves)} entries, n_waves={n_waves}"
        )
    dirs: list[Path] = []
    running = 0
    for i, wave in enumerate(waves):
        wave_i = int(wave["wave"])
        if wave_i != i:
            raise RuntimeError(f"{waves_json}: waves[{i}] has wave={wave_i}")
        wave_dir = embeddings_root / f"wave_{wave_i:02d}"
        if not wave_dir.is_dir():
            raise FileNotFoundError(f"missing wave directory {wave_dir}")
        running += int(wave["count"])
        dirs.append(wave_dir)
    if running != catalog_n:
        raise RuntimeError(
            f"{waves_json}: per-wave counts sum to {running}, n={catalog_n}"
        )
    return dirs, catalog_n


def discover_shards(
    wave_dirs: list[Path],
    *,
    kind: str = "projected",
    expect_shards: int | None = None,
) -> list[Path]:
    """Shard directories in wave order, then shard index order, for ``kind``."""
    spec = STORE_KINDS[kind]
    subdir = spec["subdir"]
    shards: list[Path] = []
    for wave_dir in wave_dirs:
        kind_root = wave_dir / subdir
        if not kind_root.is_dir():
            raise FileNotFoundError(f"missing {subdir}/ under {wave_dir}")
        found = sorted(kind_root.glob("shard_*"))
        if not found:
            raise FileNotFoundError(f"no shard_* under {kind_root}")
        if expect_shards is not None and len(found) != expect_shards:
            raise RuntimeError(
                f"{kind_root}: found {len(found)} shards, expected {expect_shards}"
            )
        for path in found:
            done = path / "shard.done"
            if not done.is_file():
                raise RuntimeError(f"incomplete shard (no shard.done): {path}")
            shards.append(path)
    return shards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wave-dirs",
        type=Path,
        nargs="*",
        default=(),
        help="wave directories each containing <kind>/shard_XX/",
    )
    parser.add_argument(
        "--waves-json",
        type=Path,
        default=None,
        help="prepare waves.json; requires --embeddings-root",
    )
    parser.add_argument(
        "--embeddings-root",
        type=Path,
        default=None,
        help="directory containing wave_00, wave_01, ...",
    )
    parser.add_argument(
        "--kind",
        choices=tuple(STORE_KINDS),
        default="projected",
        help="store kind to assemble (default: projected)",
    )
    parser.add_argument(
        "--expect-shards",
        type=int,
        default=None,
        help="require this many shards in every wave",
    )
    parser.add_argument(
        "--expect-n",
        type=int,
        default=None,
        help="require assembled row count (default: waves.json n)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="assembled store directory (required unless --audit-only)",
    )
    parser.add_argument(
        "--head",
        type=Path,
        default=Path(
            "_archive/2026-08-dualfilt-production/production/aa3di_s40_seed40_head.pt"
        ),
        help="projection head (digest checked only for --kind projected)",
    )
    parser.add_argument("--expect-head-sha256", default=HEAD_SHA256)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing assembled store",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="check every AA/3Di shard against prep manifests, then exit",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.audit_only:
        if args.waves_json is None or args.embeddings_root is None:
            parser.error("--audit-only requires --waves-json and --embeddings-root")
        audit_raw_shards(
            args.waves_json,
            args.embeddings_root,
            expect_shards=args.expect_shards if args.expect_shards is not None else 7,
            expect_n=args.expect_n,
        )
        return

    if args.output_dir is None:
        parser.error("--output-dir is required unless --audit-only")

    if args.waves_json is not None:
        if args.embeddings_root is None:
            parser.error("--waves-json requires --embeddings-root")
        wave_dirs, catalog_n = wave_dirs_from_json(
            args.waves_json, args.embeddings_root
        )
        if args.expect_n is None:
            args.expect_n = catalog_n
        elif int(args.expect_n) != catalog_n:
            raise RuntimeError(
                f"--expect-n {args.expect_n} != waves.json n {catalog_n}"
            )
    elif args.wave_dirs:
        wave_dirs = list(args.wave_dirs)
    else:
        parser.error("pass --wave-dirs or --waves-json + --embeddings-root")

    kind_spec = STORE_KINDS[args.kind]
    dims = int(kind_spec["dims"])
    modality = str(kind_spec["modality"])

    head_sha = None
    if args.kind == "projected":
        if args.head.is_file() and args.expect_head_sha256:
            head_sha = sha256_file(args.head)
            if head_sha != args.expect_head_sha256:
                raise RuntimeError(
                    f"head sha256 {head_sha} != expected {args.expect_head_sha256}"
                )
            logger.info("Verified head sha256 %s", head_sha)
        elif args.expect_head_sha256:
            head_sha = args.expect_head_sha256

    shards = discover_shards(
        wave_dirs, kind=args.kind, expect_shards=args.expect_shards
    )
    logger.info("Assembling %d %s shards", len(shards), args.kind)

    counts = []
    n = 0
    for path in shards:
        meta = json.loads((path / "metadata.json").read_text())
        n_ids = sum(1 for line in (path / "ids.txt").open() if line.strip())
        if int(meta["count"]) != n_ids:
            raise RuntimeError(f"{path}: metadata count != ids.txt")
        if int(meta.get("dims", dims)) != dims:
            raise RuntimeError(f"{path}: dims {meta.get('dims')} != {dims}")
        counts.append(n_ids)
        n += n_ids
        logger.info("%s: %s rows", path, f"{n_ids:,}")

    if args.expect_n is not None and n != int(args.expect_n):
        raise RuntimeError(
            f"assembled {n} rows, expected {args.expect_n} "
            f"({len(wave_dirs)} waves, {len(shards)} shards)"
        )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name in ("embeddings.npy", "ids.txt", "metadata.json"):
        existing = out / name
        if existing.exists() and not args.overwrite:
            raise FileExistsError(f"{existing} exists; pass --overwrite")
        existing.unlink(missing_ok=True)

    logger.info("Writing ids.txt (%s)...", f"{n:,}")
    with (out / "ids.txt").open("w") as dst:
        for path in shards:
            with (path / "ids.txt").open() as src:
                for line in src:
                    if line.strip():
                        dst.write(line if line.endswith("\n") else line + "\n")

    logger.info("Pre-allocating embeddings.npy (%.1f GB)...", n * dims * 2 / 1e9)
    embeddings = np.lib.format.open_memmap(
        out / "embeddings.npy",
        mode="w+",
        dtype=np.float16,
        shape=(n, dims),
    )
    offset = 0
    for path, count in zip(shards, counts, strict=True):
        part = np.load(path / "embeddings.npy", mmap_mode="r")
        if part.shape != (count, dims):
            raise RuntimeError(f"{path}: shape {part.shape} != ({count}, {dims})")
        embeddings[offset : offset + count] = part
        offset += count
        logger.info("copied %s (offset now %s)", path.name, f"{offset:,}")
    embeddings.flush()

    sample_n = min(100_000, n)
    norms = np.linalg.norm(
        np.asarray(embeddings[:sample_n], dtype=np.float32), axis=1
    )
    metadata = {
        "dims": dims,
        "count": n,
        "dtype": "float16",
        "modality": modality,
        "n_waves": len(wave_dirs),
        "n_shards": len(shards),
        "wave_dirs": [str(p) for p in wave_dirs],
        "sample_norm_min": float(norms.min()),
        "sample_norm_max": float(norms.max()),
        "sample_norm_mean": float(norms.mean()),
    }
    if args.kind == "projected":
        metadata["aa_dim"] = 1024
        metadata["di_dim"] = 1024
        metadata["checkpoint"] = str(args.head)
        metadata["checkpoint_sha256"] = head_sha
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    logger.info("Wrote %s\n%s", out, json.dumps(metadata, indent=2))

    if args.kind == "projected" and not (
        0.99 <= norms.min() <= norms.max() <= 1.01
    ):
        logger.warning(
            "Sample L2 norms outside [0.99, 1.01]: %.6f–%.6f — check projection",
            norms.min(),
            norms.max(),
        )


if __name__ == "__main__":
    main()
