#!/usr/bin/env python3
"""Build the CATH S20 train/val/test split.

Universe is CATH v4.4.0 S100, classes 1-3. Val/test are one S20 domain per
remote-capable superfamily (two or more class 1-3 S20 domains, MMseqs-confirmed
remnant). Train is the rest of S100 minus those queries and their >=20% hits,
so every class 1-3 superfamily stays in train.

Do not use ``create_train_val_test_split.py`` (S35 / 30% ID) or the archived
S40-named constructor (wipe against abandoned queries).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

MIN_SEQ_ID = 0.2
COVERAGE = 0.8
COV_MODE = "0"
SENSITIVITY = 7.5
NUM_ITERATIONS = 3
MAX_SEQS = "1000000"
RANDOM_SEED = 42
FAILED_REMOTE_SFS = (
    "1.20.1050.20",
    "2.130.10.130",
    "3.30.20.10",
    "3.40.190.120",
    "3.40.50.10310",
)
BUCKET_ORDER = ("2", "3-10", "11-99", "100+")


def extract_domain_id(header: str) -> str:
    token = header.lstrip(">").split()[0]
    if "|" in token:
        token = token.split("|")[-1]
    if "/" in token:
        token = token.split("/")[0]
    return token


def parse_fasta(path: Path) -> dict[str, tuple[str, str]]:
    """Return domain_id -> (original header, sequence)."""
    records: dict[str, tuple[str, str]] = {}
    header: str | None = None
    chunks: list[str] = []
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith(">"):
                if header is not None:
                    domain_id = extract_domain_id(header)
                    records[domain_id] = (header, "".join(chunks))
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
        if header is not None:
            domain_id = extract_domain_id(header)
            records[domain_id] = (header, "".join(chunks))
    return records


def load_sf_map(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            domain_id, superfamily = line.split("\t")
            mapping[domain_id] = superfamily
    return mapping


def write_fasta(
    path: Path, records: dict[str, tuple[str, str]], ids: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for domain_id in ids:
            header, seq = records[domain_id]
            handle.write(f">{header}\n{seq}\n")


def write_ids(path: Path, ids: list[str]) -> None:
    path.write_text("".join(f"{domain_id}\n" for domain_id in ids))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mmseqs_version(binary: str) -> str:
    result = subprocess.run(
        [binary, "version"], check=True, capture_output=True, text=True
    )
    return result.stdout.strip().splitlines()[0].strip()


def run_mmseqs_search(
    *,
    mmseqs: str,
    query_fasta: Path,
    target_fasta: Path,
    hits_tsv: Path,
    threads: int,
) -> None:
    hits_tsv.parent.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="s20_split_mmseqs_"))
    try:
        query_db = tmpdir / "queryDB"
        target_db = tmpdir / "targetDB"
        result_db = tmpdir / "resultDB"
        search_tmp = tmpdir / "tmp"
        search_tmp.mkdir()
        subprocess.run(
            [mmseqs, "createdb", str(query_fasta), str(query_db)], check=True
        )
        subprocess.run(
            [mmseqs, "createdb", str(target_fasta), str(target_db)], check=True
        )
        subprocess.run(
            [
                mmseqs,
                "search",
                str(query_db),
                str(target_db),
                str(result_db),
                str(search_tmp),
                "--min-seq-id",
                str(MIN_SEQ_ID),
                "-c",
                str(COVERAGE),
                "--cov-mode",
                COV_MODE,
                "-s",
                str(SENSITIVITY),
                "--num-iterations",
                str(NUM_ITERATIONS),
                "--max-seqs",
                MAX_SEQS,
                "--threads",
                str(threads),
            ],
            check=True,
        )
        subprocess.run(
            [
                mmseqs,
                "convertalis",
                str(query_db),
                str(target_db),
                str(result_db),
                str(hits_tsv),
                "--format-output",
                "query,target,fident",
                "--threads",
                str(threads),
            ],
            check=True,
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def load_hits(path: Path) -> dict[str, set[str]]:
    hits: dict[str, set[str]] = defaultdict(set)
    with path.open() as handle:
        for line in handle:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            query, target, ident = parts[0], parts[1], float(parts[2])
            if ident >= MIN_SEQ_ID:
                hits[extract_domain_id(query)].add(extract_domain_id(target))
    return hits


def size_bucket(n: int) -> str:
    if n == 2:
        return "2"
    if n <= 10:
        return "3-10"
    if n <= 99:
        return "11-99"
    return "100+"


def choose_probe(
    probes: list[str],
    members: set[str],
    hits: dict[str, set[str]],
) -> tuple[str, int, int] | None:
    scored: list[tuple[int, int, str]] = []
    for query in probes:
        same_hits = {target for target in hits.get(query, set()) if target in members}
        same_hits.add(query)
        remnants = members - same_hits
        other_s20_live = sum(
            1
            for domain_id in probes
            if domain_id != query and domain_id not in same_hits
        )
        scored.append((len(remnants), other_s20_live, query))
    scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
    remnants, other_s20_live, query = scored[0]
    if remnants < 1:
        return None
    return query, remnants, other_s20_live


def split_bucket(sfs: list[str], rng: random.Random) -> tuple[list[str], list[str]]:
    ordered = list(sfs)
    rng.shuffle(ordered)
    n_val = round(len(ordered) / 3)
    return ordered[n_val:], ordered[:n_val]


def cath_level_counts(h_codes: set[str]) -> dict[str, int]:
    banks: dict[str, set[str]] = {"C": set(), "A": set(), "T": set(), "H": set()}
    for code in h_codes:
        parts = code.split(".")
        banks["C"].add(parts[0])
        banks["A"].add(".".join(parts[:2]))
        banks["T"].add(".".join(parts[:3]))
        banks["H"].add(code)
    return {level: len(codes) for level, codes in banks.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--s100-fasta",
        type=Path,
        default=Path("data/cath-domain-seqs-S100-c123.fasta"),
    )
    parser.add_argument(
        "--s20-list",
        type=Path,
        default=Path("data/non-redundant-data-sets/cath-dataset-nonredundant-S20.list"),
    )
    parser.add_argument(
        "--s20-fasta",
        type=Path,
        default=Path("data/non-redundant-data-sets/cath-dataset-nonredundant-S20.fa"),
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=Path("data/cath-domain-sf-list-c123.txt"),
    )
    parser.add_argument(
        "--cheap-hits",
        type=Path,
        default=Path("/tmp/contrasted-s20-cheap-nr-check/alignments.tsv"),
        help="Optional precomputed cheap-case S20-vs-S100 hits. Recomputed if missing.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    args = parse_args()
    output_dir: Path = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise SystemExit(f"Refusing to overwrite {output_dir}. Pass --force.")
    output_dir.mkdir(parents=True, exist_ok=True)

    version = mmseqs_version(args.mmseqs)
    logger.info("mmseqs %s", version)

    sf_map = load_sf_map(args.assignments)
    s100 = parse_fasta(args.s100_fasta)
    s20_list = [
        line.strip()
        for line in args.s20_list.read_text().splitlines()
        if line.strip()
    ]
    s20_c123 = [domain_id for domain_id in s20_list if domain_id in sf_map]
    if any(domain_id not in s100 for domain_id in s20_c123):
        missing = [d for d in s20_c123 if d not in s100]
        raise SystemExit(f"{len(missing)} class 1-3 S20 domains missing from S100")

    s100_by_sf: dict[str, set[str]] = defaultdict(set)
    for domain_id in s100:
        s100_by_sf[sf_map[domain_id]].add(domain_id)
    s20_by_sf: dict[str, list[str]] = defaultdict(list)
    for domain_id in s20_c123:
        s20_by_sf[sf_map[domain_id]].append(domain_id)
    cheap_sfs = sorted(sf for sf, ids in s20_by_sf.items() if len(ids) >= 2)
    logger.info("S100 domains %d SFs %d", len(s100), len(s100_by_sf))
    logger.info(
        "class 1-3 S20 domains %d; >=2-S20 SFs %d", len(s20_c123), len(cheap_sfs)
    )

    cheap_hits_path = args.cheap_hits
    if not cheap_hits_path.is_file():
        logger.info("Cheap-case hits missing; searching S20 probes vs S100")
        cheap_hits_path = output_dir / "cheap_case_hits.tsv"
        s20_records = parse_fasta(args.s20_fasta)
        query_ids = [d for sf in cheap_sfs for d in s20_by_sf[sf]]
        query_fasta = output_dir / "cheap_case_query.fasta"
        write_fasta(query_fasta, s20_records, query_ids)
        target_fasta = output_dir / "s100_domain_id.fasta"
        write_fasta(
            target_fasta,
            {k: (k, v[1]) for k, v in s100.items()},
            list(s100),
        )
        run_mmseqs_search(
            mmseqs=args.mmseqs,
            query_fasta=query_fasta,
            target_fasta=target_fasta,
            hits_tsv=cheap_hits_path,
            threads=args.threads,
        )
    hits = load_hits(cheap_hits_path)
    for query in {d for sf in cheap_sfs for d in s20_by_sf[sf]}:
        hits[query].add(query)

    chosen: dict[str, str] = {}
    failed: list[str] = []
    for sf in cheap_sfs:
        picked = choose_probe(s20_by_sf[sf], s100_by_sf[sf], hits)
        if picked is None:
            failed.append(sf)
            continue
        chosen[sf] = picked[0]
    if set(failed) != set(FAILED_REMOTE_SFS):
        logger.warning("Failed remote SFs %s (expected %s)", failed, FAILED_REMOTE_SFS)

    capable = sorted(chosen)
    by_bucket: dict[str, list[str]] = defaultdict(list)
    for sf in capable:
        by_bucket[size_bucket(len(s100_by_sf[sf]))].append(sf)

    rng = random.Random(args.seed)
    test_sfs: list[str] = []
    val_sfs: list[str] = []
    bucket_counts: dict[str, dict[str, int]] = {}
    for bucket in BUCKET_ORDER:
        test_part, val_part = split_bucket(sorted(by_bucket[bucket]), rng)
        test_sfs.extend(test_part)
        val_sfs.extend(val_part)
        bucket_counts[bucket] = {
            "n": len(by_bucket[bucket]),
            "test": len(test_part),
            "val": len(val_part),
        }
    if set(test_sfs) & set(val_sfs):
        raise SystemExit("val/test superfamily overlap")

    test_ids = [chosen[sf] for sf in test_sfs]
    val_ids = [chosen[sf] for sf in val_sfs]
    query_ids = test_ids + val_ids
    logger.info(
        "queries test/val %d/%d capable %d failed %d",
        len(test_ids),
        len(val_ids),
        len(capable),
        len(failed),
    )

    domain_id_records = {k: (k, v[1]) for k, v in s100.items()}
    query_fasta = output_dir / "val_test_queries.fasta"
    target_fasta = output_dir / "s100_domain_id.fasta"
    write_fasta(query_fasta, domain_id_records, query_ids)
    write_fasta(target_fasta, domain_id_records, list(s100))
    confirm_hits_path = output_dir / "val_test_vs_s100_hits.tsv"
    logger.info("Confirmatory MMseqs of %d queries vs S100", len(query_ids))
    run_mmseqs_search(
        mmseqs=args.mmseqs,
        query_fasta=query_fasta,
        target_fasta=target_fasta,
        hits_tsv=confirm_hits_path,
        threads=args.threads,
    )
    confirm_hits = load_hits(confirm_hits_path)
    remove_ids = set(query_ids)
    for query in query_ids:
        remove_ids |= confirm_hits.get(query, set())
        remove_ids.add(query)

    if len(remove_ids) <= len(query_ids):
        raise SystemExit(
            f"Wipe removed only query IDs ({len(remove_ids)}); hit parsing is wrong"
        )
    train_ids = [domain_id for domain_id in s100 if domain_id not in remove_ids]
    train_sfs = {sf_map[domain_id] for domain_id in train_ids}
    emptied_query = [
        sf for sf in test_sfs + val_sfs if sf not in train_sfs
    ]
    emptied_other = sorted(set(s100_by_sf) - train_sfs - set(test_sfs) - set(val_sfs))
    if emptied_query or emptied_other:
        raise SystemExit(
            "Split emptied superfamilies; query="
            f"{emptied_query} other={emptied_other}"
        )
    if len(train_sfs) != len(s100_by_sf):
        raise SystemExit(f"train SFs {len(train_sfs)} != {len(s100_by_sf)}")

    giants = [sf for sf in capable if size_bucket(len(s100_by_sf[sf])) == "100+"]
    giants_in_eval = set(giants) & (set(test_sfs) | set(val_sfs))
    if len(giants_in_eval) != len(giants):
        raise SystemExit("size-100+ cheap-case SFs missing from val/test")

    test_ids_sorted = sorted(test_ids)
    val_ids_sorted = sorted(val_ids)
    train_ids_sorted = sorted(train_ids)
    write_fasta(output_dir / "train.fasta", s100, train_ids_sorted)
    write_fasta(output_dir / "val.fasta", s100, val_ids_sorted)
    write_fasta(output_dir / "test.fasta", s100, test_ids_sorted)
    write_ids(output_dir / "train_ids.txt", train_ids_sorted)
    write_ids(output_dir / "val_ids.txt", val_ids_sorted)
    write_ids(output_dir / "test_ids.txt", test_ids_sorted)
    write_ids(output_dir / "failed_remote_superfamilies.txt", sorted(failed))

    with (output_dir / "chosen_probes.tsv").open("w") as handle:
        handle.write("superfamily\tsplit\tquery_id\ts100_size\n")
        for split_name, sfs in (("test", test_sfs), ("val", val_sfs)):
            for sf in sorted(sfs):
                handle.write(
                    f"{sf}\t{split_name}\t{chosen[sf]}\t{len(s100_by_sf[sf])}\n"
                )

    banks = cath_level_counts(train_sfs)
    lock = {
        "protocol": "cath_s20",
        "random_seed": args.seed,
        "mmseqs": {
            "version": version,
            "min_seq_id": MIN_SEQ_ID,
            "coverage": COVERAGE,
            "cov_mode": COV_MODE,
            "sensitivity": SENSITIVITY,
            "num_iterations": NUM_ITERATIONS,
        },
        "counts": {
            "s100_domains": len(s100),
            "s100_superfamilies": len(s100_by_sf),
            "cheap_case_sfs": len(cheap_sfs),
            "remote_capable_sfs": len(capable),
            "failed_remote_sfs": len(failed),
            "train_domains": len(train_ids_sorted),
            "val_queries": len(val_ids_sorted),
            "test_queries": len(test_ids_sorted),
            "train_h": len(train_sfs),
            "num_c": banks["C"],
            "num_a": banks["A"],
            "num_t": banks["T"],
            "num_h": banks["H"],
            "removed_by_identity_or_query": len(remove_ids),
        },
        "buckets": bucket_counts,
        "failed_remote_superfamilies": sorted(failed),
        "sha256": {
            "train.fasta": sha256_file(output_dir / "train.fasta"),
            "val.fasta": sha256_file(output_dir / "val.fasta"),
            "test.fasta": sha256_file(output_dir / "test.fasta"),
        },
    }
    (output_dir / "LOCK.json").write_text(json.dumps(lock, indent=2) + "\n")
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "params": {
                    "min_seq_id": MIN_SEQ_ID,
                    "random_seed": args.seed,
                    "allowed_classes": ["1", "2", "3"],
                    "nr_source": "cath-dataset-nonredundant-S20.fa",
                    "note": (
                        "Val/test = all MMseqs-confirmed >=2-S20 SFs, 1 per SF, "
                        "2:1 inside size buckets; train = S100 minus queries minus hits"
                    ),
                },
                "counts": {
                    "train_sequences": len(train_ids_sorted),
                    "val_sequences": len(val_ids_sorted),
                    "test_sequences": len(test_ids_sorted),
                    "removed_train_by_identity_or_testval": len(remove_ids),
                },
                "superfamilies": {
                    "train": len(train_sfs),
                    "val": len(val_ids_sorted),
                    "test": len(test_ids_sorted),
                },
            },
            indent=2,
        )
        + "\n"
    )
    logger.info(
        "Wrote %s train=%d val=%d test=%d train_h=%d",
        output_dir,
        len(train_ids_sorted),
        len(val_ids_sorted),
        len(test_ids_sorted),
        len(train_sfs),
    )


if __name__ == "__main__":
    main()
