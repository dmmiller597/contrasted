#!/usr/bin/env python3
"""Assign CATH H from TEDLH with a frozen Gene3D-style gate.

Gate: drop query-seeded profiles, then keep hits with Prob >= 90, E <= 1e-3,
and query/template coverage >= 70%. Assign the highest-Prob remaining hit.
Unassigned queries count as errors for accuracy; coverage is the assigned
fraction; precision is accuracy among assigned queries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CATH_H_RE = re.compile(r"\b(\d+\.\d+\.\d+\.\d+)\b")
TAIL_RE = re.compile(
    r"(\d+\.\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.+-]+)\s+([0-9.]+)\s+"
    r"(\d+)\s+(\d+)-(\d+)\s+(\d+)-(\d+)\s+\((\d+)\)\s*$"
)
HEADER_RE = re.compile(r"^>cath\|[^|]+\|([^/\s|]+)")
CLASSES = ("tedlh_class1", "tedlh_class2", "tedlh_class3")
CLASS_TAGS = ("c1", "c2", "c3")

MIN_PROB = 90.0
MAX_EVALUE = 1e-3
MIN_COVERAGE = 0.70
LEVELS = ("C", "A", "T", "H")


def cath_level(code: str, level: str) -> str:
    parts = code.split(".")
    if level == "C":
        return parts[0] if parts else ""
    if level == "A":
        return ".".join(parts[:2])
    if level == "T":
        return ".".join(parts[:3])
    return code


def load_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_label_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open() as handle:
        for line in handle:
            parts = line.split()
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def domain_id(header: str) -> str:
    match = HEADER_RE.match(header)
    if match:
        return match.group(1)
    token = header[1:].split()[0]
    if "|" in token:
        token = token.split("|")[-1]
    return token.split("/")[0]


def load_fasta(path: Path) -> dict[str, str]:
    sequences: dict[str, str] = {}
    current: str | None = None
    chunks: list[str] = []
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if current is not None:
                    sequences[current] = "".join(chunks)
                current = domain_id(line.rstrip("\n"))
                chunks = []
            elif current is not None:
                chunks.append(line.strip())
        if current is not None:
            sequences[current] = "".join(chunks)
    return sequences


def resolve_db(root: Path, class_name: str) -> Path:
    if (root / f"{class_name}_hhm.ffindex").is_file():
        return root / class_name
    if (root / class_name / f"{class_name}_hhm.ffindex").is_file():
        return root / class_name / class_name
    raise FileNotFoundError(f"no TEDLH {class_name} under {root}")


def resolve_class_dbs(root: Path) -> dict[str, Path]:
    return {tag: resolve_db(root, name) for tag, name in zip(CLASS_TAGS, CLASSES)}


def parse_hhr(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    qlen = None
    hits: list[dict] = []
    in_hits = False
    for line in path.read_text(errors="replace").splitlines():
        if qlen is None and line.startswith("Match_columns"):
            qlen = int(line.split()[1])
            continue
        if line.lstrip().startswith("No Hit"):
            in_hits = True
            continue
        if not in_hits:
            continue
        if not line.strip() or line.lstrip().startswith("No "):
            break
        tail = TAIL_RE.search(line)
        if tail is None:
            continue
        name = line.strip().split()[1]
        parts = name.split("|")
        seed = parts[1] if len(parts) > 1 else None
        cath = CATH_H_RE.search(name)
        qstart, qend = int(tail.group(7)), int(tail.group(8))
        tstart, tend, tlen = int(tail.group(9)), int(tail.group(10)), int(tail.group(11))
        qcov = (qend - qstart + 1) / qlen if qlen else float("nan")
        tcov = (tend - tstart + 1) / tlen if tlen else float("nan")
        hits.append(
            dict(
                target=name,
                seed=seed,
                h=cath.group(1) if cath else "",
                prob=float(tail.group(1)),
                evalue=float(tail.group(2)),
                qcov=qcov,
                tcov=tcov,
            )
        )
    return hits


def passes_gate(hit: dict) -> bool:
    if not hit.get("h"):
        return False
    if hit["prob"] < MIN_PROB or hit["evalue"] > MAX_EVALUE:
        return False
    if math.isnan(hit["qcov"]) or math.isnan(hit["tcov"]):
        return False
    return min(hit["qcov"], hit["tcov"]) >= MIN_COVERAGE


def assign_hits(hits: Iterable[dict], query_id: str) -> dict | None:
    kept = [hit for hit in hits if hit.get("seed") != query_id]
    kept.sort(key=lambda hit: (-hit["prob"], hit["evalue"], hit["target"]))
    for hit in kept:
        if passes_gate(hit):
            return hit
    return None


def hhr_paths(hhr_dir: Path, query_id: str) -> list[Path]:
    return [hhr_dir / f"{query_id}.{tag}.hhr" for tag in CLASS_TAGS]


def collect_hits(hhr_dir: Path, query_id: str) -> tuple[list[dict], bool]:
    hits: list[dict] = []
    complete = True
    for path in hhr_paths(hhr_dir, query_id):
        if not path.is_file() or path.stat().st_size == 0:
            complete = False
            continue
        hits.extend(parse_hhr(path))
    return hits, complete


def run_hhblits(
    query_fasta: Path,
    database: Path,
    output: Path,
    *,
    hhblits: Path,
    cpu: int = 1,
    iterations: int = 1,
) -> None:
    if output.is_file() and output.stat().st_size > 0:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".partial")
    if tmp.exists():
        tmp.unlink()
    subprocess.run(
        [
            str(hhblits),
            "-i",
            str(query_fasta),
            "-d",
            str(database),
            "-o",
            str(tmp),
            "-n",
            str(iterations),
            "-cpu",
            str(cpu),
            "-v",
            "0",
        ],
        check=True,
    )
    tmp.replace(output)


def prediction_row(
    query_id: str,
    true_sf: str,
    hit: dict | None,
    *,
    complete: bool,
) -> dict[str, object]:
    assigned = hit is not None
    predicted = hit["h"] if hit else ""
    return {
        "query_id": query_id,
        "true_sf": true_sf,
        "predicted_sf": predicted or "unassigned",
        "assigned": int(assigned),
        "correct": int(bool(assigned and predicted == true_sf)),
        "target": hit["target"] if hit else "",
        "prob": f"{hit['prob']:.1f}" if hit else "",
        "evalue": f"{hit['evalue']:.6g}" if hit else "",
        "qcov": f"{hit['qcov']:.6f}" if hit else "",
        "tcov": f"{hit['tcov']:.6f}" if hit else "",
        "hhr_complete": int(complete),
    }


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_id",
        "true_sf",
        "predicted_sf",
        "assigned",
        "correct",
        "target",
        "prob",
        "evalue",
        "qcov",
        "tcov",
        "hhr_complete",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_pred_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def bootstrap_ci(hits: list[int], n_replicates: int, seed: int) -> tuple[float, float]:
    if not hits:
        return float("nan"), float("nan")
    import random

    rng = random.Random(seed)
    n = len(hits)
    means: list[float] = []
    for _ in range(n_replicates):
        means.append(sum(hits[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * (n_replicates - 1))]
    hi = means[int(0.975 * (n_replicates - 1))]
    return lo, hi


def summarise(
    rows: list[dict],
    *,
    split: str,
    reachable: set[str] | None = None,
) -> dict:
    n = len(rows)
    assigned_rows = [row for row in rows if row["assigned"] in ("1", 1)]
    n_assigned = len(assigned_rows)
    n_correct = sum(int(row["correct"]) for row in rows)
    n_correct_assigned = sum(int(row["correct"]) for row in assigned_rows)
    n_complete = sum(int(row["hhr_complete"]) for row in rows)
    out: dict = {
        "split": split,
        "gate": {
            "min_prob": MIN_PROB,
            "max_evalue": MAX_EVALUE,
            "min_coverage": MIN_COVERAGE,
            "self_exclusion": True,
            "selection": "highest Prob among hits passing the gate",
        },
        "n_queries": n,
        "n_complete_hhr": n_complete,
        "n_assigned": n_assigned,
        "coverage": n_assigned / n if n else float("nan"),
        "precision": n_correct_assigned / n_assigned if n_assigned else float("nan"),
        "accuracy": n_correct / n if n else float("nan"),
    }
    for level in LEVELS:
        overall = [
            int(
                row["assigned"] in ("1", 1)
                and cath_level(row["true_sf"], level)
                == cath_level(row["predicted_sf"], level)
            )
            for row in rows
        ]
        accepted = [
            int(
                cath_level(row["true_sf"], level)
                == cath_level(row["predicted_sf"], level)
            )
            for row in assigned_rows
        ]
        out[f"accuracy_{level}"] = sum(overall) / n if n else float("nan")
        out[f"precision_{level}"] = (
            sum(accepted) / n_assigned if n_assigned else float("nan")
        )
        lo, hi = bootstrap_ci(overall, 2000, 20260921)
        out[f"accuracy_{level}_ci95"] = [lo, hi]
        if assigned_rows:
            plo, phi = bootstrap_ci(accepted, 2000, 20260921)
            out[f"precision_{level}_ci95"] = [plo, phi]
    if reachable is not None:
        reach_rows = [row for row in rows if row["query_id"] in reachable]
        reach_assigned = [row for row in reach_rows if row["assigned"] in ("1", 1)]
        n_r = len(reach_rows)
        n_ra = len(reach_assigned)
        n_rc = sum(int(row["correct"]) for row in reach_rows)
        n_rca = sum(int(row["correct"]) for row in reach_assigned)
        out["n_reachable"] = n_r
        out["reachable_coverage"] = n_ra / n_r if n_r else float("nan")
        out["reachable_precision"] = n_rca / n_ra if n_ra else float("nan")
        out["reachable_accuracy"] = n_rc / n_r if n_r else float("nan")
    return out


def gallery_superfamilies(gallery_dir: Path, label_map: dict[str, str]) -> set[str]:
    sfs: set[str] = set()
    for class_name in CLASSES:
        index = gallery_dir / class_name / f"{class_name}_hhm.ffindex"
        if not index.is_file():
            index = gallery_dir / f"{class_name}_hhm.ffindex"
        if not index.is_file():
            continue
        for line in index.read_text().splitlines():
            if not line.strip():
                continue
            key = line.split("\t", 1)[0]
            cath = CATH_H_RE.search(key)
            if cath:
                sfs.add(cath.group(1))
                continue
            seed = key.rsplit("_", 1)[0]
            if seed in label_map:
                sfs.add(label_map[seed])
    return sfs


def score_query(hhr_dir: str, query_id: str, true_sf: str) -> dict:
    hits, complete = collect_hits(Path(hhr_dir), query_id)
    hit = assign_hits(hits, query_id)
    return prediction_row(query_id, true_sf, hit, complete=complete)


def score_query_star(payload: tuple[str, str, str]) -> dict:
    hhr_dir, query_id, true_sf = payload
    return score_query(hhr_dir, query_id, true_sf)


def cmd_parse_hhr(args: argparse.Namespace) -> None:
    labels = load_label_map(args.labels) if args.labels.suffix != ".tsv" else {}
    if args.ids.suffix == ".tsv":
        with args.ids.open() as handle:
            roster = list(csv.DictReader(handle, delimiter="\t"))
        items = [(row["query_id"], row["true_sf"]) for row in roster]
    else:
        ids = load_ids(args.ids)
        missing = [qid for qid in ids if qid not in labels]
        if missing:
            raise SystemExit(f"{len(missing)} ids lack labels, e.g. {missing[:3]}")
        items = [(qid, labels[qid]) for qid in ids]
    jobs = [(str(args.hhr_dir), query_id, true_sf) for query_id, true_sf in items]
    workers = max(1, args.workers)
    if workers == 1:
        rows = [score_query_star(job) for job in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor

        chunksize = max(1, min(64, len(jobs) // (workers * 4) or 1))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(score_query_star, jobs, chunksize=chunksize))
            print(f"parsed {len(rows)}/{len(jobs)}", flush=True)
    rows.sort(key=lambda row: row["query_id"])
    write_tsv(args.out_tsv, rows)
    print(f"wrote {args.out_tsv} n={len(rows)} assigned={sum(r['assigned'] for r in rows)}")


def search_one(
    query_id: str,
    sequence: str,
    work: Path,
    dbs: dict[str, Path],
    hhblits: Path,
    *,
    iterations: int = 1,
) -> tuple[list[dict], bool]:
    fasta = work / f"{query_id}.fasta"
    fasta.write_text(f">{query_id}\n{sequence}\n")
    complete = True
    hits: list[dict] = []
    for tag, database in dbs.items():
        hhr = work / f"{query_id}.{tag}.hhr"
        try:
            run_hhblits(
                fasta, database, hhr, hhblits=hhblits, iterations=iterations
            )
        except subprocess.CalledProcessError:
            complete = False
            continue
        if not hhr.is_file() or hhr.stat().st_size == 0:
            complete = False
            continue
        hits.extend(parse_hhr(hhr))
    return hits, complete


def cmd_search(args: argparse.Namespace) -> None:
    sequences = load_fasta(args.fasta)
    labels = load_label_map(args.labels) if args.labels.suffix != ".tsv" else {}
    if args.ids.suffix == ".tsv":
        with args.ids.open() as handle:
            roster = list(csv.DictReader(handle, delimiter="\t"))
        items = [(row["query_id"], row["true_sf"]) for row in roster]
    else:
        ids = load_ids(args.ids)
        items = [(qid, labels[qid]) for qid in ids]
    if args.start is not None or args.stride:
        start = args.start or 0
        stride = args.stride or 1
        items = items[start::stride]
    done: set[str] = set()
    rows: list[dict] = []
    if args.out_tsv.is_file() and args.out_tsv.stat().st_size > 0:
        rows = load_pred_rows(args.out_tsv)
        done = {row["query_id"] for row in rows}
        items = [(qid, sf) for qid, sf in items if qid not in done]
    dbs = resolve_class_dbs(args.gallery)
    hhblits = args.hhblits
    work = Path(args.tmp or tempfile.mkdtemp(prefix="tedlh_gated_"))
    work.mkdir(parents=True, exist_ok=True)
    missing_seq = [qid for qid, _ in items if qid not in sequences]
    if missing_seq:
        raise SystemExit(f"{len(missing_seq)} sequences missing, e.g. {missing_seq[:3]}")

    def one(item: tuple[str, str]) -> dict:
        query_id, true_sf = item
        hits, complete = search_one(
            query_id,
            sequences[query_id],
            work,
            dbs,
            hhblits,
            iterations=args.n,
        )
        hit = assign_hits(hits, query_id)
        return prediction_row(query_id, true_sf, hit, complete=complete)

    workers = max(1, args.workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(one, item): item[0] for item in items}
        n = len(futs)
        finished = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            finished += 1
            if finished % 25 == 0 or finished == n:
                write_tsv(args.out_tsv, sorted(rows, key=lambda row: row["query_id"]))
                print(f"searched {finished}/{n}", flush=True)
    write_tsv(args.out_tsv, sorted(rows, key=lambda row: row["query_id"]))
    print(f"wrote {args.out_tsv} n={len(rows)}")


def cmd_metrics(args: argparse.Namespace) -> None:
    rows = load_pred_rows(args.pred_tsv)
    reachable = set(load_ids(args.reachable)) if args.reachable else None
    summary = summarise(rows, split=args.split, reachable=reachable)
    if args.gallery and args.labels:
        labels = load_label_map(args.labels)
        gallery_sfs = gallery_superfamilies(args.gallery, labels)
        reach_ids = {row["query_id"] for row in rows if row["true_sf"] in gallery_sfs}
        summary.update(summarise(rows, split=args.split, reachable=reach_ids))
        summary["gallery_superfamilies"] = len(gallery_sfs)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    parse = sub.add_parser("parse-hhr", help="Score existing per-class .hhr files")
    parse.add_argument("--hhr-dir", type=Path, required=True)
    parse.add_argument("--ids", type=Path, required=True)
    parse.add_argument("--labels", type=Path, required=True)
    parse.add_argument("--out-tsv", type=Path, required=True)
    parse.add_argument("--workers", type=int, default=1)
    parse.set_defaults(func=cmd_parse_hhr)

    search = sub.add_parser("search", help="HHblits then apply the gate")
    search.add_argument("--fasta", type=Path, required=True)
    search.add_argument("--ids", type=Path, required=True)
    search.add_argument("--labels", type=Path, required=True)
    search.add_argument("--gallery", type=Path, required=True)
    search.add_argument("--hhblits", type=Path, required=True)
    search.add_argument("--out-tsv", type=Path, required=True)
    search.add_argument("--tmp", type=Path)
    search.add_argument("--workers", type=int, default=4)
    search.add_argument("--n", type=int, default=1)
    search.add_argument("--start", type=int)
    search.add_argument("--stride", type=int)
    search.set_defaults(func=cmd_search)

    metrics = sub.add_parser("metrics", help="Coverage / precision / accuracy")
    metrics.add_argument("--pred-tsv", type=Path, required=True)
    metrics.add_argument("--out-json", type=Path, required=True)
    metrics.add_argument("--split", required=True)
    metrics.add_argument("--reachable", type=Path)
    metrics.add_argument("--gallery", type=Path)
    metrics.add_argument("--labels", type=Path)
    metrics.set_defaults(func=cmd_metrics)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    args.func(args)


if __name__ == "__main__":
    main()
