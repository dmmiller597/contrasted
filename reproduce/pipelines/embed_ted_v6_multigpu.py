#!/usr/bin/env python3
"""Multi-GPU ProstT5 embedding for TED v6 keep-list (labels optional).

Design differences from the archived S40-rep encoder:

* **One EmbeddingStore per shard** — failed shard = delete that directory and
  rerun; never share a multi-hundred-GB memmap across seven writers.
* **Resume** — skip shards that already have ``shard.done`` + matching
  ``metadata.json`` count. Never wipe completed siblings on restart.
* **Labels optional** — query dump does not need ``labels.npy``.
* **Per-shard FASTA** — if ``shards[i].fasta`` is set (from
  ``prepare_ted_v6_embed_shards.py``), the worker streams only that slice.

Coordinator::

    .venv/bin/python reproduce/pipelines/embed_ted_v6_multigpu.py \\
      --manifest $CONTRASTED_SCRATCH/ted_v6_prep/aa/manifest.json \\
      --output-dir $CONTRASTED_SCRATCH/embeddings/ted_v6/wave00/aa \\
      --gpus 0,1,2,3,4,5,6 --num-gpus 7 \\
      --modality aa \\
      --model $PROSTT5_FP16
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.machinery
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import transformers
from tqdm import tqdm


def _stub_sklearn_if_scipy_unusable() -> None:
    """T5EncoderModel import pulls sklearn and scipy through unused generation/loss code.

    The robin venv scipy needs GLIBC 2.27. gpu.q CentOS 7 nodes have 2.17.
    Encoding never calls those symbols. Stub them after ``import transformers``
    so find_spec still sees the real packages.
    """
    try:
        import scipy.special  # noqa: F401
        import scipy.optimize  # noqa: F401
        return
    except ImportError:
        pass

    def _mod(name: str, is_pkg: bool = False) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        if is_pkg:
            mod.__path__ = []
        return mod

    metrics = _mod("sklearn.metrics")

    def roc_curve(*_a, **_k):
        raise RuntimeError("sklearn.metrics.roc_curve is stubbed on this host")

    metrics.roc_curve = roc_curve
    sklearn = _mod("sklearn", is_pkg=True)
    sklearn.metrics = metrics

    class LinAlgError(Exception):
        pass

    def linear_sum_assignment(*_a, **_k):
        raise RuntimeError("scipy.optimize is stubbed on this host")

    scipy = _mod("scipy", is_pkg=True)
    optimize = _mod("scipy.optimize")
    linalg = _mod("scipy.linalg")
    special = _mod("scipy.special")
    sparse = _mod("scipy.sparse")
    optimize.linear_sum_assignment = linear_sum_assignment
    linalg.LinAlgError = LinAlgError
    linalg.cholesky = linear_sum_assignment
    linalg.issymmetric = lambda *_a, **_k: False
    scipy.optimize = optimize
    scipy.linalg = linalg
    scipy.special = special
    scipy.sparse = sparse

    sys.modules.update(
        {
            "sklearn": sklearn,
            "sklearn.metrics": metrics,
            "scipy": scipy,
            "scipy.optimize": optimize,
            "scipy.linalg": linalg,
            "scipy.special": special,
            "scipy.sparse": sparse,
        }
    )
    print(
        "sklearn/scipy stubbed: scipy is not importable on this host",
        file=sys.stderr,
        flush=True,
    )


_stub_sklearn_if_scipy_unusable()
from transformers import T5EncoderModel, T5Tokenizer  # noqa: E402

from contrasted.embed import PROSTT5_DIM, _format_sequence  # noqa: E402

logger = logging.getLogger(__name__)

_OOM_ERRORS: tuple[type[BaseException], ...] = (torch.cuda.OutOfMemoryError,)
if hasattr(torch, "OutOfMemoryError"):
    _OOM_ERRORS = tuple(dict.fromkeys((*_OOM_ERRORS, torch.OutOfMemoryError)))


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fasta_id(header: str) -> str:
    return header.lstrip(">").split()[0]


def load_prostt5(model_dir: str, device: torch.device, half: bool):
    logger.info("Loading ProstT5 from %s on %s (local_files_only)", model_dir, device)
    dtype = torch.float16 if half else torch.float32
    model = (
        T5EncoderModel.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=dtype,
        )
        .to(device)
        .eval()
    )
    tokenizer = T5Tokenizer.from_pretrained(
        model_dir, do_lower_case=False, local_files_only=True
    )
    return model, tokenizer


@torch.inference_mode()
def process_batch(batch, model, tokenizer, device: torch.device):
    domain_ids, seqs, seq_lens = zip(*batch, strict=True)
    token_encoding = tokenizer.batch_encode_plus(
        list(seqs),
        add_special_tokens=True,
        padding="longest",
        return_tensors="pt",
    ).to(device)
    output = model(
        token_encoding.input_ids,
        attention_mask=token_encoding.attention_mask,
    )
    pooled = []
    for batch_idx, s_len in enumerate(seq_lens):
        emb = output.last_hidden_state[batch_idx, 1 : s_len + 1]
        pooled.append(emb.mean(dim=0))
    return domain_ids, torch.stack(pooled, dim=0)


def iter_fasta(fasta_path: Path, keep_ids: set[str] | None = None):
    """Yield ``(id, sequence)``; optionally filter to ``keep_ids``."""
    current_id = None
    keep = False
    chunks: list[str] = []
    with fasta_path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if keep and current_id is not None:
                    yield current_id, "".join(chunks).replace("-", "")
                current_id = fasta_id(line)
                keep = keep_ids is None or current_id in keep_ids
                chunks = []
            elif keep:
                chunks.append(line.strip())
        if keep and current_id is not None:
            yield current_id, "".join(chunks).replace("-", "")


def shard_dir(output_root: Path, shard_i: int) -> Path:
    return output_root / f"shard_{shard_i:02d}"


def shard_is_complete(path: Path, expected_count: int) -> bool:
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
        n_ids = sum(1 for line in ids.open() if line.strip())
        if n_ids != expected_count:
            return False
        arr = np.load(emb, mmap_mode="r")
        return int(arr.shape[0]) == expected_count
    except (OSError, json.JSONDecodeError, ValueError):
        return False


def read_progress(out: Path, count: int) -> int:
    path = out / "progress.json"
    if not path.is_file():
        return 0
    try:
        n = int(json.loads(path.read_text()).get("n_written", 0))
    except (OSError, json.JSONDecodeError, ValueError):
        return 0
    if 0 < n <= count:
        return n
    return 0


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_progress(out: Path, n_written: int, count: int) -> None:
    tmp = out / "progress.json.tmp"
    tmp.write_text(json.dumps({"n_written": n_written, "count": count}) + "\n")
    _fsync(tmp)
    tmp.replace(out / "progress.json")


def _acquire_shard_lock(out: Path) -> int:
    lock_fd = os.open(out / ".worker.lock", os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(lock_fd)
        raise RuntimeError(f"{out} is locked by another worker") from exc
    return lock_fd


def run_worker(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text())
    shard = manifest["shards"][args.worker_shard]
    count = int(shard["count"])
    shard_ids = [
        line.strip()
        for line in Path(shard["ids_file"]).read_text().splitlines()
        if line.strip()
    ]
    if len(shard_ids) != count:
        raise RuntimeError(
            f"Shard {args.worker_shard}: ids file has {len(shard_ids)}, expected {count}"
        )

    out = shard_dir(Path(args.output_dir), int(shard["shard"]))
    if shard_is_complete(out, count) and not args.overwrite_shard:
        logger.info("Shard %s already complete at %s — skipping", shard["shard"], out)
        return

    if args.overwrite_shard and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    lock_fd = _acquire_shard_lock(out)
    try:
        _run_worker_locked(args, manifest, shard, shard_ids, count, out)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _run_worker_locked(
    args: argparse.Namespace,
    manifest: dict,
    shard: dict,
    shard_ids: list[str],
    count: int,
    out: Path,
) -> None:
    n_done = 0 if args.overwrite_shard else read_progress(out, count)
    emb_path = out / "embeddings.npy"
    reuse = False
    if n_done > 0 and emb_path.is_file():
        embeddings = np.load(emb_path, mmap_mode="r+")
        if embeddings.shape == (count, PROSTT5_DIM):
            reuse = True
        else:
            logger.warning(
                "Shard %s memmap shape %s != (%s, %s); starting over",
                shard["shard"],
                embeddings.shape,
                count,
                PROSTT5_DIM,
            )
            n_done = 0
    if not reuse:
        n_done = 0
        for name in ("embeddings.npy", "metadata.json", "shard.done", "progress.json"):
            (out / name).unlink(missing_ok=True)
        embeddings = np.lib.format.open_memmap(
            emb_path, mode="w+", dtype=np.float16, shape=(count, PROSTT5_DIM)
        )
    ids_path = out / "ids.txt"
    if not ids_path.is_file():
        ids_path.write_text("\n".join(shard_ids) + "\n")

    if n_done:
        logger.info("Resuming shard %s from %s / %s", shard["shard"], f"{n_done:,}", f"{count:,}")

    device = get_device()
    model, tokenizer = load_prostt5(args.model, device, half=True)
    embedding_dim = int(getattr(model.config, "d_model", PROSTT5_DIM))
    if embedding_dim != PROSTT5_DIM:
        raise RuntimeError(f"unexpected ProstT5 dim {embedding_dim}")

    batch: list[tuple[str, str, int]] = []
    n_written = n_done
    last_flush = n_done
    progress = tqdm(
        total=count, initial=n_done, desc=f"shard{int(shard['shard']):02d}", unit="seq"
    )

    fasta_path = Path(shard.get("fasta") or manifest.get("reps_fasta") or manifest["fasta"])
    keep_ids = None if shard.get("fasta") else set(shard_ids)

    def write_rows(domain_ids, pooled_np) -> None:
        nonlocal n_written, last_flush
        for i, domain_id in enumerate(domain_ids):
            expected = shard_ids[n_written]
            if domain_id != expected:
                raise RuntimeError(
                    f"Shard {args.worker_shard}: FASTA order broke resume "
                    f"(got {domain_id}, expected {expected} at index {n_written})"
                )
            embeddings[n_written] = pooled_np[i]
            n_written += 1
        progress.update(len(domain_ids))
        if n_written - last_flush >= args.flush_every:
            embeddings.flush()
            _fsync(emb_path)
            write_progress(out, n_written, count)
            last_flush = n_written

    def flush_batch(items: list[tuple[str, str, int]]) -> None:
        if not items:
            return
        try:
            domain_ids, pooled = process_batch(items, model, tokenizer, device)
            pooled_np = pooled.detach().cpu().numpy().astype(np.float16, copy=False)
            write_rows(domain_ids, pooled_np)
        except _OOM_ERRORS:
            torch.cuda.empty_cache()
            if len(items) > 1:
                mid = max(1, len(items) // 2)
                logger.warning(
                    "OOM on batch of %s; splitting to %s+%s",
                    len(items),
                    mid,
                    len(items) - mid,
                )
                flush_batch(items[:mid])
                flush_batch(items[mid:])
                return
            logger.warning(
                "OOM on singleton %s (len=%s); retrying after empty_cache",
                items[0][0],
                items[0][2],
            )
            try:
                domain_ids, pooled = process_batch(items, model, tokenizer, device)
                pooled_np = pooled.detach().cpu().numpy().astype(np.float16, copy=False)
                write_rows(domain_ids, pooled_np)
            except _OOM_ERRORS:
                torch.cuda.empty_cache()
                skipped = out / "oom_skipped.jsonl"
                with skipped.open("a") as handle:
                    handle.write(
                        json.dumps({"id": items[0][0], "len": items[0][2]}) + "\n"
                    )
                logger.error(
                    "OOM retry failed on %s (len=%s); writing zeros and continuing (%s)",
                    items[0][0],
                    items[0][2],
                    skipped,
                )
                zeros = np.zeros((1, PROSTT5_DIM), dtype=np.float16)
                write_rows((items[0][0],), zeros)

    try:
        for i, (domain_id, seq) in enumerate(iter_fasta(fasta_path, keep_ids)):
            if i < n_done:
                continue
            if domain_id != shard_ids[i]:
                raise RuntimeError(
                    f"Shard {args.worker_shard}: fasta[{i}]={domain_id} "
                    f"!= ids[{i}]={shard_ids[i]}"
                )
            seq_len = len(seq)
            if seq_len == 0:
                raise RuntimeError(f"empty sequence {domain_id} at index {i}")
            n_res = sum(s for _, _, s in batch) + seq_len
            if batch and (
                len(batch) >= args.max_batch
                or n_res > args.max_residues
                or seq_len > args.max_seq_len
            ):
                flush_batch(batch)
                batch = []
            batch.append(
                (domain_id, _format_sequence(seq, modality=args.modality), seq_len)
            )
            if seq_len > args.max_seq_len:
                flush_batch(batch)
                batch = []
        flush_batch(batch)
    finally:
        progress.close()
        embeddings.flush()
        _fsync(emb_path)
        write_progress(out, n_written, count)

    if n_written != count:
        raise RuntimeError(
            f"Shard {args.worker_shard}: wrote {n_written}/{count} "
            f"(missing {count - n_written} sequences in {fasta_path})"
        )

    metadata = {
        "dims": PROSTT5_DIM,
        "count": count,
        "dtype": "float16",
        "source": str(fasta_path),
        "modality": args.modality,
        "shard": int(shard["shard"]),
        "model": args.model,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "shard.done").write_text(
        json.dumps(
            {
                "shard": int(shard["shard"]),
                "count": count,
                "written": n_written,
                "modality": args.modality,
            }
        )
        + "\n"
    )
    logger.info("Shard %s complete: wrote %s rows to %s", shard["shard"], f"{count:,}", out)


def merge_shards_if_requested(args: argparse.Namespace, shards: list[dict]) -> None:
    """Optionally concatenate per-shard stores into one wave-level store."""
    if not args.merge:
        return
    output_dir = Path(args.output_dir)
    merged = output_dir / "merged"
    if shard_is_complete(merged, sum(int(s["count"]) for s in shards)) and not args.overwrite:
        logger.info("Merged store already complete at %s", merged)
        return
    if merged.exists():
        shutil.rmtree(merged)
    merged.mkdir(parents=True)

    ordered_ids: list[str] = []
    for shard in shards:
        ordered_ids.extend(
            line.strip()
            for line in Path(shard["ids_file"]).read_text().splitlines()
            if line.strip()
        )
    n = len(ordered_ids)
    logger.info("Merging %d shards -> %s (%s rows)", len(shards), merged, f"{n:,}")
    (merged / "ids.txt").write_text("\n".join(ordered_ids) + "\n")
    embeddings = np.lib.format.open_memmap(
        merged / "embeddings.npy",
        mode="w+",
        dtype=np.float16,
        shape=(n, PROSTT5_DIM),
    )
    offset = 0
    for shard in shards:
        path = shard_dir(output_dir, int(shard["shard"]))
        part = np.load(path / "embeddings.npy", mmap_mode="r")
        count = int(shard["count"])
        if part.shape[0] != count:
            raise RuntimeError(f"{path}: shape {part.shape} != count {count}")
        embeddings[offset : offset + count] = part
        offset += count
        logger.info("copied shard %s", shard["shard"])
    embeddings.flush()
    metadata = {
        "dims": PROSTT5_DIM,
        "count": n,
        "dtype": "float16",
        "modality": args.modality,
        "source": "merged per-shard stores",
        "n_shards": len(shards),
        "model": args.model,
    }
    (merged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (merged / "shard.done").write_text(
        json.dumps({"merged": True, "count": n, "n_shards": len(shards)}) + "\n"
    )


def run_coordinator(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text())
    shards = list(manifest["shards"])
    if args.num_gpus != len(shards):
        raise ValueError(
            f"num_gpus={args.num_gpus} but manifest has {len(shards)} shards"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_ids = [int(x) for x in args.gpus.split(",")]
    if len(gpu_ids) < len(shards):
        raise ValueError(f"Need {len(shards)} GPUs, got {len(gpu_ids)}: {gpu_ids}")

    env_base = os.environ.copy()
    env_base["HF_HOME"] = args.hf_home
    env_base["TRANSFORMERS_CACHE"] = args.hf_home
    env_base["HF_HUB_OFFLINE"] = "1"
    env_base["TRANSFORMERS_OFFLINE"] = "1"
    env_base["TOKENIZERS_PARALLELISM"] = "false"

    procs: list[subprocess.Popen] = []
    log_dir = output_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    t0 = time.time()
    script = Path(__file__).resolve()

    for shard in shards:
        shard_i = int(shard["shard"])
        out = shard_dir(output_dir, shard_i)
        if shard_is_complete(out, int(shard["count"])) and not args.overwrite:
            logger.info("Skipping complete shard %s", shard_i)
            continue
        gpu = gpu_ids[shard_i]
        log_path = log_dir / f"shard_{shard_i:02d}.log"
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        cmd = [
            sys.executable,
            str(script),
            "--worker-shard",
            str(shard_i),
            "--manifest",
            str(args.manifest),
            "--output-dir",
            str(output_dir),
            "--model",
            args.model,
            "--max-batch",
            str(args.max_batch),
            "--max-residues",
            str(args.max_residues),
            "--max-seq-len",
            str(args.max_seq_len),
            "--flush-every",
            str(args.flush_every),
            "--modality",
            args.modality,
        ]
        if args.overwrite:
            cmd.append("--overwrite-shard")
        logger.info("Launching shard %s on GPU %s -> %s", shard_i, gpu, log_path)
        log_f = log_path.open("a")
        procs.append(
            (
                shard_i,
                subprocess.Popen(
                    cmd,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=str(Path.cwd()),
                ),
            )
        )

    failures = []
    for shard_i, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failures.append((shard_i, rc))
            logger.error("Shard %s exited with code %s", shard_i, rc)

    if failures:
        raise RuntimeError(f"Worker failures: {failures}")

    for shard in shards:
        path = shard_dir(output_dir, int(shard["shard"]))
        if not shard_is_complete(path, int(shard["count"])):
            raise RuntimeError(f"Missing/incomplete shard store: {path}")

    merge_shards_if_requested(args, shards)

    elapsed = time.time() - t0
    n = sum(int(s["count"]) for s in shards)
    summary = {
        "n_sequences": n,
        "n_shards": len(shards),
        "gpus": gpu_ids[: len(shards)],
        "elapsed_seconds": round(elapsed, 1),
        "seq_per_s": round(n / elapsed, 1) if elapsed else None,
        "output_dir": str(output_dir),
        "modality": args.modality,
        "merged": bool(args.merge),
    }
    (output_dir / "embed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(
        "All shards done: %s sequences in %.1fs (%.1f seq/s)",
        f"{n:,}",
        elapsed,
        n / elapsed if elapsed else 0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        default=os.path.join(
            os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
            "hub/models--Rostlab--ProstT5_fp16/snapshots/"
            "07a6547d51de603f1be84fd9f2db4680ee535a86",
        ),
    )
    parser.add_argument(
        "--hf-home",
        default=os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
    )
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6")
    parser.add_argument("--num-gpus", type=int, default=7)
    parser.add_argument("--max-batch", type=int, default=256)
    parser.add_argument("--max-residues", type=int, default=8000)
    parser.add_argument("--max-seq-len", type=int, default=1200)
    parser.add_argument("--flush-every", type=int, default=5000)
    parser.add_argument("--modality", choices=("aa", "3di"), default="aa")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="after all shards finish, write output-dir/merged/ EmbeddingStore",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="re-encode incomplete OR complete shards (per-shard only)",
    )
    parser.add_argument(
        "--overwrite-shard",
        action="store_true",
        help="Internal: wipe this worker's shard directory before writing",
    )
    parser.add_argument("--worker-shard", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    if args.worker_shard is not None:
        run_worker(args)
    else:
        run_coordinator(args)


if __name__ == "__main__":
    main()
