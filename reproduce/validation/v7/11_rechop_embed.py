#!/usr/bin/env python3
"""E8: embed merged constructs (neighbour + fragment, and neighbour + control fragment) with ProstT5 and the seed-40 head.

Mirrors contrasted.embed.ProstT5Encoder (prefix token, mean over residue tokens, half precision, length-sorted batches).
usage: CUDA_VISIBLE_DEVICES=k 11_rechop_embed.py SEQ_PREFIX SHARD NSHARDS OUTNPZ [--calibrate N]
SEQ_PREFIX: files SEQ_PREFIX_aa.fasta / _3di.fasta holding every id in rechop_rowid.tsv.
Output: npz with keys id (constructs), z (n x 128 float16), plus calibration pairs (id, z_new, z_stored) when --calibrate > 0.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5EncoderModel, T5Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from v7lib import IDS, OUT, P, SEED

HEAD = "/SAN/orengolab/functional-families/contrasted/checkpoints/production/aa3di_s20_seed40_head.pt"
MODEL = "/dev/shm/prostt5"
MAX_LEN = 1000
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


def read_fasta(path, want):
    out, cur, keep = {}, None, False
    with open(path) as fh:
        for line in fh:
            if line[0] == ">":
                cur = line[1:].strip()
                keep = cur in want
            elif keep:
                out[cur] = line.strip()
    return out


class Head(nn.Module):
    def __init__(self, i=2048, h=512, o=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(0.0), nn.Linear(h, o))

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


@torch.inference_mode()
def encode(model, tok, seqs, modality, dev, max_res=4000, max_batch=100):
    pre = "<AA2fold>" if modality == "aa" else "<fold2AA>"
    items = sorted(seqs.items(), key=lambda kv: len(kv[1]), reverse=True)
    out, batch, res = {}, [], 0

    def flush():
        ids, fmt, ln = zip(*batch, strict=True)
        enc = tok.batch_encode_plus(list(fmt), add_special_tokens=True, padding="longest", return_tensors="pt").to(dev)
        h = model(enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
        for i, d in enumerate(ids):
            out[d] = h[i, 1 : ln[i] + 1].mean(0).float().cpu().numpy().astype(np.float16)

    for d, s in items:
        s = s.upper().translate(str.maketrans("UZOB", "XXXX")) if modality == "aa" else s.lower()
        batch.append((d, pre + " " + " ".join(s), len(s)))
        res += len(s)
        if len(batch) >= max_batch or res >= max_res or len(s) > 1000:
            flush()
            batch, res = [], 0
    if batch:
        flush()
    return out


ap = argparse.ArgumentParser()
ap.add_argument("seq_prefix")
ap.add_argument("shard", type=int)
ap.add_argument("nshards", type=int)
ap.add_argument("outnpz")
ap.add_argument("--calibrate", type=int, default=0)
a = ap.parse_args()

pool = pd.read_csv(OUT / "rechop_pool.tsv", sep="\t")
rid = pd.read_csv(OUT / "rechop_rowid.tsv", sep="\t").set_index("row")["id"].to_dict()
want = set(rid.values())
aa = read_fasta(f"{a.seq_prefix}_aa.fasta", want)
di = read_fasta(f"{a.seq_prefix}_3di.fasta", want)
log(f"sequences: aa {len(aa):,} 3di {len(di):,} of {len(want):,}")

# constructs: neighbour and fragment concatenated in chain order (side -1: neighbour precedes the fragment)
cons = {}
for i, r in enumerate(pool.itertuples()):
    if i % a.nshards != a.shard:
        continue
    n_id, f_id = rid.get(r.nbr_row), rid.get(r.row)
    c_id = rid.get(r.ctrl_row) if r.ctrl_row >= 0 else None
    for tag, frag in (("R", f_id), ("C", c_id)):
        if n_id is None or frag is None or n_id not in aa or frag not in aa or n_id not in di or frag not in di:
            continue
        first, second = (n_id, frag) if r.side == -1 else (frag, n_id)
        sa, sd = aa[first] + aa[second], di[first] + di[second]
        if len(sa) == len(sd) and len(sa) <= MAX_LEN:
            cons[f"{tag}|{r.row}"] = (sa, sd)
log(f"constructs: {len(cons):,}")

dev = torch.device("cuda")
tok = T5Tokenizer.from_pretrained(MODEL, do_lower_case=False, local_files_only=True)
model = T5EncoderModel.from_pretrained(MODEL, local_files_only=True).to(dev).half().eval()
head = Head()
ck = torch.load(HEAD, map_location="cpu")
head.load_state_dict(ck["state_dict"])
head = head.to(dev).eval()


def project(ids, seq_aa, seq_di):
    ea = encode(model, tok, seq_aa, "aa", dev)
    ed = encode(model, tok, seq_di, "3di", dev)
    x = torch.from_numpy(np.stack([np.concatenate([ea[i], ed[i]]) for i in ids]).astype(np.float32)).to(dev)
    with torch.inference_mode():
        return head(x).cpu().numpy().astype(np.float16)


ids = list(cons)
z = []
for s in range(0, len(ids), 20000):
    chunk = ids[s : s + 20000]
    z.append(project(chunk, {i: cons[i][0] for i in chunk}, {i: cons[i][1] for i in chunk}))
    log(f"{s + len(chunk):,}/{len(ids):,}")
res = {"id": np.array(ids), "z": np.concatenate(z) if z else np.zeros((0, 128), np.float16)}

if a.calibrate and a.shard == 0:
    rng = np.random.default_rng(SEED)
    rows = rng.choice(pool["nbr_row"].to_numpy(), size=a.calibrate, replace=False)
    cid = [rid[r] for r in rows if rid[r] in aa and rid[r] in di and len(aa[rid[r]]) <= MAX_LEN]
    zn = project(cid, {i: aa[i] for i in cid}, {i: di[i] for i in cid})
    emb = np.load(P / "ted_v6/projected_s20_seed40/embeddings.npy", mmap_mode="r")
    rowof = {rid[r]: r for r in rows}
    zs = np.stack([np.asarray(emb[rowof[i]]) for i in cid]).astype(np.float32)
    cos = (zn.astype(np.float32) * zs).sum(1)
    res.update({"cal_id": np.array(cid), "cal_new": zn, "cal_stored": zs.astype(np.float16)})
    log(f"calibration: cosine new vs stored median {np.median(cos):.5f}, 5th pct {np.percentile(cos, 5):.5f}, min {cos.min():.5f}")
np.savez(a.outnpz, **res)
log("done")
