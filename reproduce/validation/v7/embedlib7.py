"""ProstT5 + seed-40 projection head, mirroring contrasted.embed.ProstT5Encoder (shared by E4)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import T5EncoderModel, T5Tokenizer

HEAD = "/SAN/orengolab/functional-families/contrasted/checkpoints/production/aa3di_s20_seed40_head.pt"
MODEL = "/dev/shm/prostt5"


class Head(nn.Module):
    def __init__(self, i=2048, h=512, o=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(0.0), nn.Linear(h, o))

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


def load(dev="cuda"):
    tok = T5Tokenizer.from_pretrained(MODEL, do_lower_case=False, local_files_only=True)
    model = T5EncoderModel.from_pretrained(MODEL, local_files_only=True).to(dev).half().eval()
    head = Head(); head.load_state_dict(torch.load(HEAD, map_location="cpu")["state_dict"]); head = head.to(dev).eval()
    return tok, model, head


@torch.inference_mode()
def encode(model, tok, seqs, modality, dev="cuda", max_res=4000, max_batch=100):
    pre = "<AA2fold>" if modality == "aa" else "<fold2AA>"
    out, batch, res = {}, [], 0

    def flush():
        ids, fmt, ln = zip(*batch, strict=True)
        enc = tok.batch_encode_plus(list(fmt), add_special_tokens=True, padding="longest", return_tensors="pt").to(dev)
        h = model(enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
        for i, d in enumerate(ids):
            out[d] = h[i, 1 : ln[i] + 1].mean(0).float().cpu().numpy().astype(np.float16)

    for d, s in sorted(seqs.items(), key=lambda kv: len(kv[1]), reverse=True):
        s = s.upper().translate(str.maketrans("UZOB", "XXXX")) if modality == "aa" else s.lower()
        batch.append((d, pre + " " + " ".join(s), len(s))); res += len(s)
        if len(batch) >= max_batch or res >= max_res or len(s) > 1000:
            flush(); batch, res = [], 0
    if batch:
        flush()
    return out


def project(model, tok, head, aa, di, dev="cuda"):
    ids = list(aa)
    ea, ed = encode(model, tok, aa, "aa", dev), encode(model, tok, di, "3di", dev)
    x = torch.from_numpy(np.stack([np.concatenate([ea[i], ed[i]]) for i in ids]).astype(np.float32)).to(dev)
    with torch.inference_mode():
        return ids, head(x).cpu().numpy()
