"""Serve the ContrasTED atlas from the local research checkout."""

import argparse
import gzip
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

if __package__:
    from .build_map import CACHE, ROOT, cosine_index, load_projection
else:
    from build_map import CACHE, ROOT, cosine_index, load_projection

STATIC = Path(__file__).with_name("static")
DATA = ROOT / "data"
ROSTER = DATA / "cath-domain-seqs-S100-v4_4.fasta"
LABELS = DATA / "cath-domain-sf-list-c123-v4_4.txt"
NAMES = ROOT / "reproduce/data/cath-names-v4_4_0.txt"
PDB_DIR = DATA / "structure-data/cath_v4_4_0.dompdb_s100/pdb"
PDB_DIRS = (PDB_DIR, DATA / "structure-data/pdb_combined_s100_s40nr",
            DATA / "structure-data/pdb_combined_s20nr")
DEFAULT_PORT = 18765


def fasta_lengths(path):
    lengths = {}
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            domain = line[1:].split()[0].partition("/")[0].split("|")[-1]
            lengths[domain] = 0
        elif line.strip():
            lengths[domain] += len(line.strip())
    return lengths


def ca_trace(path):
    if path is None:
        return []
    segments = []
    seen = set()
    previous = None
    with path.open() as file:
        for line in file:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  ") or line[12:16].strip() != "CA":
                continue
            residue = line[21:27]
            if residue in seen or line[16] not in " A1":
                continue
            try:
                point = [float(line[i:i + 8]) for i in (30, 38, 46)]
            except ValueError:
                continue
            seen.add(residue)
            if previous is None or residue[0] != previous[0][0] or sum(
                (a - b) ** 2 for a, b in zip(point, previous[1])
            ) > 5 ** 2:
                segments.append([])
            segments[-1].append(point)
            previous = residue, point
    return segments


class Atlas:
    def __init__(self, path, pdb_dirs):
        ids, vectors = load_projection()
        self.index, self.bank = cosine_index(vectors)
        self.ids = ids
        self.rows = {domain: i for i, domain in enumerate(ids)}
        self.structures = {}
        for pdb_dir in pdb_dirs:
            if not pdb_dir.is_dir():
                continue
            for path_entry in pdb_dir.iterdir():
                if path_entry.suffix == ".pdb" and path_entry.stem in self.rows:
                    self.structures.setdefault(path_entry.stem, path_entry)

        with np.load(path, allow_pickle=False) as cache:
            if cache["ids"].tolist() != ids:
                raise ValueError("Cached domain IDs differ from the production embedding")
            xy = cache["xy"].astype(np.float64)
        if xy.shape != (len(ids), 2) or not np.isfinite(xy).all():
            raise ValueError("Invalid cached map coordinates")

        # Square world bounds, with Y increasing downwards in the browser.
        lower, upper = xy.min(axis=0), xy.max(axis=0)
        span = (upper - lower).max()
        if span <= 0:
            raise ValueError("Map coordinates are degenerate")
        xy = 0.5 + (xy - (lower + upper) / 2) / (span * 1.04)
        xy[:, 1] = 1 - xy[:, 1]

        roster = fasta_lengths(ROSTER)
        labels = dict(line.split()[:2] for line in LABELS.read_text().splitlines()
                      if line.strip() and not line.startswith("#"))
        classes = {domain: length for domain, length in roster.items() if domain in labels}
        missing = set(ids).difference(classes)
        if missing:
            raise ValueError(f"Projected domains missing FASTA records or labels: {sorted(missing)[:5]}")
        names = {}
        if NAMES.is_file():
            for line in NAMES.read_text().splitlines():
                fields = line.split(maxsplit=2)
                if len(fields) == 3 and re.fullmatch(r"[1-9]\d*(?:\.\d+){0,3}", fields[0]):
                    names[fields[0]] = fields[2].lstrip(":").strip()
        codes = sorted({labels[domain] for domain in ids},
                       key=lambda code: tuple(map(int, code.split("."))))
        code_index = {code: i for i, code in enumerate(codes)}
        self.codes = [labels[domain] for domain in ids]

        payload = {
            "release": "CATH v4.4",
            "count": len(ids),
            "rosterCount": len(roster),
            "classRosterCount": len(classes),
            "rosterCovered": sum(domain in roster for domain in ids),
            "classRosterCovered": sum(domain in classes for domain in ids),
            "dims": vectors.shape[1],
            "codes": codes,
            "names": names,
            "domains": [
                [domain, round(float(x), 6), round(float(y), 6),
                 code_index[code], classes.get(domain, roster.get(domain))]
                for domain, (x, y), code in zip(ids, xy, self.codes)
            ],
        }
        self.payload = self.json(payload)
        self.compressed = gzip.compress(self.payload, compresslevel=5)

    @staticmethod
    def json(obj):
        return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()

    def domain(self, domain):
        i = self.rows[domain]
        scores, rows = self.index.search(self.bank[i:i + 1], 13)
        neighbors = [
            [self.ids[row], round(float(np.clip(score, -1, 1)), 6)]
            for score, row in zip(scores[0], rows[0])
            if row >= 0 and row != i
        ][:12]
        structure = self.structures.get(domain)
        return self.json({"neighbors": neighbors, "trace": ca_trace(structure)})


class Handler(BaseHTTPRequestHandler):
    atlas: Atlas

    def send_asset(self, body, content_type, encoding=None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        if encoding:
            self.send_header("Content-Encoding", encoding)
            self.send_header("Vary", "Accept-Encoding")
        self.end_headers()
        if self.command == "GET":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/api/atlas":
            accepts_gzip = "gzip" in self.headers.get("Accept-Encoding", "")
            body = self.atlas.compressed if accepts_gzip else self.atlas.payload
            self.send_asset(body, "application/json", "gzip" if accepts_gzip else None)
        elif path.startswith("/api/domain/"):
            domain = path.removeprefix("/api/domain/")
            if domain not in self.atlas.rows:
                self.send_error(404, "Domain unavailable")
                return
            self.send_asset(self.atlas.domain(domain), "application/json")
        else:
            filename = "index.html" if path == "/" else path.removeprefix("/")
            asset = STATIC / filename
            if asset.parent != STATIC or not asset.is_file():
                self.send_error(404)
                return
            content_type = mimetypes.guess_type(asset)[0] or "application/octet-stream"
            self.send_asset(asset.read_bytes(), content_type)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--atlas", type=Path, default=CACHE)
    parser.add_argument("--pdb-dir", action="append", type=Path, help="Use this PDB directory. Repeat for fallbacks.")
    args = parser.parse_args()
    if not args.atlas.is_file():
        parser.error("Map cache missing. Run browser/build_map.py first.")
    Handler.atlas = Atlas(args.atlas, args.pdb_dir or PDB_DIRS)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"ContrasTED browser at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
