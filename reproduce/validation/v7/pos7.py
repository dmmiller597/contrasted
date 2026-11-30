"""Residue bookkeeping shared by E1b, E5 and E9: protein <-> domain positions and alignment-column pairs."""
import re


def parse_chopping(ch):
    """'11-41_290-389' -> [(11, 41), (290, 389)] (1-based inclusive, protein coordinates)."""
    segs = []
    for s in str(ch).split("_"):
        a, _, b = s.partition("-")
        if a.isdigit() and b.isdigit():
            segs.append((int(a), int(b)))
    return segs


def prot_to_dom(segs, pos):
    """Protein residue number -> 0-based index within the domain sequence (segments concatenated in order), or None."""
    off = 0
    for a, b in segs:
        if a <= pos <= b:
            return off + pos - a
        off += b - a + 1
    return None


def dom_len(segs):
    return sum(b - a + 1 for a, b in segs)


def aligned_pairs(qstart, qaln, tstart, taln):
    """Foldseek qaln/taln (1-based starts) -> list of (query index, target index), 0-based, over match columns."""
    qi, ti = qstart - 1, tstart - 1
    out = []
    for qc, tc in zip(qaln, taln, strict=True):
        if qc != "-" and tc != "-":
            out.append((qi, ti))
        if qc != "-":
            qi += 1
        if tc != "-":
            ti += 1
    return out


VAR = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")


def parse_humsavar(path):
    """-> rows (gene, acc, protein position, category in {LP/P, LB/B, US}) for missense variants."""
    rows, started = [], False
    for line in open(path):
        if line.startswith("_____"):
            started = True
            continue
        if not started or not line.strip():
            continue
        f = line.split()
        if len(f) < 6:
            continue
        m = VAR.match(f[3])
        if m and f[4] in ("LP/P", "LB/B", "US"):
            rows.append((f[0], f[1], int(m.group(2)), f[4]))
    return rows
