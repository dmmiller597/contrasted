"""Alignment metrics for the ContrasTED manuscript figures."""

from __future__ import annotations

import re
from dataclasses import dataclass

_FLOAT = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"


@dataclass
class TMAlignResult:
    len1: int
    len2: int
    lali: int
    rmsd: float
    tm1: float  # normalised by chain 1 (the query)
    tm2: float  # normalised by chain 2 (the reference)
    seqid_ali: float
    aln1: str
    marks: str
    aln2: str


def parse_tmalign(text: str) -> TMAlignResult:
    """Parse default (not -outfmt) TM-align stdout."""
    len1 = int(re.search(r"Length of (?:Chain|Structure)_1:\s+(\d+)", text).group(1))
    len2 = int(re.search(r"Length of (?:Chain|Structure)_2:\s+(\d+)", text).group(1))
    m = re.search(r"Aligned length=\s*(\d+), RMSD=\s*" + _FLOAT + r", Seq_ID=n_identical/n_aligned=\s*" + _FLOAT, text)
    lali, rmsd, seqid = int(m.group(1)), float(m.group(2)), float(m.group(3))
    tms = re.findall(r"TM-score=\s*" + _FLOAT + r" \((?:if )?normalized by length of (?:Chain|Structure)_(\d)", text)
    tm = {int(c): float(v) for v, c in tms}
    lines = text.splitlines()
    idx = next(i for i, line in enumerate(lines) if line.startswith('(":" denotes'))
    aln1, marks, aln2 = lines[idx + 1], lines[idx + 2], lines[idx + 3]
    if len(aln1) != len(aln2):
        raise ValueError("alignment lines differ in length")
    return TMAlignResult(len1, len2, lali, rmsd, tm[1], tm[2], seqid, aln1, marks, aln2)


def aligned_pairs(aln1: str, aln2: str) -> list[tuple[int, int]]:
    """0-based residue index pairs for columns where both sequences have a residue."""
    i = j = 0
    pairs = []
    for a, b in zip(aln1, aln2, strict=True):
        if a != "-" and b != "-":
            pairs.append((i, j))
        if a != "-":
            i += 1
        if b != "-":
            j += 1
    return pairs


def ungapped(aln: str) -> str:
    return aln.replace("-", "")


def subsequence_map(sub: str, full: str) -> list[int] | None:
    """Index in ``full`` of each residue of ``sub`` when ``sub`` is ``full`` with residues deleted.

    TM-align skips residues that Foldseek keeps (e.g. ones lacking backbone atoms), so its sequence for a
    structure can be a subsequence of the Foldseek sequence. The map comes from a global alignment that forbids
    mismatches and gaps in ``full``; None when ``sub`` is not such a subsequence.
    """
    if sub == full:
        return list(range(len(full)))
    if len(sub) > len(full):
        return None
    from Bio import Align

    aligner = Align.PairwiseAligner(mode="global", match_score=1.0, mismatch_score=-1000.0)
    aligner.target_internal_open_gap_score = -1000.0
    aligner.target_internal_extend_gap_score = -1000.0
    aligner.target_end_gap_score = -1000.0
    aligner.query_internal_open_gap_score = -0.5
    aligner.query_internal_extend_gap_score = -0.1
    aligner.query_end_gap_score = 0.0
    try:
        aln = aligner.align(full, sub)[0]
    except (ValueError, IndexError):
        return None
    out = [-1] * len(sub)
    for (f0, f1), (s0, s1) in zip(*aln.aligned, strict=True):
        for k in range(f1 - f0):
            out[s0 + k] = f0 + k
    if any(i < 0 for i in out) or any(full[i] != sub[k] for k, i in enumerate(out)):
        return None
    return out


def state_identity(states1: str, states2: str, pairs: list[tuple[int, int]]) -> tuple[float, int]:
    """Identical states over aligned pairs; (fraction, number of pairs). (nan, 0) without pairs."""
    if not pairs:
        return float("nan"), 0
    same = sum(states1[i] == states2[j] for i, j in pairs)
    return same / len(pairs), len(pairs)


_ALIGNER = None


def aa_identity_over_shorter(first: str, second: str) -> float:
    """Smith-Waterman (BLOSUM62, -11/-1) identities divided by the shorter sequence; 0 with no local alignment."""
    global _ALIGNER
    from Bio import Align
    from Bio.Align import substitution_matrices

    if _ALIGNER is None:
        _ALIGNER = Align.PairwiseAligner(
            mode="local",
            substitution_matrix=substitution_matrices.load("BLOSUM62"),
            open_gap_score=-11.0,
            extend_gap_score=-1.0,
        )
    if not first or not second:
        return float("nan")
    alphabet = set(_ALIGNER.substitution_matrix.alphabet)
    first = "".join(c if c in alphabet else "X" for c in first.upper())
    second = "".join(c if c in alphabet else "X" for c in second.upper())
    alignments = _ALIGNER.align(first, second)
    if len(alignments) == 0:
        return 0.0
    return int(alignments[0].counts().identities) / min(len(first), len(second))
