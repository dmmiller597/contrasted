"""Residue names. Dependency-free, so PyMOL render scripts and plotting scripts can both import it."""

ONE_LETTER = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV",
))


def one_letter(resn: str, unknown: str = "X") -> str:
    """One-letter code for a three-letter residue name (case-insensitive); ``unknown`` otherwise."""
    return ONE_LETTER.get(resn.upper(), unknown)
