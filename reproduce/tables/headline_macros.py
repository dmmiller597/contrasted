#!/usr/bin/env python
"""Generate ``revision_stats.tex`` -- the manuscript's headline number macros.

Every number the main text and supplement quote through a macro is derived here
from an authoritative result file, so no headline figure is ever hand-typed.
This replaces the long-stale ``generate_manuscript_stats.py``, which emitted a
different (novel-superfamily-era) macro set and would have clobbered the live
file.

Scope: the 47 macros the two live documents actually reference. The file this
supersedes defined 185; the 138 unused definitions are dropped. If one is ever
re-referenced, LaTeX fails loudly with ``Undefined control sequence`` rather
than silently using a stale value.

Usage::

    python analysis/tables/headline_macros.py --check      # compare, write nothing
    python analysis/tables/headline_macros.py --output PATH

``--check`` compares macro *values* against the file on disk and ignores extra
definitions there, which is what matters: the generator must agree with what the
manuscript currently compiles.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "_contrasted-manuscript/resources/generated/revision_stats.tex"

SOURCES = {
    "operating_points": "outputs/cath_s20/figure3_operating_points"
    "/operating_points.json",
    "audit": "outputs/cath_s20/table1"
    "/complete_store_checkpoint_audit.json",
    "h50_gate": "outputs/cath_s20/h50/ood/gate99_centroid/summary.json",
    "ted_gold": "outputs/cath_s20/ted_deploy/gold_nr_s20/summary.json",
    "ted_deploy": "outputs/cath_s20/ted_deploy/summary.json",
    "ted_composition": "outputs/cath_s20/ted_deploy/composition"
    "/per_h_counts.tsv",
    "pair_stats": "outputs/cath_s20/embedding_quality"
    "/figure2_statistics.json",
    "geometry": "outputs/cath_s20/embedding_quality"
    "/superfamily_geometry.json",
}

# The S40 99%-point-precision calibration ran on scratch; only the deploy summary
# and a threshold-only provenance file came back, so these four have no local
# source. They are carried forward verbatim from the existing file rather than
# hard-coded here, and the audit reports them as unsourced. To retire this block,
# copy back bakeoff_2x2.json + selection.json from the run directory, or re-run
#   analysis/pipelines/preprint_ted_th_bakeoff.py --splits S40 \
#     --selection-metric centroid --target-precision 0.99 --precision-bound point
UNSOURCED = (
    "TedCurrentTestPrecision",
    "TedCurrentTestCoverage",
    "TedCurrentTestCILo",
    "TedCurrentTestCIHi",
)


# --- formatting -----------------------------------------------------------
# Two thousands separators are in use in the live file: LaTeX-escaped `{,}` for
# counts that sit in maths-adjacent prose, plain `,` elsewhere. Both are
# reproduced exactly rather than normalised, so `--check` stays meaningful.


def _tex_thousands(n: float) -> str:
    return f"{round(n):,}".replace(",", "{,}")


def _plain_thousands(n: float) -> str:
    return f"{round(n):,}"


def _pct(x: float, dp: int = 1) -> str:
    return f"{100 * x:.{dp}f}\\%"


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval, as percentages.

    Implemented against the incomplete beta function so the generator does not
    pull in SciPy for four numbers.
    """
    if n == 0:
        return (0.0, 100.0)
    lo = 0.0 if k == 0 else _beta_ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else _beta_ppf(1 - alpha / 2, k + 1, n - k)
    return (100 * lo, 100 * hi)


def _beta_ppf(p: float, a: float, b: float) -> float:
    """Inverse regularised incomplete beta by bisection (ample precision here)."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b) via its continued fraction."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x)
    f, c, d = 1.0, 1.0, 0.0
    for i in range(300):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        d = 1e-30 if abs(d) < 1e-30 else d
        d = 1 / d
        c = 1.0 + num / c
        c = 1e-30 if abs(c) < 1e-30 else c
        f *= c * d
        if abs(1 - c * d) < 1e-12:
            break
    return front * (f - 1)


# --- macro construction ---------------------------------------------------


def _composition_from_tsv(path: Path) -> dict:
    """Accepted TED T→H assignment counts keyed by predicted superfamily."""
    counts: list[int] = []
    with path.open() as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if "n" not in header:
            raise SystemExit(f"{path}: expected an n column, got {header}")
        idx = header.index("n")
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > idx:
                counts.append(int(parts[idx]))
    if not counts:
        raise SystemExit(f"{path}: no superfamily rows")
    total = sum(counts)
    top10 = sum(sorted(counts, reverse=True)[:10])
    return {
        "n_predicted_h": len(counts),
        "n_accepted": total,
        "top_h_share": {"10": top10 / total},
        "n_h_ge_1000": sum(1 for n in counts if n >= 1000),
    }


def load_sources(root: Path = ROOT) -> dict[str, dict]:
    out = {}
    for name, rel in SOURCES.items():
        path = root / rel
        if not path.exists():
            raise SystemExit(f"missing source for {name}: {path}")
        if path.suffix == ".tsv":
            out[name] = _composition_from_tsv(path)
        else:
            out[name] = json.loads(path.read_text())
    return out


def build_macros(src: dict[str, dict]) -> dict[str, tuple[str, str]]:
    """Return ``{macro: (value, section)}`` for the 47 live macros."""
    macros: dict[str, tuple[str, str]] = {}

    def add(section: str, **kv: str) -> None:
        for name, value in kv.items():
            macros[name] = (value, section)

    # Figure 2 selective prediction -- S20 seed-40 centroid, validation-locked.
    op = next(r for r in src["operating_points"] if r["method"] == "contrasted")
    test = op["test"]
    lo, hi = clopper_pearson(test["correct"], test["accepted"])
    add(
        "Selective prediction (S20 seed-40 centroid, validation-locked gate)."
        "\n% Source: outputs/cath_s20/figure3_operating_points"
        "/operating_points.json"
        "\n% CIs are Clopper-Pearson over (correct, accepted); counts only in file.",
        LockedCoverage=_pct(test["coverage"]),
        LockedPrecision=_pct(test["precision"]),
        LockedCILo=f"{lo:.1f}",
        LockedCIHi=f"{hi:.1f}",
    )

    # Headline accuracies: three-seed means over the complete-store retrain.
    ts = src["audit"]["three_seed_summary"]
    if "S20" not in ts:
        raise SystemExit("audit three_seed_summary is missing S20")
    n_test = src["audit"].get("n_queries")
    if n_test is None:
        sizes = {
            r["n_test"]
            for r in src["audit"].get("results", [])
            if r.get("split") == "S20"
        }
        if len(sizes) != 1:
            raise SystemExit(f"S20: inconsistent n_test across audit runs: {sizes}")
        n_test = sizes.pop()
    add(
        "Headline H-level accuracy (full test roster; ContrasTED-AA||3Di;"
        "\n% CATH lookup; mean of seeds 40-42)."
        "\n% Source: outputs/cath_s20/table1"
        "/complete_store_checkpoint_audit.json",
        HeadlineHSTwenty=_pct(ts["S20"]["centroid"]["H"]["mean"]),
        HeadlineNNSTwenty=_pct(ts["S20"]["1nn"]["H"]["mean"]),
        TestNSTwenty=str(n_test),
    )

    # TED T->H deployment at the production S20 threshold.
    dep = src["ted_deploy"]
    comp = src["ted_composition"]
    add(
        "TED T->H threshold selection and assignment, full CATH+TED S20"
        "\n% production checkpoint (seed 40)."
        "\n% Source: outputs/cath_s20/ted_deploy/summary.json",
        TedCurrentThresh=f"{dep['distance_cutoff']:.5f}",
        TedThitN=_plain_thousands(dep["n_queries"]),
        TedAssignedN=_plain_thousands(dep["n_accepted"]),
        TedAssignedPct=_pct(dep["coverage"], 2),
        TedTAgree=_pct(dep["t_agreement_among_accepted"], 2),
        TedTConsistentN=_plain_thousands(dep["n_t_consistent_accepted"]),
        TedPredictedHN=_plain_thousands(comp["n_predicted_h"]),
    )

    # Controlled absent-superfamily analysis.
    gate = src["h50_gate"]
    known, absent = gate["known_s40_test"], gate["absent_h50_all"]
    gold_block = src["ted_gold"]
    gold = gold_block.get("ted_gold_nr_s20") or gold_block.get("ted_gold_nr_s40")
    if gold is None:
        raise SystemExit("ted_gold summary is missing ted_gold_nr_s20/s40")
    add(
        "Controlled absent-superfamily analysis: CATH+TED H50 S20, seed 40."
        "\n% Source: outputs/cath_s20/h50/ood/gate99_centroid"
        "/summary.json"
        "\n%         outputs/cath_s20/ted_deploy/gold_nr_s20"
        "/summary.json",
        HfiftyThresh=f"{gate['calibration_rule']['threshold']:.5f}",
        HfiftyTestN=str(known["n"]),
        HfiftyTestAccepted=str(known["accepted"]),
        HfiftyTestPrecision=_pct(known["correct_accepted"] / known["accepted"], 2),
        HfiftyTestCILo=f"{100 * known['precision_ci95_lower']:.2f}",
        HfiftyTestCIHi=f"{100 * known['precision_ci95_upper']:.2f}",
        TedGoldN=str(gold["n"]),
        TedGoldAccepted=str(gold["accepted"]),
        TedGoldPrecision=_pct(gold["correct_accepted"] / gold["accepted"], 2),
        TedGoldCILo=f"{100 * gold['precision_ci95_lower']:.2f}",
        TedGoldCIHi=f"{100 * gold['precision_ci95_upper']:.2f}",
        HfiftyAbsentN=_plain_thousands(absent["n"]),
        HfiftyRejectedN=_plain_thousands(absent["n"] - absent["false_accepts"]),
        HfiftyRejectPct=_pct(absent["domain_reject_rate"], 2),
    )

    # Structure-similarity correlation over the topology-blocked pair sample.
    ps = src["pair_stats"]
    corr, diff = ps["correlations"], ps["paired_difference"]
    stratum = ps["sequence_identity"]["tm_correlation_within_identity_strata"][
        "below_20_percent_identity"
    ]
    add(
        "Topology-block paired bootstrap over all three pair classes."
        "\n% Source: outputs/cath_s20/embedding_quality"
        "/figure2_statistics.json",
        PairNPairs=_tex_thousands(ps["n_pairs"]),
        PairNTopologies=str(ps["n_topologies"]),
        RhoFrozen=f"{corr['frozen']['spearman']:.2f}",
        RhoTrained=f"{corr['trained']['spearman']:.2f}",
        RhoDelta=f"{diff['delta_spearman']:.3f}",
        RhoDeltaCILo=f"{diff['delta_ci95'][0]:.3f}",
        RhoDeltaCIHi=f"{diff['delta_ci95'][1]:.3f}",
        SeqIdStratumN=_tex_thousands(stratum["n_pairs"]),
        SeqIdStratumRhoTrained=f"{stratum['spearman_trained']:.2f}",
    )

    # Superfamily centroid geometry and accepted-assignment composition.
    add(
        "Superfamily centroid geometry and TED assignment composition."
        "\n% Source: outputs/cath_s20/embedding_quality"
        "/superfamily_geometry.json"
        "\n%         outputs/cath_s20/ted_deploy/composition"
        "/per_h_counts.tsv",
        GeomNSuperfamilies=_tex_thousands(src["geometry"]["n_superfamilies"]),
        TedAssignTopTen=_pct(comp["top_h_share"]["10"]),
        TedAssignHgeThousand=str(comp["n_h_ge_1000"]),
    )
    return macros


def parse_macros(text: str) -> dict[str, str]:
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", text))


def render(
    macros: dict[str, tuple[str, str]],
    carried: dict[str, str],
    extras: dict[str, str] | None = None,
) -> str:
    lines = [
        "% Generated by analysis/tables/headline_macros.py -- do not edit by hand.",
        "% Encoder: CATH+TED S20 CCL; Table 1 lookup = CATH train only.",
        "% Sourced macros are regenerated; other live definitions are preserved.",
    ]
    seen: set[str] = set()
    for name, (value, section) in macros.items():
        if section not in seen:
            seen.add(section)
            lines.append("")
            lines.append(f"% {section}")
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    if carried:
        lines.append("")
        lines.append(
            "% UNSOURCED -- carried forward from the previous file; no local result"
        )
        lines.append(
            "% file records these. See UNSOURCED in analysis/tables/headline_macros.py"
        )
        lines.append("% for the two ways to retire this block.")
        for name in UNSOURCED:
            lines.append(f"\\newcommand{{\\{name}}}{{{carried[name]}}}")
    if extras:
        lines.append("")
        lines.append("% Preserved live macros not in the sourced generator set.")
        for name, value in extras.items():
            lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare generated macro values against --output; write nothing.",
    )
    args = parser.parse_args()

    macros = build_macros(load_sources(args.root))
    existing = parse_macros(args.output.read_text()) if args.output.exists() else {}

    missing = [n for n in UNSOURCED if n not in existing]
    if missing:
        raise SystemExit(f"unsourced macros absent from {args.output}: {missing}")
    carried = {n: existing[n] for n in UNSOURCED if n not in macros}
    extras = {
        n: v
        for n, v in existing.items()
        if n not in macros and n not in carried
    }

    if args.check:
        drift = [
            (n, existing.get(n), v)
            for n, (v, _) in macros.items()
            if existing.get(n) != v
        ]
        for name, was, now in drift:
            print(f"DRIFT {name}: on disk {was!r} != generated {now!r}")
        total = len(macros) + len(carried)
        if drift:
            raise SystemExit(f"{len(drift)}/{total} macros drifted from their sources")
        print(
            f"OK all {len(macros)} sourced macros match; "
            f"{len(carried)} carried forward; {len(extras)} preserved"
        )
        return

    args.output.write_text(render(macros, carried, extras))
    print(
        f"wrote {args.output}: {len(macros)} sourced + {len(carried)} carried"
        f" + {len(extras)} preserved"
    )


if __name__ == "__main__":
    main()
