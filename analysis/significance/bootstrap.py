#!/usr/bin/env python3
"""Paired bootstrap significance test for NEST-Bench system comparisons.

Reads canonical per-sample scores (``scores/{system_id}.jsonl``), collapses the
per-generation scores to one value per sample, and attaches a 95% percentile
confidence interval and a two-sided p-value to every metric difference declared
in ``comparisons.yaml``.

The published system means are re-derived from the per-sample scores and checked
against ``fixtures/expected_means.yaml`` (the reproduction gate): if a recomputed
mean disagrees with the published value by more than the tolerance the run
aborts, because a mismatch means the score dump is not the published run.

Only test-set sampling variance is accounted for; training-seed variance is out
of scope. Throughput (tok/s, req/s) is a single system-level measurement with no
per-sample decomposition and is not tested here.

Usage (paths default to analysis/scores and analysis/out):
    python analysis/significance/bootstrap.py [--B 10000] [--seed 42] \
        [--also-permutation]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Canonical metric name -> per-sample score column in scores/{system}.jsonl.
METRIC_TO_COLUMN: dict[str, str] = {
    "pr": "parse_ok",
    "sv": "schema_ok",
    "tsf": "tsf",
    "kvf": "kvf",
    "f1_in": "f1_in",
    "f1_out": "f1_out",
}

# Reproduction-gate tolerance: only rounding error is allowed.
REPRO_TOLERANCE = 1e-3

# CSV column order for the results table; p_perm is appended when present.
_CSV_COLUMNS = [
    "family",
    "metric",
    "system_a",
    "system_b",
    "mean_a",
    "mean_b",
    "delta_pts",
    "ci_lo_pts",
    "ci_hi_pts",
    "p_value",
    "n_le0",
    "n_ge0",
    "p_bonf",
    "m_family",
    "contains_zero",
    "note",
]

_PACKAGE_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _PACKAGE_DIR.parent


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


class SystemScores:
    """Per-sample scores for one system, collapsed over generations.

    ``vectors[metric]`` is a float array aligned to the shared ``sample_ids``
    order (the original test split for the paper); entries are the mean over that
    sample's generations.
    ``gen_means[metric]`` holds the per-generation overall means (used for the
    API decoding-variance appendix).
    """

    def __init__(
        self,
        system_id: str,
        sample_ids: list[str],
        vectors: dict[str, np.ndarray],
        n_gen: int,
        gen_means: dict[str, list[float]],
        sha256: str,
    ) -> None:
        self.system_id = system_id
        self.sample_ids = sample_ids
        self.vectors = vectors
        self.n_gen = n_gen
        self.gen_means = gen_means
        self.sha256 = sha256

    def has(self, metric: str) -> bool:
        return metric in self.vectors


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_one_system(
    path: Path,
    reference_order_sha256: str | None = None,
) -> tuple[str, dict[str, dict[int, dict[str, float]]], str]:
    """Read one scores jsonl into ``{sample_id: {gen_id: {metric: value}}}``."""
    system_id = path.stem
    by_sample: dict[str, dict[int, dict[str, float]]] = {}
    positions: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = row["sample_id"]
            if reference_order_sha256 is not None:
                pos = row.get("reference_index")
                if type(pos) is not int or positions.setdefault(sample_id, pos) != pos:
                    raise ValueError(
                        f"{path}:{line_no}: missing or inconsistent reference_index. "
                        "Regenerate scores with --reference."
                    )
            gen_id = row["gen_id"]
            if type(gen_id) is not int:
                raise ValueError(f"{path}:{line_no}: invalid gen_id")
            gens = by_sample.setdefault(sample_id, {})
            if gen_id in gens:
                raise ValueError(
                    f"{path}:{line_no}: duplicate (sample_id={sample_id}, "
                    f"gen_id={gen_id})"
                )
            metrics: dict[str, float] = {}
            for metric, column in METRIC_TO_COLUMN.items():
                if column in row and row[column] is not None:
                    value = float(row[column])
                    if not 0.0 <= value <= 1.0:
                        raise ValueError(
                            f"{path}:{line_no}: {column}={value} outside [0, 1]"
                        )
                    if metric in ("pr", "sv") and value not in (0, 1):
                        raise ValueError(f"{path}:{line_no}: expected binary {column}")
                    metrics[metric] = value
            gens[gen_id] = metrics
    if reference_order_sha256 is not None:
        # Sampling indices refer to the original test split, independent of file order.
        if set(positions.values()) != set(range(len(by_sample))):
            raise ValueError(f"{path}: reference indices must cover each section once")
        ids = sorted(by_sample, key=positions.__getitem__)
        digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        if digest != reference_order_sha256:
            raise ValueError(
                f"{path}: reference order differs from the published split"
            )
    else:
        ids = sorted(by_sample)
    return system_id, {sid: by_sample[sid] for sid in ids}, _sha256(path)


def load_scores(
    scores_dir: Path,
    n_expected: int,
    *,
    generations: dict[str, int] | None = None,
    reference_order_sha256: str | None = None,
) -> dict[str, SystemScores]:
    """Validate the run list, section order and generation counts before resampling."""
    paths = sorted(scores_dir.glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"[error] no scores/*.jsonl under {scores_dir}")
    if generations is not None:
        found = {p.stem for p in paths}
        missing = generations.keys() - found
        extra = found - generations.keys()
        if missing or extra:
            raise SystemExit(
                f"[error] unexpected system set: missing={sorted(missing)}, extra={sorted(extra)}"
            )

    reference_ids: list[str] | None = None
    systems: dict[str, SystemScores] = {}
    for path in paths:
        name, by_sample, sha = _load_one_system(path, reference_order_sha256)
        ids = list(by_sample)
        if reference_ids is None:
            if len(ids) != n_expected:
                raise SystemExit(
                    f"[error] {name}: |sample_id| = {len(ids)} != n_expected {n_expected}"
                )
            reference_ids = ids
        elif ids != reference_ids:
            raise SystemExit(f"[error] sample_id set mismatch: {name}")
        scores = _collapse_generations(name, ids, by_sample, sha)
        if generations is not None:
            expected = generations[name]
            if scores.n_gen != expected:
                raise SystemExit(
                    f"[error] {name}: expected {expected} generations per section, got {scores.n_gen}"
                )
            # Catch a copied run supplied under a different filename, even after scoring.
            for a, b in itertools.combinations(range(expected), 2):
                if all(row[a] == row[b] for row in by_sample.values()):
                    raise SystemExit(
                        f"[error] {name}: identical scores for runs {a} and {b} across all sections"
                    )
        systems[name] = scores
    return systems


def _collapse_generations(
    system_id: str,
    sample_ids: list[str],
    by_sample: dict[str, dict[int, dict[str, float]]],
    sha: str,
) -> SystemScores:
    """Collapse per-generation scores to one value per sample."""
    # Every sample of a multi-generation system must carry the same gen set.
    gen_sets = {frozenset(gens) for gens in by_sample.values()}
    if len(gen_sets) != 1:
        raise SystemExit(
            f"[error] {system_id}: inconsistent gen_id sets across samples "
            f"(no auto-imputation): {sorted(map(sorted, gen_sets))}"
        )
    gen_ids = sorted(next(iter(gen_sets)))
    n_gen = len(gen_ids)
    if gen_ids != list(range(n_gen)):
        raise SystemExit(
            f"[error] {system_id}: gen_ids {gen_ids} are not a contiguous 0..k range"
        )

    # Each metric must cover the same sections and generations for paired comparisons.
    total = len(sample_ids) * n_gen
    counts = {m: 0 for m in METRIC_TO_COLUMN}
    for sid in sample_ids:
        for g in gen_ids:
            for m in by_sample[sid][g]:
                counts[m] += 1
    metrics: list[str] = []
    for m in METRIC_TO_COLUMN:
        if counts[m] == 0:
            continue
        if counts[m] != total:
            raise SystemExit(
                f"[error] {system_id}: metric '{m}' present for {counts[m]}/{total} "
                f"(sample, gen) rows — refusing to average a partially-null column."
            )
        metrics.append(m)

    vectors: dict[str, np.ndarray] = {}
    gen_means: dict[str, list[float]] = {}
    for metric in metrics:
        per_sample = np.empty(len(sample_ids), dtype=np.float64)
        per_gen_overall: list[float] = []
        # Per-sample mean over generations.
        for i, sid in enumerate(sample_ids):
            gens = by_sample[sid]
            per_sample[i] = float(np.mean([gens[g][metric] for g in gen_ids]))
        # Per-generation overall mean (report-by-generation is equal by linearity).
        for g in gen_ids:
            per_gen_overall.append(
                float(np.mean([by_sample[sid][g][metric] for sid in sample_ids]))
            )
        vectors[metric] = per_sample
        gen_means[metric] = per_gen_overall
    return SystemScores(system_id, sample_ids, vectors, n_gen, gen_means, sha)


# ---------------------------------------------------------------------------
# Bootstrap core
# ---------------------------------------------------------------------------


def paired_bootstrap(
    s_a: np.ndarray, s_b: np.ndarray, idx: np.ndarray
) -> tuple[float, tuple[float, float], float, int, int]:
    """Paired percentile bootstrap of ``mean(s_a) - mean(s_b)``.

    ``s_a``/``s_b`` are per-sample scores in the same sample order; ``idx`` is a
    shared ``(B, N)`` resampling-index matrix. Returns
    ``(delta, (ci_lo, ci_hi), p_value, n_le0, n_ge0)`` where the p-value uses
    add-one smoothing to avoid an exact zero.
    """
    diffs = (s_a[idx] - s_b[idx]).mean(axis=1)  # (B,)
    delta = float(s_a.mean() - s_b.mean())
    ci_lo, ci_hi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
    b = len(diffs)
    n_le0 = int((diffs <= 0).sum())
    n_ge0 = int((diffs >= 0).sum())
    p = 2.0 * min((1 + n_le0) / (b + 1), (1 + n_ge0) / (b + 1))
    return delta, (ci_lo, ci_hi), min(p, 1.0), n_le0, n_ge0


def sign_flip_permutation(s_a: np.ndarray, s_b: np.ndarray, signs: np.ndarray) -> float:
    """Sign-flip permutation p-value cross-check.

    ``signs`` is a shared ``(B, N)`` matrix of +-1. Returns the two-sided p-value
    for the paired differences under the sign-symmetry null.
    """
    d = s_a - s_b
    mean_obs = float(d.mean())
    perm_means = (signs * d).mean(axis=1)  # (B,)
    b = len(perm_means)
    hits = int((np.abs(perm_means) >= abs(mean_obs)).sum())
    return (1 + hits) / (b + 1)


# ---------------------------------------------------------------------------
# Reproduction gate
# ---------------------------------------------------------------------------


def reproduction_gate(
    systems: dict[str, SystemScores],
    expected: dict[str, dict[str, float]],
    tolerance: float = REPRO_TOLERANCE,
) -> tuple[bool, list[str]]:
    """Compare recomputed per-system means to the published table.

    Returns ``(ok, report_lines)``. Fail-closed: an expected value whose system
    is not loaded, or whose metric is absent from the dump, is a FAIL — never a
    silent skip.
    """
    lines: list[str] = []
    ok = True
    for system_id in sorted(expected):
        sysc = systems.get(system_id)
        for metric in METRIC_TO_COLUMN:
            exp = expected[system_id].get(metric)
            if exp is None:
                continue
            if sysc is None:
                lines.append(
                    f"  [FAIL] {system_id:<18} {metric:<7} "
                    f"expected={exp:.4f} — system not loaded"
                )
                ok = False
                continue
            if not sysc.has(metric):
                lines.append(
                    f"  [FAIL] {system_id:<18} {metric:<7} "
                    f"expected={exp:.4f} — metric missing from dump"
                )
                ok = False
                continue
            got = float(sysc.vectors[metric].mean())
            diff = abs(got - exp)
            flag = "OK " if diff <= tolerance else "FAIL"
            if diff > tolerance:
                ok = False
            lines.append(
                f"  [{flag}] {system_id:<18} {metric:<7} "
                f"expected={exp:.4f} got={got:.4f} |Δ|={diff:.4f}"
            )
    return ok, lines


# ---------------------------------------------------------------------------
# Comparison expansion
# ---------------------------------------------------------------------------


def expand_comparisons(config: dict) -> list[dict]:
    """Flatten ``comparisons.yaml`` into a list of comparison rows.

    Each row is ``{family, metric, system_a, system_b, note}``; ``note`` is
    populated from a family's ``highlights`` when a pair matches.
    """
    rows: list[dict] = []
    for family, spec in config.get("families", {}).items():
        metrics: list[str] = spec["metrics"]
        pairs = spec.get("pairs")
        if pairs == "all_pairs":
            systems = spec["systems"]
            pair_list = [
                {"a": a, "b": b} for a, b in itertools.combinations(systems, 2)
            ]
        else:
            pair_list = list(pairs)
        notes = _highlight_notes(spec.get("highlights", []))
        for metric in metrics:
            for pair in pair_list:
                a, b = pair["a"], pair["b"]
                rows.append(
                    {
                        "family": family,
                        "metric": metric,
                        "system_a": a,
                        "system_b": b,
                        "note": pair.get("note", notes.get((a, b), "")),
                    }
                )
    return rows


def _highlight_notes(highlights: list[dict]) -> dict[tuple[str, str], str]:
    """Map an explicit ``{a, b}`` highlight to its note (pairwise only)."""
    notes: dict[tuple[str, str], str] = {}
    for item in highlights:
        if "a" in item and "b" in item:
            notes[(item["a"], item["b"])] = item.get("note", "")
    return notes


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def run(
    systems: dict[str, SystemScores],
    config: dict,
    idx: np.ndarray,
    signs: np.ndarray | None,
) -> list[dict]:
    """Compute every comparison and return the results rows."""
    rows = expand_comparisons(config)
    family_counts: dict[str, int] = {}
    for row in rows:
        family_counts[row["family"]] = family_counts.get(row["family"], 0) + 1

    results: list[dict] = []
    for row in rows:
        family, metric = row["family"], row["metric"]
        a, b = row["system_a"], row["system_b"]
        sys_a, sys_b = systems.get(a), systems.get(b)
        # Skipping a comparison would change the Bonferroni family size.
        if sys_a is None or sys_b is None:
            missing = ", ".join(s for s in (a, b) if systems.get(s) is None)
            raise SystemExit(
                f"[error] {family}/{metric} {a} vs {b}: system(s) not loaded: {missing}"
            )
        if not sys_a.has(metric) or not sys_b.has(metric):
            raise SystemExit(
                f"[error] {family}/{metric} {a} vs {b}: metric '{metric}' absent "
                "from one dump"
            )

        s_a, s_b = sys_a.vectors[metric], sys_b.vectors[metric]
        delta, (ci_lo, ci_hi), p, n_le0, n_ge0 = paired_bootstrap(s_a, s_b, idx)
        m = family_counts[family]
        result = {
            "family": family,
            "metric": metric,
            "system_a": a,
            "system_b": b,
            "mean_a": float(s_a.mean()),
            "mean_b": float(s_b.mean()),
            "delta_pts": delta * 100.0,
            "ci_lo_pts": ci_lo * 100.0,
            "ci_hi_pts": ci_hi * 100.0,
            "p_value": p,
            "n_le0": n_le0,
            "n_ge0": n_ge0,
            "p_bonf": min(1.0, p * m),
            "m_family": m,
            "contains_zero": bool(ci_lo <= 0.0 <= ci_hi),
            "note": row["note"],
        }
        if signs is not None:
            result["p_perm"] = sign_flip_permutation(s_a, s_b, signs)
        results.append(result)

    return results


def write_results_csv(results: list[dict], path: Path) -> None:
    """Write the comparison rows as CSV (p_perm column only when present)."""
    fieldnames = list(_CSV_COLUMNS)
    if results and "p_perm" in results[0]:
        fieldnames.append("p_perm")
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _fmt_p(p: float) -> str:
    """B=10,000 resolves ~2e-4; below 1e-3 report a bound."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _fmt_signed(x: float) -> str:
    return f"{x:+.1f}"


def build_report(
    results: list[dict],
    systems: dict[str, SystemScores],
    config: dict,
    meta: dict[str, Any],
    repro_lines: list[str],
) -> str:
    """Render the paste-ready markdown report."""
    out: list[str] = []
    out.append("# Paired Bootstrap Significance Report")
    out.append("")
    out.append(
        "> This test accounts for **test-set sampling variance only**. "
        "Training-seed variance is out of scope."
    )
    out.append("")
    if description := config.get("report_description"):
        out.extend([description.strip(), ""])
    out.extend(
        [
            "Intervals are unadjusted 95% paired bootstrap intervals. "
            "All reported p-values use Bonferroni correction within the indicated "
            "family. The CSV also includes the unadjusted p-values.",
            "",
        ]
    )
    out.append("## Reproducibility")
    out.append("")
    out.append(f"- seed: `{meta['seed']}`  |  B: `{meta['B']}`  |  N: `{meta['N']}`")
    out.append(f"- run at: `{meta['timestamp']}`  |  git: `{meta['git_commit']}`")
    out.append(f"- permutation cross-check: `{meta['permutation']}`")
    out.append("- input SHA-256:")
    for system_id in sorted(systems):
        out.append(f"    - `{system_id}`: `{systems[system_id].sha256[:16]}…`")
    out.append("")
    out.append("### Reproduction gate (recomputed vs published means)")
    out.append("")
    out.append(f"- status: **{meta['repro_status']}**")
    out.append("```")
    out.extend(repro_lines)
    out.append("```")
    out.append("")

    if breakdown := config.get("kvf_breakdown"):
        out.extend(_kvf_breakdown(systems, breakdown))

    for family in _family_order(config):
        fam_rows = [r for r in results if r["family"] == family]
        if not fam_rows:
            continue
        title = config["families"][family].get("title", family)
        out.append(f"## {title} ({len(fam_rows)} tests)")
        out.append("")
        for r in fam_rows:
            line = (
                f"- {r['metric'].upper()}: {r['system_a']} vs {r['system_b']} — "
                f"{r['mean_a']:.3f} vs {r['mean_b']:.3f}, "
                f"Δ = {_fmt_signed(r['delta_pts'])} pts, "
                f"95% CI [{_fmt_signed(r['ci_lo_pts'])}, {_fmt_signed(r['ci_hi_pts'])}], "
                f"adjusted {_fmt_p(r['p_bonf'])}"
            )
            if r["contains_zero"]:
                line += "  (CI contains 0)"
            if r.get("note"):
                line += f"  — {r['note']}"
            out.append(line)
        out.append("")
        if family == "lattice":
            out.extend(_lattice_matrix(fam_rows, config))

    api_systems = {sid: s for sid, s in systems.items() if s.n_gen > 1}
    if api_systems:
        out.extend(_api_appendix(api_systems))

    return "\n".join(out).rstrip("\n") + "\n"


def _family_order(config: dict) -> list[str]:
    return list(config.get("families", {}))


def _lattice_matrix(fam_rows: list[dict], config: dict) -> list[str]:
    """Mark significant KVF differences using the full lattice family."""
    systems = config["families"]["lattice"].get("systems", [])
    kvf_rows = [r for r in fam_rows if r["metric"] == "kvf"]
    if not kvf_rows or not systems:
        return []
    delta: dict[tuple[str, str], float] = {}
    significant: dict[tuple[str, str], bool] = {}
    for r in kvf_rows:
        delta[(r["system_a"], r["system_b"])] = r["delta_pts"]
        significant[(r["system_a"], r["system_b"])] = r.get("p_bonf", 1.0) < 0.05

    lines = [
        "### Reward lattice KVF Δ matrix (row − column, points, `*` for adjusted p < 0.05)",
        "",
    ]
    header = "| row \\ col | " + " | ".join(systems) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(systems) + 1))
    for a in systems:
        cells = [a]
        for b in systems:
            if a == b:
                cells.append("—")
            elif (a, b) in delta:
                mark = r"\*" if significant[(a, b)] else ""
                cells.append(f"{delta[(a, b)]:+.1f}{mark}")
            elif (b, a) in delta:
                mark = r"\*" if significant[(b, a)] else ""
                cells.append(f"{-delta[(b, a)]:+.1f}{mark}")
            else:
                cells.append("")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _common_parse(
    systems: dict[str, SystemScores], group: str | list[str]
) -> tuple[list[str], np.ndarray]:
    names = list(systems) if group == "all" else list(group)
    keep = np.logical_and.reduce([systems[s].vectors["pr"] == 1 for s in names])
    return names, keep


def _kvf_breakdown(systems: dict[str, SystemScores], spec: dict) -> list[str]:
    """Attribute KVF differences over all pairs, then score shared parse subsets."""
    model = systems[spec["model"]]
    if model.n_gen != 1:
        raise ValueError("KVF decomposition requires a single generation for the model")
    parsed = model.vectors["pr"]
    kvf = model.vectors["kvf"]
    lines = [
        f"## KVF difference from each baseline ({model.system_id}, points)",
        "",
        "| Baseline | One parses | Both parse | Total |",
        "|---|---:|---:|---:|",
    ]
    for sid in spec["baselines"]:
        other = systems[sid].vectors
        # Failed parses score zero. For a single model output, the share of
        # baseline runs that parse is sufficient to recover the paired sum.
        both = kvf * other["pr"] - parsed * other["kvf"]
        delta = kvf - other["kvf"]
        lines.append(
            f"| {sid} | {100 * (delta - both).mean():+.1f} "
            f"| {100 * both.mean():+.1f} | {100 * delta.mean():+.1f} |"
        )
    for title, group in spec.get("common_parse", {}).items():
        names, keep = _common_parse(systems, group)
        lines.extend(["", f"### {title} (common sections: {keep.sum()})", ""])
        if keep.any():
            for sid in names:
                mean = systems[sid].vectors["kvf"][keep].mean()
                lines.append(f"- {sid} KVF {mean:.3f}")
    return [*lines, ""]


def _api_appendix(api_systems: dict[str, SystemScores]) -> list[str]:
    """Per-generation overall means and cross-generation std (decoding variance)."""
    lines = ["## Appendix: API decoding variance (per-generation overall means)", ""]
    lines.append("| system | metric | per-gen means | std |")
    lines.append("|---|---|---|---|")
    for sid in sorted(api_systems):
        sysc = api_systems[sid]
        for metric in METRIC_TO_COLUMN:
            if metric not in sysc.gen_means:
                continue
            means = sysc.gen_means[metric]
            joined = ", ".join(f"{m:.4f}" for m in means)
            std = float(np.std(means))
            lines.append(f"| {sid} | {metric.upper()} | {joined} | {std:.4f} |")
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _now_iso() -> str:
    return datetime.datetime.now().replace(microsecond=0).isoformat()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paired bootstrap significance test for NEST-Bench.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--scores-dir", type=Path, default=_ANALYSIS_DIR / "scores")
    parser.add_argument(
        "--config", type=Path, default=_PACKAGE_DIR / "comparisons.yaml"
    )
    parser.add_argument("--out", type=Path, default=_ANALYSIS_DIR / "out")
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=_PACKAGE_DIR / "fixtures" / "expected_means.yaml",
        help="Published means for the reproduction gate.",
    )
    parser.add_argument(
        "--B", type=int, default=None, help="resamples (default: config or 10000)"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="RNG seed (default: config or 42)"
    )
    parser.add_argument(
        "--also-permutation",
        action="store_true",
        help="Also run the sign-flip permutation cross-check.",
    )
    parser.add_argument(
        "--no-repro-gate",
        action="store_true",
        help="Skip the published-value reproduction gate (development only).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    n_expected = int(config.get("n_expected", 1251))
    boot = config.get("bootstrap", {})
    b = args.B if args.B is not None else int(boot.get("B", 10_000))
    seed = args.seed if args.seed is not None else int(boot.get("seed", 42))

    try:
        systems = load_scores(
            args.scores_dir,
            n_expected,
            generations=config.get("generations_per_section"),
            reference_order_sha256=config.get("reference_order_sha256"),
        )
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    n = len(next(iter(systems.values())).sample_ids)
    print(
        f"[info] loaded {len(systems)} systems, N={n}, B={b}, seed={seed}",
        file=sys.stderr,
    )

    repro_status = "SKIPPED"
    repro_lines: list[str] = ["  (reproduction gate skipped)"]
    if not args.no_repro_gate:
        if not args.fixtures.exists():
            print(f"[error] fixtures not found: {args.fixtures}", file=sys.stderr)
            return 1
        with open(args.fixtures, encoding="utf-8") as f:
            fixtures = yaml.safe_load(f)
        ok, repro_lines = reproduction_gate(systems, fixtures["systems"])
        if ok and "common_parse_counts" in fixtures:
            groups = config["kvf_breakdown"]["common_parse"]
            for title, expected in fixtures["common_parse_counts"].items():
                _, keep = _common_parse(systems, groups[title])
                count = int(keep.sum())
                flag = "OK" if count == expected else "FAIL"
                repro_lines.append(
                    f"  [{flag}] {title}: expected {expected} common sections, got {count}"
                )
                ok = ok and count == expected
        repro_status = "PASS" if ok else "FAIL"
        print("\n".join(repro_lines), file=sys.stderr)
        if not ok:
            print(
                "[error] reproduction gate FAILED — the score dump does not match "
                "the published run. Not producing numbers.",
                file=sys.stderr,
            )
            return 1

    # Shared resampling matrices (used for every comparison and metric).
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(b, n))
    signs = None
    if args.also_permutation:
        perm_rng = np.random.default_rng(seed + 1)
        signs = perm_rng.integers(0, 2, size=(b, n)) * 2 - 1

    results = run(systems, config, idx, signs)

    meta = {
        "seed": seed,
        "B": b,
        "N": n,
        "timestamp": _now_iso(),
        "git_commit": _git_commit(),
        "permutation": bool(args.also_permutation),
        "repro_status": repro_status,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "results.csv"
    write_results_csv(results, csv_path)
    report = build_report(results, systems, config, meta, repro_lines)
    report_path = args.out / "report.md"
    report_path.write_text(report, encoding="utf-8")

    print(f"[info] wrote {csv_path}", file=sys.stderr)
    print(f"[info] wrote {report_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
