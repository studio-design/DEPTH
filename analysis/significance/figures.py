#!/usr/bin/env python3
r"""Plot the paired bootstrap comparisons for NEST-Bench.

Reads the paired-bootstrap results (``results.csv``) and renders:

* ``figure_sig_forest.pdf``  — a 6-comparison forest plot (DEPTH-4B vs baselines).
* ``figure_sig_lattice.pdf`` — the 7x7 reward-lattice KVF Δ heatmap.

The script checks the CSV values against the expected results before
plotting. It uses display labels and omits the PDF creation timestamp.

Usage:
    python analysis/significance/figures.py --csv analysis/out/results.csv \
        --outdir analysis/figures --preview-dir analysis/figures
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "pdf.fonttype": 42,  # embed TrueType (Type 42): selectable, portable text
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "stix",  # approximate the Times-like body font
        "font.size": 8,
    }
)

import matplotlib.pyplot as plt  # noqa: E402

_PACKAGE_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _PACKAGE_DIR.parent

# Significant gain (blue) / significant loss (red) / non-significant (grey) after correction.
COLOR_GAIN = "#12617A"
COLOR_LOSS = "#B34A25"
COLOR_NULL = "#7f7f7f"

# Diverging colour scale for the lattice, symmetric about 0.
LATTICE_VLIM = 3.5

# Forest rows, top to bottom: (metric, system_a, system_b, label, Δ, ci_lo, ci_hi).
FOREST_ROWS: list[tuple[str, str, str, str, float, float, float]] = [
    ("pr", "depth-4b", "readerlm-v2", "PR (vs. ReaderLM-v2)", -1.8, -2.6, -1.0),
    ("pr", "depth-4b", "claude-opus47", "PR (vs. Claude Opus 4.7)", 2.5, 1.4, 3.5),
    ("tsf", "depth-4b", "claude-opus47", "TSF (vs. Claude Opus 4.7)", 11.0, 9.7, 12.2),
    ("kvf", "depth-4b", "claude-opus47", "KVF (vs. Claude Opus 4.7)", 14.8, 13.6, 16.0),
    (
        "f1_in",
        "depth-4b",
        "claude-opus47",
        r"F1$_{\mathrm{in}}$ (vs. Claude Opus 4.7)",
        14.4,
        13.1,
        15.7,
    ),
    (
        "f1_out",
        "depth-4b",
        "claude-opus47",
        r"F1$_{\mathrm{out}}$ (vs. Claude Opus 4.7)",
        18.6,
        17.8,
        19.4,
    ),
]

# Lattice row/col order (top-left to bottom-right) and their display labels.
LATTICE_ORDER: list[str] = [
    "depth-4b",
    "r-path-kv",
    "r-format-kv",
    "r-format-path-kv",
    "r-format-path",
    "r-format",
    "r-path",
]
LATTICE_LABELS: dict[str, str] = {
    "depth-4b": r"$R_{\mathrm{kv}}$ only (DEPTH)",
    "r-path-kv": r"$R_{\mathrm{path}}{+}R_{\mathrm{kv}}$",
    "r-format-kv": r"$R_{\mathrm{fmt}}{+}R_{\mathrm{kv}}$",
    "r-format-path-kv": r"$R_{\mathrm{fmt}}{+}R_{\mathrm{path}}{+}R_{\mathrm{kv}}$",
    "r-format-path": r"$R_{\mathrm{fmt}}{+}R_{\mathrm{path}}$",
    "r-format": r"$R_{\mathrm{fmt}}$ only",
    "r-path": r"$R_{\mathrm{path}}$ only",
}
# Upper-triangle expected (system_a, system_b) -> (Δ rounded to 1dp, significant after correction).
LATTICE_EXPECTED: dict[tuple[str, str], tuple[float, bool]] = {
    ("depth-4b", "r-path-kv"): (0.1, False),
    ("depth-4b", "r-format-kv"): (1.1, False),
    ("depth-4b", "r-format-path-kv"): (1.3, False),
    ("depth-4b", "r-format-path"): (2.1, True),
    ("depth-4b", "r-format"): (2.5, True),
    ("depth-4b", "r-path"): (3.4, True),
    ("r-path-kv", "r-format-kv"): (1.0, False),
    ("r-path-kv", "r-format-path-kv"): (1.3, False),
    ("r-path-kv", "r-format-path"): (2.0, True),
    ("r-path-kv", "r-format"): (2.4, True),
    ("r-path-kv", "r-path"): (3.3, True),
    ("r-format-kv", "r-format-path-kv"): (0.3, False),
    ("r-format-kv", "r-format-path"): (1.0, False),
    ("r-format-kv", "r-format"): (1.4, False),
    ("r-format-kv", "r-path"): (2.3, True),
    ("r-format-path-kv", "r-format-path"): (0.7, False),
    ("r-format-path-kv", "r-format"): (1.1, False),
    ("r-format-path-kv", "r-path"): (2.0, False),
    ("r-format-path", "r-format"): (0.4, False),
    ("r-format-path", "r-path"): (1.3, False),
    ("r-format", "r-path"): (0.9, False),
}


def load_results(csv_path: Path) -> list[dict]:
    """Read the results CSV, converting the columns the figures use to types."""
    rows: list[dict] = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    **row,
                    "delta_pts": float(row["delta_pts"]),
                    "ci_lo_pts": float(row["ci_lo_pts"]),
                    "ci_hi_pts": float(row["ci_hi_pts"]),
                    "p_bonf": float(row["p_bonf"]),
                }
            )
    return rows


def _one_dp(x: float) -> str:
    """Signed one-decimal string; a value that rounds to -0.0 reads as +0.0."""
    s = f"{x:+.1f}"
    return "+0.0" if s == "-0.0" else s


def _lookup(rows: list[dict], family: str, metric: str, a: str, b: str) -> dict:
    match = [
        r
        for r in rows
        if r["family"] == family
        and r["metric"] == metric
        and r["system_a"] == a
        and r["system_b"] == b
    ]
    if len(match) != 1:
        raise ValueError(
            f"expected exactly one CSV row for {family}/{metric} {a} vs {b}, "
            f"found {len(match)}"
        )
    return match[0]


# ---------------------------------------------------------------------------
# Forest plot
# ---------------------------------------------------------------------------


def build_forest(rows: list[dict]) -> list[dict]:
    """Pull the 6 forest rows from the CSV and check them against the fixture."""
    forest: list[dict] = []
    for metric, a, b, label, exp_d, exp_lo, exp_hi in FOREST_ROWS:
        r = _lookup(rows, "table1", metric, a, b)
        got = (r["delta_pts"], r["ci_lo_pts"], r["ci_hi_pts"])
        exp = (exp_d, exp_lo, exp_hi)
        if tuple(_one_dp(g) for g in got) != tuple(_one_dp(e) for e in exp):
            raise ValueError(
                f"forest fixture mismatch for {metric} {a} vs {b}: "
                f"CSV Δ/CI={tuple(_one_dp(g) for g in got)} != "
                f"expected {tuple(_one_dp(e) for e in exp)}"
            )
        forest.append(
            {
                "label": label,
                "delta": r["delta_pts"],
                "lo": r["ci_lo_pts"],
                "hi": r["ci_hi_pts"],
                "significant": r["p_bonf"] < 0.05,
            }
        )
    return forest


def plot_forest(rows: list[dict], pdf_path: Path, png_path: Path) -> None:
    y = list(range(len(rows)))[::-1]  # first fixture row at the top
    fig, ax = plt.subplots(figsize=(4.5, 2.35), layout="constrained")
    for yi, row in zip(y, rows):
        if not row["significant"]:
            color = COLOR_NULL
        else:
            color = COLOR_GAIN if row["delta"] > 0 else COLOR_LOSS
        ax.errorbar(
            row["delta"],
            yi,
            xerr=[[row["delta"] - row["lo"]], [row["hi"] - row["delta"]]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.2,
            capsize=2.5,
            markersize=4,
        )
    ax.axvline(0.0, color="0.5", linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.9", linewidth=0.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", left=False)
    ax.set_xlim(-4, 24)
    for yi, row in zip(y, rows, strict=True):
        ax.text(
            max(0.6, row["hi"] + 0.6),
            yi,
            _one_dp(row["delta"]),
            va="center",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
        )
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    # Long row labels shift the axes, so center the caption on the full figure.
    fig.supxlabel(r"$\Delta$ = DEPTH-4B $-$ baseline (points), 95% CI", fontsize=8)
    ax.tick_params(length=2)
    _save(fig, pdf_path, png_path)


# ---------------------------------------------------------------------------
# Lattice heatmap
# ---------------------------------------------------------------------------


def build_lattice(rows: list[dict]) -> tuple[list[list[float]], list[list[bool]]]:
    """Build the 7x7 Δ matrix (lower triangle by sign flip), checked vs fixture."""
    n = len(LATTICE_ORDER)
    pos = {s: i for i, s in enumerate(LATTICE_ORDER)}
    mat: list[list[float]] = [[float("nan")] * n for _ in range(n)]
    stars: list[list[bool]] = [[False] * n for _ in range(n)]
    for (a, b), (exp_d, expected_significance) in LATTICE_EXPECTED.items():
        r = _lookup(rows, "lattice", "kvf", a, b)
        delta = r["delta_pts"]
        significant = r["p_bonf"] < 0.05
        if _one_dp(delta) != _one_dp(exp_d) or significant != expected_significance:
            raise ValueError(
                f"lattice fixture mismatch for {a} vs {b}: "
                f"CSV (Δ={_one_dp(delta)}, significant={significant}) != "
                f"expected (Δ={_one_dp(exp_d)}, significant={expected_significance})"
            )
        i, j = pos[a], pos[b]
        mat[i][j], mat[j][i] = delta, -delta  # lower triangle = sign flip
        stars[i][j] = stars[j][i] = significant
    return mat, stars


def plot_lattice(
    mat: list[list[float]],
    stars: list[list[bool]],
    pdf_path: Path,
    png_path: Path,
) -> None:
    n = len(LATTICE_ORDER)
    norm = matplotlib.colors.Normalize(vmin=-LATTICE_VLIM, vmax=LATTICE_VLIM)
    cmap = matplotlib.colormaps["RdBu"].with_extremes(bad="white")

    fig, ax = plt.subplots(figsize=(4.65, 4.4), layout="constrained")
    # Keep cells vectorized in the PDF and place the first row at the top.
    edges = list(range(n + 1))
    mesh = ax.pcolormesh(
        edges, edges, mat, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.5
    )
    ax.set_aspect("equal")
    ax.invert_yaxis()

    labels = [LATTICE_LABELS[s] for s in LATTICE_ORDER]
    centers = [i + 0.5 for i in range(n)]
    ax.set_xticks(centers)
    ax.set_yticks(centers)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.tick_params(length=2)

    for i in range(n):
        for j in range(n):
            xc, yc = j + 0.5, i + 0.5
            if i == j:
                ax.text(xc, yc, "—", ha="center", va="center", color="0.4")
                continue
            value = mat[i][j]
            r_, g_, b_, _ = cmap(norm(value))
            luminance = 0.299 * r_ + 0.587 * g_ + 0.114 * b_
            text = _one_dp(value) + ("*" if stars[i][j] else "")
            ax.text(
                xc,
                yc,
                text,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if luminance < 0.5 else "black",
            )

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\Delta$ KVF (points)")
    cbar.ax.tick_params(length=2)
    fig.supxlabel(
        r"Row $-$ column in KVF points     * Bonferroni-adjusted $p < 0.05$", fontsize=8
    )
    _save(fig, pdf_path, png_path, tight=True)


# ---------------------------------------------------------------------------
# Save (vector PDF + raster preview), deterministic metadata
# ---------------------------------------------------------------------------


def _save(fig: plt.Figure, pdf_path: Path, png_path: Path, tight: bool = False) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    # Crop the heatmap margins and omit the timestamp for reproducible PDFs.
    bbox = "tight" if tight else None
    pad = 0.02 if tight else None
    fig.savefig(
        pdf_path,
        format="pdf",
        metadata={"CreationDate": None},
        bbox_inches=bbox,
        pad_inches=pad,
    )
    fig.savefig(png_path, format="png", dpi=300, bbox_inches=bbox, pad_inches=pad)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate the two paper-quality significance figures.",
    )
    parser.add_argument(
        "--csv", type=Path, default=_ANALYSIS_DIR / "out" / "results.csv"
    )
    parser.add_argument("--outdir", type=Path, default=_ANALYSIS_DIR / "figures")
    parser.add_argument("--preview-dir", type=Path, default=_ANALYSIS_DIR / "figures")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.csv.exists():
        raise SystemExit(f"[error] results not found: {args.csv} (run bootstrap.py)")

    rows = load_results(args.csv)
    forest_rows = build_forest(rows)
    lattice_mat, lattice_significant = build_lattice(rows)
    print("[ok] fixture check passed: 6 forest rows + 21 lattice cells match")

    forest_pdf = args.outdir / "figure_sig_forest.pdf"
    lattice_pdf = args.outdir / "figure_sig_lattice.pdf"
    forest_png = args.preview_dir / "preview_sig_forest.png"
    lattice_png = args.preview_dir / "preview_sig_lattice.png"

    plot_forest(forest_rows, forest_pdf, forest_png)
    plot_lattice(lattice_mat, lattice_significant, lattice_pdf, lattice_png)

    for path in (forest_pdf, lattice_pdf, forest_png, lattice_png):
        print(f"[info] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
