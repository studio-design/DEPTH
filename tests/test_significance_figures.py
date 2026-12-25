"""Unit tests for significance.figures."""

from __future__ import annotations

import csv

import pytest

from significance import figures  # noqa: E402


def _forest_rows() -> list[dict]:
    """Results rows matching the forest fixtures exactly."""
    return [
        {
            "family": "table1",
            "metric": metric,
            "system_a": a,
            "system_b": b,
            "delta_pts": d,
            "ci_lo_pts": lo,
            "ci_hi_pts": hi,
            "p_bonf": 0.004,
        }
        for metric, a, b, _label, d, lo, hi in figures.FOREST_ROWS
    ]


def _lattice_rows() -> list[dict]:
    """Results rows matching the lattice fixtures exactly."""
    return [
        {
            "family": "lattice",
            "metric": "kvf",
            "system_a": a,
            "system_b": b,
            "delta_pts": d,
            "ci_lo_pts": d - 1.0,
            "ci_hi_pts": d + 1.0,
            "p_bonf": 0.01 if significant else 0.1,
        }
        for (a, b), (d, significant) in figures.LATTICE_EXPECTED.items()
    ]


_CSV_FIELDS = [
    "family",
    "metric",
    "system_a",
    "system_b",
    "delta_pts",
    "ci_lo_pts",
    "ci_hi_pts",
    "p_bonf",
]


def _write_csv(path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


class TestOneDp:
    """_one_dp: signed one-decimal string with -0.0 normalised."""

    def test_positive_and_negative(self):
        assert figures._one_dp(1.23) == "+1.2"
        assert figures._one_dp(-1.8) == "-1.8"

    def test_rounded_negative_zero_is_normalised(self):
        # An exact -0.0 and any value that rounds to -0.0 both read as +0.0, so
        # the sign-flipped lower triangle stays symmetric with the upper.
        assert figures._one_dp(-0.0) == "+0.0"
        assert figures._one_dp(-0.03) == "+0.0"


class TestLoadResults:
    """load_results: typed CSV load (p_bonf must parse as a float)."""

    def test_types_are_converted(self, tmp_path):
        path = tmp_path / "results.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "family",
                    "metric",
                    "system_a",
                    "system_b",
                    "delta_pts",
                    "ci_lo_pts",
                    "ci_hi_pts",
                    "p_bonf",
                ],
            )
            w.writeheader()
            w.writerow(
                {
                    "family": "t",
                    "metric": "kvf",
                    "system_a": "x",
                    "system_b": "y",
                    "delta_pts": "1.5",
                    "ci_lo_pts": "0.5",
                    "ci_hi_pts": "2.5",
                    "p_bonf": "0.031",
                }
            )
        rows = figures.load_results(path)
        assert rows[0]["delta_pts"] == 1.5
        assert rows[0]["p_bonf"] == 0.031


class TestBuildForest:
    """build_forest: pulls 6 rows and enforces the fixture."""

    def test_matching_rows_pass(self):
        forest = figures.build_forest(_forest_rows())
        assert len(forest) == 6
        assert forest[0]["label"] == "PR (vs. ReaderLM-v2)"

    def test_mismatch_raises(self):
        rows = _forest_rows()
        rows[0]["delta_pts"] += 1.0
        with pytest.raises(ValueError, match="forest fixture mismatch"):
            figures.build_forest(rows)


class TestBuildLattice:
    """build_lattice: 7x7 matrix with sign-flipped lower triangle."""

    def test_matching_rows_pass(self):
        mat, stars = figures.build_lattice(_lattice_rows())
        assert len(mat) == 7 and len(mat[0]) == 7
        # Diagonal is NaN; upper/lower triangle are sign-flipped.
        assert mat[0][0] != mat[0][0]  # NaN
        assert mat[0][1] == pytest.approx(-mat[1][0])
        assert sum(map(sum, stars)) == 14  # seven significant pairs, mirrored
        assert not stars[0][2]  # a positive interval need not survive correction
        assert stars[0][4] and stars[4][0]

    def test_mismatch_raises(self):
        rows = _lattice_rows()
        rows[0]["delta_pts"] += 1.0
        with pytest.raises(ValueError, match="lattice fixture mismatch"):
            figures.build_lattice(rows)


class TestFiguresDeterminism:
    """main() writes byte-identical PDFs across runs."""

    def test_pdfs_are_reproducible(self, tmp_path):
        csv_path = tmp_path / "results.csv"
        rows = _forest_rows() + _lattice_rows()
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "family",
                    "metric",
                    "system_a",
                    "system_b",
                    "delta_pts",
                    "ci_lo_pts",
                    "ci_hi_pts",
                    "p_bonf",
                ],
            )
            w.writeheader()
            w.writerows(rows)

        out1, out2 = tmp_path / "o1", tmp_path / "o2"
        args1 = [
            "--csv",
            str(csv_path),
            "--outdir",
            str(out1),
            "--preview-dir",
            str(out1),
        ]
        args2 = [
            "--csv",
            str(csv_path),
            "--outdir",
            str(out2),
            "--preview-dir",
            str(out2),
        ]
        assert figures.main(args1) == 0
        assert figures.main(args2) == 0
        for name in ("figure_sig_forest.pdf", "figure_sig_lattice.pdf"):
            assert (out1 / name).read_bytes() == (out2 / name).read_bytes()


class TestAnonymization:
    """No internal system id leaks into the figure PDFs (display labels only)."""

    def test_no_internal_ids_in_pdf_bytes(self, tmp_path):
        csv_path = tmp_path / "results.csv"
        _write_csv(csv_path, _forest_rows() + _lattice_rows())
        out = tmp_path / "o"
        assert (
            figures.main(
                [
                    "--csv",
                    str(csv_path),
                    "--outdir",
                    str(out),
                    "--preview-dir",
                    str(out),
                ]
            )
            == 0
        )
        internal = [
            b"depth-4b",
            b"claude-opus47",
            b"gpt55",
            b"readerlm-v2",
            b"r-format-kv",
        ]
        for name in ("figure_sig_forest.pdf", "figure_sig_lattice.pdf"):
            data = (out / name).read_bytes()
            for token in internal:
                assert token not in data, f"{token!r} leaked into {name}"


class TestRaiseBeforeWrite:
    """A fixture mismatch aborts before any figure file is written."""

    def test_mismatch_writes_nothing(self, tmp_path):
        rows = _forest_rows() + _lattice_rows()
        rows[0]["delta_pts"] += 5.0  # break the first forest fixture
        csv_path = tmp_path / "results.csv"
        _write_csv(csv_path, rows)
        out = tmp_path / "o"
        with pytest.raises(ValueError, match="fixture mismatch"):
            figures.main(
                [
                    "--csv",
                    str(csv_path),
                    "--outdir",
                    str(out),
                    "--preview-dir",
                    str(out),
                ]
            )
        assert not out.exists() or not list(out.glob("*.pdf"))
