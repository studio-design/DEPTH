"""Unit tests for significance.bootstrap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from significance import bootstrap  # noqa: E402


def _idx(n: int, b: int = 2000, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


class TestPairedBootstrap:
    """paired_bootstrap: the statistical core."""

    def test_self_comparison_is_null(self):
        # paired_bootstrap(s, s) -> delta=0, p=1, CI=[0,0].
        s = np.array([0.1, 0.5, 0.9, 0.3, 0.7])
        delta, ci, p, n_le0, n_ge0 = bootstrap.paired_bootstrap(s, s, _idx(len(s)))
        assert delta == 0.0
        assert ci == (0.0, 0.0)
        assert p == 1.0
        assert n_le0 == n_ge0 == 2000

    def test_delta_sign_matches_mean_diff(self):
        # delta sign matches the observed mean difference; a clear effect gives a
        # CI clear of 0 and a small p.
        rng = np.random.default_rng(0)
        s_b = rng.random(300)
        s_a = s_b + 0.1
        delta, ci, p, _, _ = bootstrap.paired_bootstrap(s_a, s_b, _idx(300))
        assert delta > 0
        assert ci[0] > 0
        assert p < 0.01

    def test_zero_variance_comparison_is_null(self):
        # Constant, non-equal systems -> delta!=0 but degenerate CI.
        s_a = np.full(20, 0.8)
        s_b = np.full(20, 0.5)
        delta, ci, p, _, _ = bootstrap.paired_bootstrap(s_a, s_b, _idx(20))
        assert delta == pytest.approx(0.3)
        assert ci == (pytest.approx(0.3), pytest.approx(0.3))
        assert p < 0.001


class TestCiWidth:
    """CI width against normal theory."""

    def test_ci_width_matches_normal_theory(self):
        n = 1251
        rng = np.random.default_rng(7)
        d = 0.05 + rng.normal(0, 0.3, size=n)
        s_b = rng.random(n)
        s_a = s_b + d
        _, (lo, hi), _, _, _ = bootstrap.paired_bootstrap(s_a, s_b, _idx(n, b=10_000))
        width = hi - lo
        theoretical = 2 * 1.96 * float(np.std(d, ddof=1)) / np.sqrt(n)
        assert abs(width - theoretical) / theoretical < 0.05


class TestCollapseGenerations:
    """_collapse_generations: multi-gen mean and aggregation equivalence."""

    def test_two_generation_collapse_and_equivalence(self):
        # 3 samples x 2 generations.
        sample_ids = ["s0", "s1", "s2"]
        by_sample = {
            "s0": {0: {"kvf": 0.2}, 1: {"kvf": 0.4}},
            "s1": {0: {"kvf": 0.6}, 1: {"kvf": 0.8}},
            "s2": {0: {"kvf": 0.1}, 1: {"kvf": 0.9}},
        }
        sysc = bootstrap._collapse_generations("api", sample_ids, by_sample, "sha")
        assert sysc.n_gen == 2
        # Per-sample vector is the mean over generations.
        np.testing.assert_allclose(sysc.vectors["kvf"], [0.3, 0.7, 0.5])
        # gen_means holds the per-generation overall means.
        np.testing.assert_allclose(sysc.gen_means["kvf"], [0.3, 0.7])
        # Aggregation equivalence: sample-first overall == gen-first overall.
        assert sysc.vectors["kvf"].mean() == pytest.approx(
            float(np.mean(sysc.gen_means["kvf"]))
        )

    def test_non_contiguous_gen_ids_abort(self):
        with pytest.raises(SystemExit):
            bootstrap._collapse_generations(
                "api", ["s0"], {"s0": {0: {"kvf": 0.5}, 2: {"kvf": 0.5}}}, "sha"
            )


class TestPermutationCrossCheck:
    """Sign-flip permutation agrees with bootstrap in magnitude."""

    def test_both_significant_for_real_effect(self):
        rng = np.random.default_rng(3)
        s_b = rng.random(400)
        s_a = s_b + 0.03 + rng.normal(0, 0.05, 400)
        _, _, p_boot, _, _ = bootstrap.paired_bootstrap(s_a, s_b, _idx(400, b=10_000))
        signs = np.random.default_rng(43).integers(0, 2, size=(10_000, 400)) * 2 - 1
        p_perm = bootstrap.sign_flip_permutation(s_a, s_b, signs)
        assert p_boot < 0.05
        assert p_perm < 0.05

    def test_both_null_for_no_effect(self):
        rng = np.random.default_rng(9)
        s_a = rng.random(400)
        s_b = rng.random(400)
        _, _, p_boot, _, _ = bootstrap.paired_bootstrap(s_a, s_b, _idx(400, b=10_000))
        signs = np.random.default_rng(44).integers(0, 2, size=(10_000, 400)) * 2 - 1
        p_perm = bootstrap.sign_flip_permutation(s_a, s_b, signs)
        assert p_boot > 0.05
        assert p_perm > 0.05


class TestExpandComparisons:
    """comparisons.yaml expansion."""

    def test_all_pairs_expands_to_n_choose_2_per_metric(self):
        config = {
            "families": {
                "lattice": {
                    "metrics": ["pr", "kvf"],
                    "pairs": "all_pairs",
                    "systems": ["a", "b", "c", "d", "e", "f", "g"],
                }
            }
        }
        rows = bootstrap.expand_comparisons(config)
        # 21 pairs * 2 metrics.
        assert len(rows) == 42
        kvf = [r for r in rows if r["metric"] == "kvf"]
        assert len(kvf) == 21

    def test_explicit_pairs_and_notes(self):
        config = {
            "families": {
                "table1": {
                    "metrics": ["kvf"],
                    "pairs": [{"a": "x", "b": "y"}],
                    "highlights": [{"a": "x", "b": "y", "note": "hi"}],
                }
            }
        }
        rows = bootstrap.expand_comparisons(config)
        assert rows == [
            {
                "family": "table1",
                "metric": "kvf",
                "system_a": "x",
                "system_b": "y",
                "note": "hi",
            }
        ]


class TestReproductionGate:
    """The published-value gate catches a divergent dump."""

    @staticmethod
    def _system(system_id, mean, metric="kvf", n=100):
        vec = np.full(n, mean, dtype=np.float64)
        return bootstrap.SystemScores(
            system_id, [f"s{i}" for i in range(n)], {metric: vec}, 1, {}, "sha"
        )

    def test_pass_within_tolerance(self):
        systems = {"depth-4b": self._system("depth-4b", 0.6820)}
        ok, lines = bootstrap.reproduction_gate(systems, {"depth-4b": {"kvf": 0.682}})
        assert ok
        assert any("OK" in ln for ln in lines)

    def test_fail_outside_tolerance(self):
        systems = {"depth-4b": self._system("depth-4b", 0.5)}
        ok, lines = bootstrap.reproduction_gate(systems, {"depth-4b": {"kvf": 0.682}})
        assert not ok
        assert any("FAIL" in ln for ln in lines)


class TestReproductionGateFailClosed:
    """The gate is fail-closed on near-boundary diffs and absent data."""

    @staticmethod
    def _system(mean, n=100, metric="kvf"):
        return bootstrap.SystemScores(
            "x", [f"s{i}" for i in range(n)], {metric: np.full(n, mean)}, 1, {}, "sha"
        )

    def test_just_under_tolerance_is_ok(self):
        ok, _ = bootstrap.reproduction_gate(
            {"x": self._system(0.5009)}, {"x": {"kvf": 0.5}}
        )
        assert ok  # |Δ| ~9e-4 <= 1e-3

    def test_just_over_tolerance_fails(self):
        ok, _ = bootstrap.reproduction_gate(
            {"x": self._system(0.5011)}, {"x": {"kvf": 0.5}}
        )
        assert not ok  # |Δ| ~1.1e-3 > 1e-3

    def test_missing_metric_is_fail(self):
        ok, lines = bootstrap.reproduction_gate(
            {"x": self._system(0.5, metric="tsf")}, {"x": {"kvf": 0.682}}
        )
        assert not ok
        assert any("metric missing" in ln for ln in lines)

    def test_missing_system_is_fail(self):
        ok, lines = bootstrap.reproduction_gate({}, {"x": {"kvf": 0.682}})
        assert not ok
        assert any("not loaded" in ln for ln in lines)


class TestRun:
    """run(): Bonferroni / m_family, and fail-closed on unavailable comparisons."""

    @staticmethod
    def _sys(system_id, vals, n=50):
        vectors = {m: np.full(n, v) for m, v in vals.items()}
        return bootstrap.SystemScores(
            system_id, [f"s{i}" for i in range(n)], vectors, 1, {}, "sha"
        )

    def test_p_bonf_uses_family_test_count(self):
        systems = {
            s: self._sys(s, {"kvf": v}) for s, v in [("a", 0.8), ("b", 0.5), ("c", 0.6)]
        }
        config = {
            "families": {
                "f": {
                    "metrics": ["kvf"],
                    "pairs": [{"a": "a", "b": "b"}, {"a": "a", "b": "c"}],
                }
            }
        }
        results = bootstrap.run(systems, config, _idx(50, b=1000), None)
        assert all(r["m_family"] == 2 for r in results)
        for r in results:
            assert r["p_bonf"] == pytest.approx(min(1.0, r["p_value"] * 2))

    def test_missing_system_aborts(self):
        systems = {"a": self._sys("a", {"kvf": 0.8})}
        config = {
            "families": {"f": {"metrics": ["kvf"], "pairs": [{"a": "a", "b": "ghost"}]}}
        }
        with pytest.raises(SystemExit, match="not loaded"):
            bootstrap.run(systems, config, _idx(50, b=100), None)

    def test_missing_metric_aborts(self):
        systems = {"a": self._sys("a", {"kvf": 0.8}), "b": self._sys("b", {"kvf": 0.5})}
        config = {
            "families": {"f": {"metrics": ["pr"], "pairs": [{"a": "a", "b": "b"}]}}
        }
        with pytest.raises(SystemExit, match="absent"):
            bootstrap.run(systems, config, _idx(50, b=100), None)


class TestLatticeMatrix:
    """_lattice_matrix renders the sign-flipped KVF grid."""

    def test_renders_upper_and_lower_triangle(self):
        config = {"families": {"lattice": {"systems": ["depth-4b", "r-path"]}}}
        fam_rows = [
            {
                "family": "lattice",
                "metric": "kvf",
                "system_a": "depth-4b",
                "system_b": "r-path",
                "delta_pts": 3.1,
                "contains_zero": False,
            }
        ]
        text = "\n".join(bootstrap._lattice_matrix(fam_rows, config))
        assert "KVF Δ matrix" in text
        assert "+3.1" in text  # depth-4b row vs r-path col
        assert "-3.1" in text  # sign-flipped lower triangle


def _write_synthetic_run(root: Path, n: int = 40) -> None:
    """Write a tiny scores dir + config + fixtures whose means self-reproduce."""
    scores_dir = root / "scores"
    scores_dir.mkdir(parents=True)
    rng = np.random.default_rng(123)
    means: dict[str, dict[str, float]] = {}
    for system_id, base in (("sys-a", 0.6), ("sys-b", 0.4)):
        rows = []
        vals = {m: np.clip(base + rng.normal(0, 0.1, n), 0, 1) for m in ("tsf", "kvf")}
        prs = (rng.random(n) < base).astype(float)
        for i in range(n):
            rows.append(
                {
                    "sample_id": f"s{i:04d}",
                    "gen_id": 0,
                    "parse_ok": float(prs[i]),
                    "tsf": float(vals["tsf"][i]),
                    "kvf": float(vals["kvf"][i]),
                }
            )
        (scores_dir / f"{system_id}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        means[system_id] = {
            "pr": float(prs.mean()),
            "tsf": float(vals["tsf"].mean()),
            "kvf": float(vals["kvf"].mean()),
        }
    (root / "comparisons.yaml").write_text(
        yaml.safe_dump(
            {
                "n_expected": n,
                "bootstrap": {"B": 1000, "seed": 42},
                "families": {
                    "t": {
                        "metrics": ["kvf", "tsf"],
                        "pairs": [{"a": "sys-a", "b": "sys-b"}],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "expected.yaml").write_text(
        yaml.safe_dump({"systems": means}), encoding="utf-8"
    )


class TestEndToEndDeterminism:
    """Same seed + same input -> byte-identical results CSV."""

    def test_results_csv_is_reproducible(self, tmp_path):
        _write_synthetic_run(tmp_path)
        common = [
            "--scores-dir",
            str(tmp_path / "scores"),
            "--config",
            str(tmp_path / "comparisons.yaml"),
            "--fixtures",
            str(tmp_path / "expected.yaml"),
            "--B",
            "1000",
            "--seed",
            "42",
        ]
        out1, out2 = tmp_path / "out1", tmp_path / "out2"
        assert bootstrap.main(common + ["--out", str(out1)]) == 0
        assert bootstrap.main(common + ["--out", str(out2)]) == 0
        assert (out1 / "results.csv").read_bytes() == (
            out2 / "results.csv"
        ).read_bytes()

    def test_repro_gate_blocks_bad_fixture(self, tmp_path):
        _write_synthetic_run(tmp_path)
        bad = tmp_path / "bad.yaml"
        bad.write_text(
            yaml.safe_dump({"systems": {"sys-a": {"kvf": 0.999}}}), encoding="utf-8"
        )
        out = tmp_path / "out"
        rc = bootstrap.main(
            [
                "--scores-dir",
                str(tmp_path / "scores"),
                "--config",
                str(tmp_path / "comparisons.yaml"),
                "--fixtures",
                str(bad),
                "--out",
                str(out),
            ]
        )
        assert rc == 1
        # A failed gate must not leave partial results behind.
        assert not (out / "results.csv").exists()
        assert not (out / "report.md").exists()


class TestLoadScoresConsistency:
    """Consistency checks reject malformed dumps."""

    def test_sample_set_mismatch_aborts(self, tmp_path):
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        (scores_dir / "a.jsonl").write_text(
            json.dumps({"sample_id": "s0", "gen_id": 0, "kvf": 0.5})
            + "\n"
            + json.dumps({"sample_id": "s1", "gen_id": 0, "kvf": 0.5})
            + "\n",
            encoding="utf-8",
        )
        (scores_dir / "b.jsonl").write_text(
            json.dumps({"sample_id": "s0", "gen_id": 0, "kvf": 0.5})
            + "\n"
            + json.dumps({"sample_id": "sX", "gen_id": 0, "kvf": 0.5})
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(SystemExit):
            bootstrap.load_scores(scores_dir, n_expected=2)

    def test_out_of_range_score_aborts(self, tmp_path):
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        (scores_dir / "a.jsonl").write_text(
            json.dumps({"sample_id": "s0", "gen_id": 0, "kvf": 1.5}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            bootstrap.load_scores(scores_dir, n_expected=1)

    def test_duplicate_sample_gen_aborts(self, tmp_path):
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        (scores_dir / "a.jsonl").write_text(
            json.dumps({"sample_id": "s0", "gen_id": 0, "kvf": 0.5})
            + "\n"
            + json.dumps({"sample_id": "s0", "gen_id": 0, "kvf": 0.6})
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="duplicate"):
            bootstrap.load_scores(scores_dir, n_expected=1)

    def test_partially_null_metric_aborts(self, tmp_path):
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        # s0 carries f1_in, s1 does not -> a partial column.
        (scores_dir / "a.jsonl").write_text(
            json.dumps({"sample_id": "s0", "gen_id": 0, "kvf": 0.5, "f1_in": 0.4})
            + "\n"
            + json.dumps({"sample_id": "s1", "gen_id": 0, "kvf": 0.5})
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(SystemExit, match="partially-null"):
            bootstrap.load_scores(scores_dir, n_expected=2)


class TestReorderAlignment:
    """Sample ids align systems by case regardless of each system's row order."""

    def test_reordered_second_system_aligns_by_id(self, tmp_path):
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()

        def write(name, order, kv):
            rows = [{"sample_id": sid, "gen_id": 0, "kvf": kv[sid]} for sid in order]
            (scores_dir / name).write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )

        write("a.jsonl", ["s0", "s1", "s2"], {"s0": 0.1, "s1": 0.2, "s2": 0.3})
        write("b.jsonl", ["s2", "s1", "s0"], {"s0": 0.9, "s1": 0.8, "s2": 0.7})
        systems = bootstrap.load_scores(scores_dir, n_expected=3)
        # Custom runs without a reference use sorted case IDs.
        assert systems["a"].sample_ids == ["s0", "s1", "s2"]
        # b's rows are reversed but must be aligned to that order by id.
        np.testing.assert_allclose(systems["b"].vectors["kvf"], [0.9, 0.8, 0.7])


class TestMultiGenerationEndToEnd:
    """A 2-generation system exercises p_perm and the API appendix."""

    def test_permutation_column_and_api_appendix(self, tmp_path):
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        rng = np.random.default_rng(5)
        n = 30
        for sid, base, n_gen in (("api", 0.5, 2), ("greedy", 0.6, 1)):
            rows = []
            for i in range(n):
                for g in range(n_gen):
                    v = float(np.clip(base + rng.normal(0, 0.1), 0, 1))
                    rows.append({"sample_id": f"s{i:04d}", "gen_id": g, "kvf": v})
            (scores_dir / f"{sid}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
        config = tmp_path / "comparisons.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "n_expected": n,
                    "families": {
                        "f": {
                            "metrics": ["kvf"],
                            "pairs": [{"a": "greedy", "b": "api"}],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        out = tmp_path / "out"
        rc = bootstrap.main(
            [
                "--scores-dir",
                str(scores_dir),
                "--config",
                str(config),
                "--no-repro-gate",
                "--also-permutation",
                "--B",
                "500",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        header = (out / "results.csv").read_text().splitlines()[0]
        assert "p_perm" in header
        report = (out / "report.md").read_text()
        assert "API decoding variance" in report
        assert "| api |" in report  # the 2-generation system appears in the appendix


class TestShippedConfig:
    """The shipped comparisons.yaml and expected_means.yaml are well-formed."""

    @staticmethod
    def _package_dir() -> Path:
        return Path(bootstrap.__file__).resolve().parent

    def test_comparisons_expands_to_expected_lattice(self):
        config = yaml.safe_load((self._package_dir() / "comparisons.yaml").read_text())
        rows = bootstrap.expand_comparisons(config)
        assert len(rows) == 107
        lattice = {
            (r["system_a"], r["system_b"]) for r in rows if r["family"] == "lattice"
        }
        assert len(lattice) == 21  # C(7, 2) over the 7 reward configs

    def test_expected_means_are_17_systems_in_range(self):
        fixtures = self._package_dir() / "fixtures" / "expected_means.yaml"
        systems = yaml.safe_load(fixtures.read_text())["systems"]
        assert len(systems) == 17
        config = yaml.safe_load((self._package_dir() / "comparisons.yaml").read_text())
        runs = config["generations_per_section"]
        assert set(runs) == set(systems)
        assert {name for name, count in runs.items() if count == 5} == {
            "gpt55",
            "claude-opus47",
        }
        assert sum(runs.values()) == 25
        assert systems["depth-4b"]["kvf"] == 0.682
        assert systems["readerlm-v2"]["f1_out"] == 0.143
        for name, metrics in systems.items():
            for key, value in metrics.items():
                assert 0.0 <= value <= 1.0, f"{name}.{key}={value}"


def test_kvf_breakdown_accounts_for_failed_api_generations():
    def system(name, n_gen, parsed, kvf):
        return bootstrap.SystemScores(
            name,
            ["x", "y", "z"],
            {"pr": np.array(parsed), "kvf": np.array(kvf)},
            n_gen,
            {},
            "test",
        )

    systems = {
        "model": system("model", 1, [1, 0, 1], [0.9, 0, 0.8]),
        "api": system("api", 2, [0.5, 1, 1], [0.3, 0.3, 0.5]),
    }
    spec = {"model": "model", "baselines": ["api"], "common_parse": {"Shared": "all"}}
    report = bootstrap._kvf_breakdown(systems, spec)
    assert "| api | +5.0 | +15.0 | +20.0 |" in report
    assert "### Shared (common sections: 1)" in report
    assert "- model KVF 0.800" in report


@pytest.mark.parametrize("count", [4, 6])
def test_paper_run_count_is_exact(tmp_path, count):
    path = tmp_path / "api.jsonl"
    path.write_text(
        "".join(
            json.dumps({"sample_id": "s0", "gen_id": i, "kvf": i / 10}) + "\n"
            for i in range(count)
        )
    )
    with pytest.raises(SystemExit, match="expected 5 generations"):
        bootstrap.load_scores(tmp_path, 1, generations={"api": 5})


def test_unlisted_system_and_duplicate_api_runs_are_rejected(tmp_path):
    path = tmp_path / "api.jsonl"
    path.write_text(
        "".join(
            json.dumps({"sample_id": "s0", "gen_id": i, "kvf": 0.5}) + "\n"
            for i in range(5)
        )
    )
    with pytest.raises(SystemExit, match="extra="):
        bootstrap.load_scores(tmp_path, 1, generations={"model": 1})
    with pytest.raises(SystemExit, match="identical scores"):
        bootstrap.load_scores(tmp_path, 1, generations={"api": 5})


def test_reference_order_overrides_physical_order(tmp_path):
    import hashlib

    ids = ["c", "a", "b"]
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    rows = [
        {"sample_id": sid, "gen_id": 0, "reference_index": i, "kvf": i / 2}
        for i, sid in enumerate(ids)
    ]

    def write(path, records):
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    write(tmp_path / "a.jsonl", rows[::-1])
    write(tmp_path / "b.jsonl", rows[1:] + rows[:1])
    systems = bootstrap.load_scores(tmp_path, 3, reference_order_sha256=digest)
    for system in systems.values():
        assert system.sample_ids == ids
        np.testing.assert_array_equal(system.vectors["kvf"], [0, 0.5, 1])
    write(
        tmp_path / "a.jsonl",
        [dict(r, reference_index=2 - i) for i, r in enumerate(rows)],
    )
    with pytest.raises(ValueError, match="reference order"):
        bootstrap.load_scores(tmp_path, 3, reference_order_sha256=digest)


def test_wrong_common_parse_count_blocks_report(tmp_path):
    _write_synthetic_run(tmp_path)
    config = tmp_path / "comparisons.yaml"
    cfg = yaml.safe_load(config.read_text())
    cfg["kvf_breakdown"] = {
        "model": "sys-a",
        "baselines": ["sys-b"],
        "common_parse": {"shared": "all"},
    }
    config.write_text(yaml.safe_dump(cfg))
    fixtures = tmp_path / "expected.yaml"
    expected = yaml.safe_load(fixtures.read_text())
    expected["common_parse_counts"] = {"shared": cfg["n_expected"] + 1}
    fixtures.write_text(yaml.safe_dump(expected))
    out = tmp_path / "out"
    assert (
        bootstrap.main(
            [
                "--scores-dir",
                str(tmp_path / "scores"),
                "--config",
                str(config),
                "--fixtures",
                str(fixtures),
                "--out",
                str(out),
            ]
        )
        == 1
    )
    assert not (out / "results.csv").exists()
