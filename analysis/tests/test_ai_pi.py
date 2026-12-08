import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ai_pi  # noqa: E402
import synth  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return synth.generate(n=60, rho_true=0.4, seed=3)


# ---- schema validation ----
def test_schema_accepts_synthetic(data):
    for name, df in data.items():
        ai_pi.validate_schema(df, name)


def test_schema_missing_column(data):
    with pytest.raises(ai_pi.SchemaError, match="missing"):
        ai_pi.validate_schema(data["field"].drop(columns=["likes"]), "field")


def test_schema_bad_enum(data):
    f = data["field"].copy(); f.loc[0, "angle"] = "Meme"
    with pytest.raises(ai_pi.SchemaError, match="angle"):
        ai_pi.validate_schema(f, "field")


def test_schema_non_numeric_and_negative(data):
    f = data["field"].copy(); f["likes"] = f["likes"].astype(object); f.loc[0, "likes"] = "abc"
    with pytest.raises(ai_pi.SchemaError, match="non-numeric"):
        ai_pi.validate_schema(f, "field")
    f = data["field"].copy(); f.loc[0, "likes"] = -1
    with pytest.raises(ai_pi.SchemaError, match="negative"):
        ai_pi.validate_schema(f, "field")


def test_schema_duplicate_reply_id(data):
    f = data["field"].copy(); f.loc[1, "reply_id"] = f.loc[0, "reply_id"]
    with pytest.raises(ai_pi.SchemaError, match="duplicate"):
        ai_pi.validate_schema(f, "field")


def test_anon_files_reject_text_columns(data):
    t = data["threads_real"].copy(); t["reply_text"] = "x"
    with pytest.raises(ai_pi.SchemaError, match="forbidden"):
        ai_pi.validate_schema(t, "threads_real")


# ---- exclusion counting ----
def test_exclusion_counting_and_no_imputation(data):
    f = data["field"].copy()
    f.loc[[0, 1, 2], "views"] = np.nan
    f.loc[3, "reposts"] = np.nan
    inc, ids = ai_pi.split_complete(f)
    orig_missing = f[ai_pi.OUTCOME_COLS].isna().any(axis=1).sum()
    assert len(ids) == orig_missing >= 4
    assert len(inc) == len(f) - len(ids)
    assert not inc[ai_pi.OUTCOME_COLS].isna().any().any()
    d = dict(data); d["field"] = f
    res = ai_pi.run_analysis(d, n_boot=200)
    assert res["counts"]["n_excluded_no_24h_data"] == len(ids)
    assert res["counts"]["n_analysed"] == len(inc)
    assert set(res["counts"]["excluded_reply_ids"]) == set(ids)


# ---- bootstrap reproducibility ----
def test_bootstrap_reproducible_fixed_seed():
    rng = np.random.default_rng(0)
    x = rng.normal(size=80); y = x + rng.normal(size=80)
    a = ai_pi.bootstrap_spearman(x, y, 500, seed=5)
    b = ai_pi.bootstrap_spearman(x, y, 500, seed=5)
    c = ai_pi.bootstrap_spearman(x, y, 500, seed=6)
    assert a == b
    assert a["ci95"] != c["ci95"]
    assert a["ci95"][0] < a["rho"] < a["ci95"][1]


def test_row_spearman_matches_scipy():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 10, size=40).astype(float); y = rng.integers(0, 10, size=40).astype(float)
    assert ai_pi.spearman(x, y) == pytest.approx(stats.spearmanr(x, y)[0], abs=1e-12)


def test_full_pipeline_reproducible(data):
    r1 = ai_pi.run_analysis(data, n_boot=300)
    r2 = ai_pi.run_analysis(data, n_boot=300)
    for k in ("H1", "H2_C3", "baseline", "C4", "H4", "fidelity", "verdict"):
        assert r1[k] == r2[k]


# ---- KS and Wilson against known values ----
def test_ks_known_values():
    assert ai_pi.ks_distance([1, 2, 3], [1, 2, 3]) == 0.0
    assert ai_pi.ks_distance([1, 2, 3], [10, 11, 12]) == 1.0
    assert ai_pi.ks_distance([1, 2], [1.5, 3]) == pytest.approx(0.5)
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=200), rng.normal(0.5, 1, 150)
    assert ai_pi.ks_distance(a, b) == pytest.approx(stats.ks_2samp(a, b).statistic, abs=1e-12)


def test_wilson_known_values():
    lo, hi = ai_pi.wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=5e-4) and hi == pytest.approx(0.5962, abs=5e-4)
    lo, hi = ai_pi.wilson_ci(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=5e-4)
    lo, hi = ai_pi.wilson_ci(10, 10)
    assert hi == pytest.approx(1.0, abs=1e-12) and lo == pytest.approx(0.7225, abs=5e-4)
    assert all(math.isnan(v) for v in ai_pi.wilson_ci(0, 0))


def test_engagement_formula():
    assert ai_pi.engagement(3, 2, 1) == 14.0


# ---- no field outcomes inside any simulation input ----
def test_simulate_replies_signature_has_no_outcome_inputs():
    params = set(inspect.signature(synth.simulate_replies).parameters)
    assert params == {"reply_ids", "perceived_quality", "n_seeds", "rng"}
    assert not params & (set(ai_pi.OUTCOME_COLS) | {"target_views", "target_replies", "reply_text"})


def test_sim_output_independent_of_real_outcomes():
    a = synth.generate(n=50, rho_true=0.5, seed=11, core_only=True, real_noise_scale=1.0)
    b = synth.generate(n=50, rho_true=0.5, seed=11, core_only=True, real_noise_scale=3.0)
    assert not a["field"]["likes"].equals(b["field"]["likes"])      # real outcomes differ
    pd.testing.assert_frame_equal(a["sim_replies"], b["sim_replies"])  # simulation unchanged


def test_sim_table_with_outcome_column_rejected(data):
    s = data["sim_replies"].copy(); s["likes"] = 1
    with pytest.raises(ai_pi.SchemaError, match="leakage"):
        ai_pi.validate_sim_input_no_outcomes(s)
    d = dict(data); d["sim_replies"] = s
    with pytest.raises(ai_pi.SchemaError):
        ai_pi.run_analysis(d, n_boot=50)


def test_synthetic_marking(tmp_path, data):
    synth.write_dataset(data, tmp_path)
    assert (tmp_path / "SYNTHETIC.txt").exists()
    loaded = ai_pi.load_inputs(tmp_path)
    assert loaded["synthetic"] is True
    assert data["field"].reply_id.str.startswith("SYN_").all()


def test_verdict_logic(data):
    res = ai_pi.run_analysis(data, n_boot=200)
    v = res["verdict"]
    assert v["n_total"] == 6 and v["n_pass"] == sum(v["behaviours"].values())
    assert v["overall_pass"] == (v["n_pass"] >= 4)
