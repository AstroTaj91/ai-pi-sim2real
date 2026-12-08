"""Independent audit tests (Operation Zeus auditor). Each test targets one defect and fails on the
code as audited; it should pass once the defect is fixed. Only SYNTHETIC data is used."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ai_pi  # noqa: E402
import synth  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return synth.generate(n=60, rho_true=0.4, seed=3)


def _copy(d):
    return {k: v.copy() for k, v in d.items()}


# ---------------------------------------------------------------------------
# D1 (integrity): leave-one-out baseline is biased downward under the null, so
# "sim beats baseline" fires far above its nominal rate when nothing predicts anything.
# ---------------------------------------------------------------------------
def test_audit_baseline_null_false_win_rate():
    rng = np.random.default_rng(1)
    wins, brs = [], []
    for rep in range(200):
        n = 50
        real = rng.poisson(rng.lognormal(1, 1, n)).astype(float)
        words = rng.integers(5, 40, n)
        txt = [" ".join(["good"] * int(rng.random() < .3) + ["x"] * int(w)) for w in words]
        sim = rng.lognormal(0, 1, n)          # independent of real
        m = pd.DataFrame({"reply_text": txt, "real_eng": real, "sim_eng": sim})
        b = ai_pi.analysis_baseline(m, n_boot=300, seed=rep)
        wins.append(b["sim_beats_baseline"]); brs.append(b["baseline_rho"])
    brs = np.asarray(brs, float)
    # a one-sided 2.5% decision should not fire in >8% of global-null datasets
    assert np.mean(wins) <= 0.08, f"null false 'sim beats baseline' rate {np.mean(wins):.2f}"
    assert np.nanmean(brs) > -0.08, f"null baseline rho biased: mean {np.nanmean(brs):.3f}"


# ---------------------------------------------------------------------------
# D2 (pre-registration): H3 (replies within 30 min of the target post earn more views) is
# pre-registered but not analysed anywhere.
# ---------------------------------------------------------------------------
def test_audit_h3_timing_hypothesis_reported(data):
    res = ai_pi.run_analysis(data, n_boot=100)
    assert any(k.upper().startswith("H3") for k in res), "pre-registered H3 missing from results"


# ---------------------------------------------------------------------------
# D3 (statistics): chi-square scaling divides sim counts by the GLOBAL number of distinct seed
# labels; relabelling seeds per post (same data) changes the p-value and the verdict input.
# ---------------------------------------------------------------------------
def test_audit_sentiment_chi2_invariant_to_seed_labels(data):
    ts = data["threads_sim"].copy()
    codes = {p: i for i, p in enumerate(sorted(ts.target_post_id.unique()))}
    ts2 = ts.copy()
    ts2["seed"] = ts2["seed"] + 5 * ts2["target_post_id"].map(codes)   # seeds 0-4 per post, relabelled
    a = ai_pi.fid_sentiment(data["threads_real"], ts)
    b = ai_pi.fid_sentiment(data["threads_real"], ts2)
    assert a["p"] == pytest.approx(b["p"], rel=1e-9)


# ---------------------------------------------------------------------------
# D4 (correctness): thread statistics are pre-registered on the first 20 public replies;
# ranks > 20 are used.
# ---------------------------------------------------------------------------
def test_audit_threads_limited_to_first_20(data):
    tr = data["threads_real"]
    ts = data["threads_sim"]
    cut_r, cut_s = tr[tr.reply_rank <= 20], ts[ts.reply_rank <= 20]
    full = ai_pi.fid_ks(tr, ts)
    first20 = ai_pi.fid_ks(cut_r, cut_s)
    assert full["ks"] == pytest.approx(first20["ks"]) and full["n_real"] == first20["n_real"]


# ---------------------------------------------------------------------------
# D5 (schema): blind.csv with contradictory truth labels for one item is accepted.
# ---------------------------------------------------------------------------
def test_audit_blind_rejects_inconsistent_truth(data):
    b = data["blind"].copy()
    b.loc[1, "truth"] = "sim" if b.loc[1, "truth"] == "real" else "real"   # item 0 now both real and sim
    with pytest.raises(ai_pi.SchemaError):
        ai_pi.validate_schema(b, "blind")


# ---------------------------------------------------------------------------
# D6 (schema): duplicate (reply_id, seed) rows in sim_replies are accepted and shift medians.
# ---------------------------------------------------------------------------
def test_audit_sim_rejects_duplicate_reply_seed(data):
    s = pd.concat([data["sim_replies"], data["sim_replies"].iloc[[0]]], ignore_index=True)
    with pytest.raises(ai_pi.SchemaError):
        ai_pi.validate_schema(s, "sim_replies")


# ---------------------------------------------------------------------------
# D7 (integrity): synthetic data loses its SYNTHETIC flag if SYNTHETIC.txt is not copied with it,
# although every id carries the SYN_/SYNTH_ prefix.
# ---------------------------------------------------------------------------
def test_audit_synthetic_detected_without_sidecar(tmp_path, data):
    synth.write_dataset(data, tmp_path)
    os.remove(tmp_path / "SYNTHETIC.txt")
    try:
        loaded = ai_pi.load_inputs(tmp_path)
    except ai_pi.SchemaError:
        return  # refusing is an acceptable fix
    assert loaded["synthetic"] is True


# ---------------------------------------------------------------------------
# D8 (robustness): an empty thread file crashes with a raw scipy ValueError instead of a
# SchemaError or a recorded "not evaluable" result.
# ---------------------------------------------------------------------------
def test_audit_empty_threads_sim_handled(data):
    d = _copy(data)
    d["threads_sim"] = d["threads_sim"].iloc[0:0]
    try:
        res = ai_pi.run_analysis(d, n_boot=50)
    except ai_pi.SchemaError:
        return
    assert res["fidelity"]["sentiment_chi2"]["pass"] is False


# ---------------------------------------------------------------------------
# D9 (pre-registration): outcomes must be read at 24 h +/- 2 h and replies "without a 24 h check"
# excluded; the field schema has no check-time column, so the window cannot be enforced.
# ---------------------------------------------------------------------------
def test_audit_field_schema_records_check_time():
    assert any("check" in c for c in ai_pi.SCHEMAS["field"]["required"]), \
        "no column records when the 24 h check was made"
