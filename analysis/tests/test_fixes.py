"""Tests for the fixer's changes (amendment v1.1). SYNTHETIC data only."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ai_pi  # noqa: E402
import synth  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return synth.generate(n=100, rho_true=0.4, seed=5, n_out_of_window=4)


def _copy(d):
    return {k: v.copy() for k, v in d.items()}


def test_null_mc_baseline_cluster_structure():
    """Fix 1: features and sim independent of outcomes, n=50 in ~17 target posts, 200 datasets."""
    rng = np.random.default_rng(7)
    wins, rb = [], []
    for rep in range(200):
        n = 50
        real = rng.poisson(rng.lognormal(1, 1, n)).astype(float)
        txt = [" ".join(["good"] * int(rng.random() < .3) + ["x"] * int(w)) for w in rng.integers(5, 40, n)]
        m = pd.DataFrame({"reply_text": txt, "real_eng": real, "sim_eng": rng.lognormal(0, 1, n),
                          "target_post_id": [f"T{i % 17}" for i in range(n)]})
        b = ai_pi.analysis_baseline(m, n_boot=200, seed=rep)
        wins.append(b["sim_beats_baseline"]); rb.append(b["baseline_rho"])
    assert np.mean(rb) > -0.12 and abs(np.mean(rb)) < 0.12, f"baseline null mean {np.mean(rb):.3f}"
    assert np.mean(wins) <= 0.05, f"null 'sim beats baseline' rate {np.mean(wins):.3f}"


def test_cv_weighted_matches_explicit_loop():
    rng = np.random.default_rng(0); n = 40
    X = np.column_stack([np.ones(n), rng.integers(5, 40, n), rng.normal(0, .05, n)]); y = rng.normal(size=n)
    folds = ai_pi.cv_fold_ids(n, 5, 3)
    P = ai_pi.cv_ols_predictions_weighted(X, y, np.ones((1, n)), folds)[0]
    acc = np.zeros(n)
    for r in range(3):
        for f in range(5):
            te = folds[r] == f; b, *_ = np.linalg.lstsq(X[~te], y[~te], rcond=None)
            acc[te] += X[te] @ b - (X[~te] @ b).mean()
    assert np.allclose(P, acc / 3, atol=1e-4)


def test_h3_reported_and_not_evaluable_rule(data):
    res = ai_pi.run_analysis(data, n_boot=100)
    h3 = res["H3"]
    assert h3["status"] == "evaluated" and h3["n_early"] >= 5 and h3["n_late"] >= 5 and 0 <= h3["p"] <= 1
    d = _copy(data); d["field"]["target_age_h"] = 10.0          # nobody replied early
    r2 = ai_pi.run_analysis(d, n_boot=50)["H3"]
    assert r2["status"] == "not evaluable" and r2["n_early"] == 0 and r2["p"] is None


def test_check_window_exclusion_listed_separately(data):
    res = ai_pi.run_analysis(data, n_boot=100)
    c = res["counts"]
    assert c["n_excluded_outside_check_window"] == 4 == len(c["outside_check_window_reply_ids"])
    assert not set(c["outside_check_window_reply_ids"]) & set(c["excluded_reply_ids"])
    d = _copy(data); d["field"].loc[d["field"].reply_id == c["outside_check_window_reply_ids"][0], "checked_utc"] = None
    c2 = ai_pi.run_analysis(d, n_boot=50)["counts"]
    assert c2["n_excluded_no_valid_check_time"] >= 1


def test_check_window_boundaries():
    f = pd.DataFrame({"reply_id": ["a", "b", "c", "d"], "posted_utc": ["2027-01-01T00:00:00+00:00"] * 4,
                      "checked_utc": ["2027-01-01T22:00:00+00:00", "2027-01-02T02:00:00+00:00",
                                      "2027-01-01T21:59:00+00:00", "2027-01-02T02:01:00+00:00"]})
    kept, out, none = ai_pi.split_check_window(f)
    assert kept.reply_id.tolist() == ["a", "b"] and out == ["c", "d"] and none == []


def test_schema_requires_parseable_checked_utc(data):
    f = data["field"].copy(); f.loc[0, "checked_utc"] = "not a time"
    with pytest.raises(ai_pi.SchemaError, match="checked_utc"):
        ai_pi.validate_schema(f, "field")


def test_synthetic_detected_by_prefix_without_sidecar(data):
    d = _copy(data)
    assert ai_pi.detect_synthetic(d)
    d2 = _copy(data); d2["field"]["reply_id"] = d2["field"]["reply_id"].str.replace("SYN_", "R_")
    d2["sim_replies"]["reply_id"] = d2["sim_replies"]["reply_id"].str.replace("SYN_", "R_")
    assert ai_pi.detect_synthetic(d2)                      # SYNTH_ target ids remain
    for k in ("field", "threads_real", "threads_sim", "diversity"):
        d2[k]["target_post_id"] = d2[k]["target_post_id"].str.replace("SYNTH_", "P_")
    assert not ai_pi.detect_synthetic(d2)
    assert ai_pi.run_analysis(data, n_boot=50)["synthetic"] is True


def test_threads_rank_cut_reported(data):
    k = ai_pi.fid_ks(data["threads_real"], data["threads_sim"])
    assert k["n_real_rows_dropped_rank_gt20"] == int((data["threads_real"].reply_rank > 20).sum()) > 0
    s = ai_pi.fid_sentiment(data["threads_real"], data["threads_sim"])
    assert s["n_sim_rows_dropped_rank_gt20"] > 0
    res = ai_pi.run_analysis(data, n_boot=50)
    assert res["counts"]["thread_rows_dropped_rank_gt20"]["real"] > 0


def test_blind_inconsistent_and_balance_warning(data):
    b = data["blind"][data["blind"].item_id < 40].copy()
    ai_pi.validate_schema(b, "blind")
    skew = b[(b.truth == "real") | (b.item_id % 4 == 1)]          # 20 real items vs 10 sim items
    with pytest.warns(UserWarning, match="unbalanced"):
        out = ai_pi.fid_blind(skew, n_boot=200)
    assert out["item_balance_ok"] is False and out["n_real_items"] == 20


def test_blind_pass_uses_item_bootstrap_upper_bound():
    rows = [{"item_id": i, "truth": "real" if i % 2 == 0 else "sim", "rater": f"R{r}",
             "guess": "real" if i % 2 == 0 else "sim"} for i in range(6) for r in range(30)]
    out = ai_pi.fid_blind(pd.DataFrame(rows), n_boot=500)       # accuracy 1.0 -> fails
    assert out["accuracy"] == 1.0 and out["pass"] is False
    # 6 items, half always judged right, half always wrong: accuracy 0.5 over 180 judgements, but only 6 items
    rows = [{"item_id": i, "truth": "real" if i % 2 == 0 else "sim", "rater": f"R{r}",
             "guess": ("real" if i % 2 == 0 else "sim") if i < 3 else ("sim" if i % 2 == 0 else "real")}
            for i in range(6) for r in range(30)]
    few = ai_pi.fid_blind(pd.DataFrame(rows), n_boot=1000)
    assert few["accuracy"] == 0.5 and few["pass"] is False
    lo, hi = few["wilson95_judgement_level"]
    assert few["ci95_item_bootstrap"][1] - few["ci95_item_bootstrap"][0] > 3 * (hi - lo)   # item-level, not judgement-level


def test_tone_requires_50_labelled_and_small_tvd():
    def mk(n_posts, per, seeds, probs):
        rng = np.random.default_rng(1); rows = []
        for t in range(n_posts):
            for s in range(seeds):
                for rk in range(1, per + 1):
                    rows.append({"target_post_id": f"T{t}", "seed": s, "reply_rank": rk, "likes": 1, "replies": 0,
                                 "minutes_after_post": 1.0, "sentiment": rng.choice(ai_pi.SENTIMENTS3, p=probs)})
        return pd.DataFrame(rows)
    pr = [0.35, 0.5, 0.15]
    real_big, sim_big = mk(5, 20, 1, pr).drop(columns="seed"), mk(5, 20, 5, pr)
    assert ai_pi.fid_sentiment(real_big, sim_big)["pass"] is True
    real_small, sim_small = mk(1, 10, 1, pr).drop(columns="seed"), mk(1, 10, 5, pr)
    small = ai_pi.fid_sentiment(real_small, sim_small)
    assert small["pass"] is False and small["enough_labelled"] is False
    far = ai_pi.fid_sentiment(real_big, mk(5, 20, 5, [0.1, 0.3, 0.6]))
    assert far["pass"] is False and far["tvd"] >= 0.15


def test_sim_schema_seed_count_warning(data):
    d = _copy(data); s = d["sim_replies"]
    d["sim_replies"] = s[~((s.reply_id == s.reply_id.iloc[0]) & (s.seed == 4))]
    with pytest.warns(UserWarning, match="seed count"):
        res = ai_pi.run_analysis(d, n_boot=50)
    assert res["counts"]["n_replies_not_5_seeds"] == 1


def test_missing_thread_files_not_evaluable(tmp_path, data):
    synth.write_dataset(data, tmp_path)
    (tmp_path / "threads_real.csv").unlink()
    loaded = ai_pi.load_inputs(tmp_path)
    res = ai_pi.run_analysis(loaded, n_boot=50)
    assert res["fidelity"]["ks"]["status"] == "not evaluable"
    assert res["fidelity"]["sentiment_chi2"]["status"] == "not evaluable"
    assert "B1_ks" in res["verdict"]["not_evaluable_behaviours"]


def test_cluster_bootstrap_wider_than_row_bootstrap_when_clustered():
    rng = np.random.default_rng(3)
    K, m = 12, 10
    cl = np.repeat(np.arange(K), m)
    shared = np.repeat(rng.normal(size=K), m)
    x = shared + 0.3 * rng.normal(size=K * m); y = shared + 0.3 * rng.normal(size=K * m)
    c = ai_pi.cluster_bootstrap_spearman(x, y, cl, 2000, seed=1)
    r = ai_pi.bootstrap_spearman(x, y, 2000, seed=1)
    assert c["n_clusters"] == K
    assert (c["ci95"][1] - c["ci95"][0]) > (r["ci95"][1] - r["ci95"][0])


def test_h1_rule_kill_flags_and_n_clusters(data):
    res = ai_pi.run_analysis(data, n_boot=300)
    h1 = res["H1"]["engagement"]
    assert h1["pass"] == (h1["ci95"][0] > 0) and "rho_ge_0_3" in h1 and h1["n_clusters"] > 1
    kf = res["kill_flags"]
    assert kf["C2_killed"] == (not h1["pass"])
    assert set(kf) >= {"C2_killed", "C3_killed", "baseline_not_beaten"}
    assert res["baseline"]["cv_refit_in_bootstrap"] is True and res["H2_C3"]["n_clusters"] == h1["n_clusters"]


def test_verdict_not_evaluable_small_n_or_few_behaviours(data):
    d = _copy(data); d["field"] = d["field"].iloc[:25].copy()
    d["sim_replies"] = d["sim_replies"][d["sim_replies"].reply_id.isin(d["field"].reply_id)]
    v = ai_pi.run_analysis(d, n_boot=50)["verdict"]
    assert v["overall"] == "not evaluable" and v["overall_pass"] is None
    d = _copy(data); d["threads_real"] = d["threads_real"].iloc[0:0]; d["diversity"] = d["diversity"].iloc[0:0]
    d["blind"] = d["blind"].iloc[0:0]
    v = ai_pi.run_analysis(d, n_boot=50)["verdict"]
    assert v["n_evaluable"] == 2 and v["overall"] == "not evaluable"


def test_no_response_counts_both_arms(data):
    t = ai_pi.run_analysis(data, n_boot=50)["fidelity"]["first_response_time"]
    assert "n_field_no_response" in t and "n_sim_no_response" in t
