"""Analysis pipeline for "AI PIs: Can 500 Simulated Agents Predict Real Engagement?".

Pure functions (no plotting). The simulator is referred to only as "Hook Lab".
See SCHEMA.md for input file definitions and the exact metric definitions.
"""
from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------
# Constants (pre-registered)
# ----------------------------------------------------------------------------
BOOT_N = 10_000
BOOT_SEED = 20261208
N_AGENTS = 500
KS_PASS = 0.2
TIME_RATIO_PASS = (0.5, 2.0)
CHI2_P_PASS = 0.05
DIVERSITY_PASS = 0.8
BLIND_PASS = 0.60
H1_RHO_PASS = 0.3            # amendment v1.1: smallest effect of interest (descriptive flag), NOT the pass rule
VERDICT_MIN_PASS = 4
# --- amendment v1.1 constants ---
TVD_PASS = 0.15               # tone: total variation distance between real and sim sentiment shares
MIN_LABELLED = 50             # tone: labelled replies required in each arm
BLIND_UPPER_PASS = 0.65       # blind test: upper bound of the item-bootstrap 95% CI on accuracy
BLIND_BALANCE = (0.4, 0.6)    # warn if the real share of blind items is outside this range
MIN_ANALYSED = 30             # verdict not evaluable below this many analysed replies
MIN_EVALUABLE = 4             # ... or below this many evaluable behaviours
CHECK_WINDOW_H = (22.0, 26.0) # hours after posted_utc within which checked_utc must fall
EARLY_H = 0.5                 # H3 split on target_age_h
H3_MIN_GROUP = 5
THREAD_MAX_RANK = 20          # thread statistics use only reply_rank <= 20
EXPECTED_SEEDS = 5
CV_FOLDS, CV_REPEATS, CV_SEED = 5, 20, 20261209
ANGLES = ["Insight", "Visual", "One-liner", "Math"]
SENTIMENTS3 = ["Positive", "Neutral", "Negative"]

OUTCOME_COLS = ["views", "likes", "replies_to_us", "reposts"]

SCHEMAS = {
    "field": {
        "required": ["reply_id", "posted_utc", "target", "target_post_id", "angle", "reply_text",
                     "target_age_h", "target_views", "target_replies", "views", "likes",
                     "replies_to_us", "reposts", "author_engaged", "sentiment", "first_response_min",
                     "checked_utc"],
        "numeric": ["target_age_h", "target_views", "target_replies", "views", "likes",
                    "replies_to_us", "reposts", "first_response_min"],
        "enums": {"angle": ANGLES, "author_engaged": ["No", "Liked", "Replied"],
                  "sentiment": ["Positive", "Neutral", "Negative", "None yet"]},
        "nonnull": ["reply_id", "target_post_id", "angle", "reply_text", "target_age_h", "target_views"],
        "unique": ["reply_id"],
    },
    "sim_replies": {
        "required": ["reply_id", "seed", "sim_likes", "sim_replies", "sim_reposts", "sim_first_response_min"],
        "numeric": ["seed", "sim_likes", "sim_replies", "sim_reposts", "sim_first_response_min"],
        "nonnull": ["reply_id", "seed", "sim_likes", "sim_replies", "sim_reposts"],
        "unique_together": [["reply_id", "seed"]],
    },
    "threads_real": {
        "required": ["target_post_id", "reply_rank", "likes", "replies", "minutes_after_post", "sentiment"],
        "numeric": ["reply_rank", "likes", "replies", "minutes_after_post"],
        "enums": {"sentiment": SENTIMENTS3},
        "nonnull": ["target_post_id", "likes", "replies"],
    },
    "threads_sim": {
        "required": ["target_post_id", "seed", "reply_rank", "likes", "replies", "minutes_after_post", "sentiment"],
        "numeric": ["seed", "reply_rank", "likes", "replies", "minutes_after_post"],
        "enums": {"sentiment": SENTIMENTS3},
        "nonnull": ["target_post_id", "seed", "likes", "replies"],
    },
    "diversity": {
        "required": ["target_post_id", "source", "embed_spread", "distinct2"],
        "numeric": ["embed_spread", "distinct2"],
        "enums": {"source": ["real", "sim"]},
        "nonnull": ["target_post_id", "source", "embed_spread", "distinct2"],
    },
    "blind": {
        "required": ["item_id", "truth", "rater", "guess"],
        "numeric": [],
        "enums": {"truth": ["real", "sim"], "guess": ["real", "sim"]},
        "nonnull": ["item_id", "truth", "rater", "guess"],
    },
}
# Columns that would imply stored text or handles in the anonymous files.
FORBIDDEN_IN_ANON = {"text", "reply_text", "handle", "author", "username", "screen_name", "target"}
ANON_FILES = {"threads_real", "threads_sim", "diversity", "blind"}
# Only these columns may appear in the simulation input/output table (no field outcomes).
SIM_ALLOWED_COLS = set(SCHEMAS["sim_replies"]["required"])


class SchemaError(ValueError):
    pass


def validate_schema(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Validate a frame against SCHEMAS[name]; returns a copy with numeric columns coerced."""
    if name not in SCHEMAS:
        raise SchemaError(f"unknown table {name}")
    spec = SCHEMAS[name]
    missing = [c for c in spec["required"] if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}")
    if name in ANON_FILES:
        bad = FORBIDDEN_IN_ANON & set(df.columns)
        if bad:
            raise SchemaError(f"{name}: forbidden text/handle columns present {sorted(bad)}")
    out = df.copy()
    for c in spec["numeric"]:
        coerced = pd.to_numeric(out[c], errors="coerce")
        bad = coerced.isna() & out[c].notna() & (out[c].astype(str).str.strip() != "")
        if bad.any():
            raise SchemaError(f"{name}.{c}: non-numeric values e.g. {out.loc[bad, c].iloc[0]!r}")
        out[c] = coerced.astype(float)
    for c, allowed in spec.get("enums", {}).items():
        vals = out[c].dropna()
        bad = ~vals.isin(allowed)
        if bad.any():
            raise SchemaError(f"{name}.{c}: value {vals[bad].iloc[0]!r} not in {allowed}")
    for c in spec.get("nonnull", []):
        if out[c].isna().any():
            raise SchemaError(f"{name}.{c}: null values not allowed")
    for c in spec.get("unique", []):
        if out[c].duplicated().any():
            raise SchemaError(f"{name}.{c}: duplicate values")
    for cols in spec.get("unique_together", []):
        if out.duplicated(subset=cols).any():
            raise SchemaError(f"{name}: duplicate rows for {cols}")
    if name == "blind":
        conflict = out.groupby("item_id")["truth"].nunique()
        if (conflict > 1).any():
            raise SchemaError(f"blind: conflicting truth labels for item_id {conflict[conflict > 1].index.tolist()[:5]}")
    if name == "field" and "checked_utc" in out.columns:
        s = out["checked_utc"].dropna()
        s = s[s.astype(str).str.strip() != ""]
        if len(s) and pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601").isna().any():
            raise SchemaError("field.checked_utc: unparseable ISO datetime")
    for c in spec["numeric"]:
        if c in ("target_age_h", "target_views", "views", "likes", "replies_to_us", "reposts",
                 "sim_likes", "sim_replies", "sim_reposts", "replies", "target_replies"):
            if (out[c].dropna() < 0).any():
                raise SchemaError(f"{name}.{c}: negative values")
    return out


def validate_sim_input_no_outcomes(sim_df: pd.DataFrame) -> None:
    """The simulation table may not carry any field outcome (or text) column."""
    extra = set(sim_df.columns) - SIM_ALLOWED_COLS
    if extra:
        raise SchemaError(f"sim table has non-simulation columns (possible outcome leakage): {sorted(extra)}")


# ----------------------------------------------------------------------------
# Engagement, exclusions, aggregation
# ----------------------------------------------------------------------------
def engagement(likes, replies, reposts=0):
    """likes + 5*replies + reposts."""
    return np.asarray(likes, float) + 5.0 * np.asarray(replies, float) + np.asarray(reposts, float)


def split_complete(field: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Replies with any missing 24 h outcome are excluded (never imputed). Returns (included, excluded_ids)."""
    miss = field[OUTCOME_COLS].isna().any(axis=1)
    return field.loc[~miss].copy(), field.loc[miss, "reply_id"].astype(str).tolist()


def check_hours(df: pd.DataFrame) -> pd.Series:
    """Hours between posted_utc and checked_utc (NaN if either is missing or unparseable)."""
    if "checked_utc" not in df.columns or "posted_utc" not in df.columns:
        return pd.Series(np.nan, index=df.index)
    p = pd.to_datetime(df["posted_utc"], utc=True, errors="coerce", format="ISO8601")
    c = pd.to_datetime(df["checked_utc"], utc=True, errors="coerce", format="ISO8601")
    return (c - p).dt.total_seconds() / 3600.0


def split_check_window(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Exclude replies whose outcome check was not 22 to 26 h after posting.
    Returns (kept, outside_window_ids, no_valid_check_time_ids)."""
    h = check_hours(df)
    no_time = h.isna()
    outside = (~no_time) & ((h < CHECK_WINDOW_H[0]) | (h > CHECK_WINDOW_H[1]))
    keep = ~no_time & ~outside
    return (df.loc[keep].copy(), df.loc[outside, "reply_id"].astype(str).tolist(),
            df.loc[no_time, "reply_id"].astype(str).tolist())


def sim_per_reply(sim: pd.DataFrame) -> pd.DataFrame:
    """Median over seeds of simulated engagement and likes per reply_id."""
    validate_sim_input_no_outcomes(sim)
    s = sim.copy()
    s["sim_eng"] = engagement(s.sim_likes, s.sim_replies, s.sim_reposts)
    g = s.groupby("reply_id")
    return pd.DataFrame({"sim_eng": g["sim_eng"].median(), "sim_likes": g["sim_likes"].median(),
                         "n_seeds": g["seed"].nunique()}).reset_index()


def detect_synthetic(data: dict, data_dir=None) -> bool:
    """SYNTHETIC if SYNTHETIC.txt exists, or any reply_id starts with SYN_, or any target_post_id with SYNTH_."""
    if data_dir is not None and (Path(data_dir) / "SYNTHETIC.txt").exists():
        return True
    if data.get("synthetic"):
        return True
    for name in ("field", "sim_replies"):
        df = data.get(name)
        if df is not None and "reply_id" in df.columns and df["reply_id"].astype(str).str.startswith("SYN_").any():
            return True
    for name in ("field", "threads_real", "threads_sim", "diversity"):
        df = data.get(name)
        if df is not None and "target_post_id" in df.columns and \
                df["target_post_id"].astype(str).str.startswith("SYNTH_").any():
            return True
    return False


# ----------------------------------------------------------------------------
# Statistics helpers
# ----------------------------------------------------------------------------
def _rank_rows(a: np.ndarray) -> np.ndarray:
    return stats.rankdata(a, axis=1)


def row_spearman(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Spearman rho for each row pair of 2-D arrays (NaN for constant rows)."""
    rx, ry = _rank_rows(X), _rank_rows(Y)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    num = (rx * ry).sum(axis=1)
    den = np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(row_spearman(x[None, :], y[None, :])[0])


def _sp(x: np.ndarray, y: np.ndarray) -> float:
    """Fast 1-D Spearman (NaN when either side is constant)."""
    rx = stats.rankdata(x); ry = stats.rankdata(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def boot_indices(n: int, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def cluster_boot_indices(clusters, n_boot: int = BOOT_N, seed: int = BOOT_SEED, n: int | None = None):
    """Cluster bootstrap: resample clusters (target posts) with replacement, keeping all their replies.
    clusters=None means every row is its own cluster. Returns (list of row-index arrays, n_clusters)."""
    codes = np.arange(n) if clusters is None else pd.factorize(pd.Series(clusters).astype(str))[0]
    K = int(codes.max()) + 1 if len(codes) else 0
    rows = [np.flatnonzero(codes == k) for k in range(K)]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, K, size=(n_boot, K))
    return [np.concatenate([rows[k] for k in d]) for d in draws], K


def pct_ci(vals: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return (float("nan"), float("nan"))
    a = (1 - level) / 2
    return (float(np.percentile(v, 100 * a)), float(np.percentile(v, 100 * (1 - a))))


def bootstrap_spearman(x, y, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """Plain row bootstrap (kept for exchangeable data); the analysis uses cluster_bootstrap_spearman."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = boot_indices(len(x), n_boot, seed)
    boots = row_spearman(x[idx], y[idx])
    lo, hi = pct_ci(boots)
    return {"rho": spearman(x, y), "ci95": [lo, hi], "n": int(len(x)), "n_boot": int(n_boot), "seed": int(seed)}


def cluster_bootstrap_spearman(x, y, clusters=None, n_boot: int = BOOT_N, seed: int = BOOT_SEED, boot=None) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx, K = boot if boot is not None else cluster_boot_indices(clusters, n_boot, seed, n=len(x))
    boots = np.array([_sp(x[i], y[i]) for i in idx])
    lo, hi = pct_ci(boots)
    return {"rho": spearman(x, y), "ci95": [lo, hi], "n": int(len(x)), "n_clusters": int(K),
            "n_boot": int(len(idx)), "seed": int(seed), "bootstrap": "cluster (target post)"}


def ks_distance(a, b) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (max ECDF distance)."""
    a = np.sort(np.asarray(a, float)); b = np.sort(np.asarray(b, float))
    allv = np.concatenate([a, b])
    fa = np.searchsorted(a, allv, side="right") / len(a)
    fb = np.searchsorted(b, allv, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def ols_fit_resid(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, y - X @ beta


# ----------------------------------------------------------------------------
# Baseline sentiment lexicon (documented in SCHEMA.md)
# ----------------------------------------------------------------------------
POS_WORDS = frozenset("""good great love loved amazing excellent nice helpful brilliant best clear
useful insightful win wins right agree true beautiful elegant fun cool smart strong thanks thank
exactly interesting impressive""".split())
NEG_WORDS = frozenset("""bad wrong terrible hate hated awful worse worst useless stupid fail fails
false broken boring weak confusing doubt unlikely nonsense never poor ugly lame sad overrated
misleading""".split())
_WORD_RE = re.compile(r"[A-Za-z']+")


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(str(text))]


def word_count(text: str) -> int:
    return len(tokenize(text))


def sentiment_score(text: str) -> float:
    """(#positive - #negative lexicon hits) / max(1, #words)."""
    toks = tokenize(text)
    if not toks:
        return 0.0
    pos = sum(t in POS_WORDS for t in toks)
    neg = sum(t in NEG_WORDS for t in toks)
    return (pos - neg) / len(toks)


def cv_fold_ids(n: int, n_splits: int = CV_FOLDS, n_repeats: int = CV_REPEATS, seed: int = CV_SEED) -> np.ndarray:
    """(n_repeats, n) fold labels; each repeat shuffles the rows into n_splits folds (fixed seed)."""
    k = min(n_splits, n)
    rng = np.random.default_rng(seed)
    folds = np.empty((n_repeats, n), dtype=int)
    for r in range(n_repeats):
        for f, ix in enumerate(np.array_split(rng.permutation(n), k)):
            folds[r, ix] = f
    return folds


def cv_ols_predictions_weighted(X: np.ndarray, y: np.ndarray, W: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Repeated k-fold cross-validated OLS predictions for many weighted copies of the data at once.

    X (n, p) with an intercept first column; y (n,); W (B, n) non-negative row weights (B=1, all ones, gives the plain
    estimate; bootstrap resamples pass multiplicity counts); folds (R, n) fold labels shared by all copies, so every
    copy of a row sits in the same fold (no train/test leakage under resampling). For each repeat and fold the OLS slopes
    are fitted on the other folds only (closed form from weighted sufficient statistics); the prediction for a held-out
    row is its deviation from the training-fold mean, (z - zbar_train) . beta (= yhat - ybar_train). Dropping the
    per-fold mean matters: otherwise held-out y_i is anti-correlated with the training mean and the pooled correlation is
    strongly negative under the null. Predictions are averaged over repeats. Returns (B, n)."""
    n, p = X.shape
    Z = X[:, 1:]
    R = folds.shape[0]
    k = int(folds.max()) + 1
    A = np.zeros((n, R * k))
    for r in range(R):
        for f in range(k):
            A[:, r * k + f] = (folds[r] != f)
    S0 = W @ A
    with np.errstate(invalid="ignore", divide="ignore"):
        zbar = np.stack([(W @ (A * Z[:, [j]])) / S0 for j in range(p - 1)], axis=-1)       # (B, Rk, p-1)
        ybar = (W @ (A * y[:, None])) / S0
        C = np.empty(S0.shape + (p - 1, p - 1)); c = np.empty(S0.shape + (p - 1,))
        for j in range(p - 1):
            c[..., j] = W @ (A * (Z[:, j] * y)[:, None]) - S0 * zbar[..., j] * ybar
            for l in range(j, p - 1):
                v = W @ (A * (Z[:, j] * Z[:, l])[:, None]) - S0 * zbar[..., j] * zbar[..., l]
                C[..., j, l] = v; C[..., l, j] = v
        tr = np.trace(C, axis1=-2, axis2=-1)[..., None, None]
        C = C + 1e-10 * (tr + 1e-12) * np.eye(p - 1)
        beta = np.linalg.solve(C, c[..., None])[..., 0]                                       # (B, Rk, p-1)
    rf = (np.arange(R)[:, None] * k + folds)                                                 # (R, n)
    zb = zbar[:, rf, :]                                                                      # (B, R, n, p-1)
    bt = beta[:, rf, :]
    pred = ((Z[None, None] - zb) * bt).sum(-1)                                               # (B, R, n)
    return pred.mean(axis=1)


# ----------------------------------------------------------------------------
# Analyses
# ----------------------------------------------------------------------------
def _clusters(merged: pd.DataFrame):
    return merged["target_post_id"].values if "target_post_id" in merged.columns else None


def _boot_for(merged, n_boot, seed):
    return cluster_boot_indices(_clusters(merged), n_boot, seed, n=len(merged))


def analysis_h1(merged: pd.DataFrame, n_boot=BOOT_N, seed=BOOT_SEED, boot=None) -> dict:
    """merged has real_eng, real_likes, sim_eng, sim_likes (one row per included reply).
    Cluster bootstrap over target posts. Pass rule (v1.1): lower 95% bound of rho > 0."""
    boot = boot if boot is not None else _boot_for(merged, n_boot, seed)
    main = cluster_bootstrap_spearman(merged.sim_eng.values, merged.real_eng.values, n_boot=n_boot, seed=seed, boot=boot)
    likes = cluster_bootstrap_spearman(merged.sim_likes.values, merged.real_likes.values, n_boot=n_boot, seed=seed, boot=boot)
    for d in (main, likes):
        lo = d["ci95"][0]
        d["pass"] = bool(np.isfinite(lo) and lo > 0)
        d["rho_ge_0_3"] = bool(np.isfinite(d["rho"]) and d["rho"] >= H1_RHO_PASS)
    return {"engagement": main, "likes_only": likes, "smallest_effect_of_interest": H1_RHO_PASS,
            "rule": "pass if cluster-bootstrap 95% lower bound of rho > 0; rho >= 0.3 is a descriptive flag"}


def analysis_h2(merged: pd.DataFrame, n_boot=BOOT_N, seed=BOOT_SEED, boot=None) -> dict:
    """Regress log1p(real eng) on log1p(target_views) and target_age_h; Spearman(resid, sim_eng).
    The regression is refit inside every (cluster) bootstrap resample."""
    y = np.log1p(merged.real_eng.values.astype(float))
    X = np.column_stack([np.ones(len(y)), np.log1p(merged.target_views.values.astype(float)),
                         merged.target_age_h.values.astype(float)])
    sim = merged.sim_eng.values.astype(float)
    beta, resid = ols_fit_resid(X, y)
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else float("nan")
    rho = spearman(resid, sim)
    idx, K = boot if boot is not None else _boot_for(merged, n_boot, seed)
    boots = np.empty(len(idx))
    for b, i in enumerate(idx):
        _, rb = ols_fit_resid(X[i], y[i])
        boots[b] = _sp(rb, sim[i])
    lo, hi = pct_ci(boots)
    return {"rho_resid_vs_sim": rho, "ci95": [lo, hi], "n": int(len(y)), "n_clusters": int(K),
            "coef_intercept": float(beta[0]), "coef_log1p_target_views": float(beta[1]),
            "coef_target_age_h": float(beta[2]), "r2": float(r2), "n_boot": int(len(idx)), "seed": int(seed),
            "bootstrap": "cluster (target post)"}


def analysis_baseline(merged: pd.DataFrame, n_boot=BOOT_N, seed=BOOT_SEED, boot=None, chunk: int = 250) -> dict:
    """Baseline: 5-fold CV (repeated 20x, fixed seed) OLS of log1p(real eng) on word count + lexicon sentiment.
    Out-of-fold predictions are averaged over repeats, then correlated (Spearman) with real engagement.
    The CV is REFIT inside every cluster-bootstrap resample (closed-form weighted fits, folds assigned on the original
    rows so duplicated rows never straddle train and test), so the CI of rho_sim - rho_baseline reflects the baseline's
    own estimation noise."""
    words = merged.reply_text.map(word_count).values.astype(float)
    sent = merged.reply_text.map(sentiment_score).values.astype(float)
    real = merged.real_eng.values.astype(float)
    sim = merged.sim_eng.values.astype(float)
    n = len(real)
    X = np.column_stack([np.ones(n), words, sent])
    ylog = np.log1p(real)
    folds = cv_fold_ids(n)
    pred = cv_ols_predictions_weighted(X, ylog, np.ones((1, n)), folds)[0] if n >= 6 else np.full(n, np.nan)
    idx, K = boot if boot is not None else _boot_for(merged, n_boot, seed)
    rb = np.full(len(idx), np.nan); rs = np.full(len(idx), np.nan)
    if n >= 6:
        for s0 in range(0, len(idx), chunk):
            sub = idx[s0:s0 + chunk]
            Wc = np.stack([np.bincount(i, minlength=n) for i in sub]).astype(float)
            P = cv_ols_predictions_weighted(X, ylog, Wc, folds)
            for j, i in enumerate(sub):
                rb[s0 + j] = _sp(P[j][i], real[i])
                rs[s0 + j] = _sp(sim[i], real[i])
    diff = rs - rb
    lo, hi = pct_ci(diff)
    rho_b, rho_s = spearman(pred, real), spearman(sim, real)
    return {"baseline_rho": rho_b, "baseline_ci95": list(pct_ci(rb)), "sim_rho": rho_s,
            "rho_diff_sim_minus_baseline": rho_s - rho_b, "diff_ci95": [lo, hi],
            "sim_beats_baseline": bool(np.isfinite(lo) and lo > 0), "n": int(n), "n_clusters": int(K),
            "baseline": f"{CV_FOLDS}-fold CV x{CV_REPEATS} OLS of log1p(real engagement) on word count and lexicon sentiment",
            "cv_refit_in_bootstrap": True, "cv_seed": CV_SEED}


def analysis_h3(inc: pd.DataFrame) -> dict:
    """H3: replies posted at target_age_h <= 0.5 earn more views than later ones. One-sided Mann-Whitney U."""
    early = inc.loc[inc.target_age_h <= EARLY_H, "views"].astype(float).values
    late = inc.loc[inc.target_age_h > EARLY_H, "views"].astype(float).values
    out = {"test": "Mann-Whitney U, one-sided (early > late)", "split_h": EARLY_H,
           "n_early": int(len(early)), "n_late": int(len(late)),
           "median_views_early": _f(np.median(early)) if len(early) else None,
           "median_views_late": _f(np.median(late)) if len(late) else None}
    if len(early) < H3_MIN_GROUP or len(late) < H3_MIN_GROUP:
        out.update({"status": "not evaluable", "U": None, "p": None,
                    "reason": f"a group has fewer than {H3_MIN_GROUP} replies"})
        return out
    u = stats.mannwhitneyu(early, late, alternative="greater")
    out.update({"status": "evaluated", "U": float(u.statistic), "p": float(u.pvalue)})
    return out


def analysis_c4(merged: pd.DataFrame) -> dict:
    fm = merged.groupby("angle")["real_eng"].median().reindex(ANGLES)
    sm = merged.groupby("angle")["sim_eng"].median().reindex(ANGLES)
    ok = fm.notna() & sm.notna()
    if ok.sum() >= 3:
        tau, p = stats.kendalltau(fm[ok].values, sm[ok].values)
    else:
        tau, p = float("nan"), float("nan")
    rank_f = fm.rank(ascending=False, method="min")
    rank_s = sm.rank(ascending=False, method="min")
    return {"median_field": {a: _f(fm[a]) for a in ANGLES}, "median_sim": {a: _f(sm[a]) for a in ANGLES},
            "rank_field": {a: _f(rank_f[a]) for a in ANGLES}, "rank_sim": {a: _f(rank_s[a]) for a in ANGLES},
            "n_per_angle": {a: int((merged.angle == a).sum()) for a in ANGLES},
            "kendall_tau": _f(tau), "kendall_p": _f(p)}


def analysis_h4(merged_sim_rows: pd.DataFrame, field_inc: pd.DataFrame, n_agents: int = N_AGENTS) -> dict:
    """Field rate = (likes+replies+reposts)/views (views>0). Sim rate = (sim_likes+sim_replies+sim_reposts)/n_agents,
    i.e. interactions per agent-exposure, each of the n_agents agents exposed once per seed run."""
    f = field_inc[field_inc.views > 0]
    frate = (f.likes + f.replies_to_us + f.reposts) / f.views
    srate = (merged_sim_rows.sim_likes + merged_sim_rows.sim_replies + merged_sim_rows.sim_reposts) / n_agents
    mf, ms = float(frate.mean()), float(srate.mean())
    return {"field_mean_rate": mf, "sim_mean_rate": ms, "ratio_sim_over_field": ms / mf if mf > 0 else float("nan"),
            "n_field": int(len(f)), "n_field_zero_views_dropped": int((field_inc.views <= 0).sum()),
            "n_sim_rows": int(len(srate)), "n_agents": int(n_agents)}


# ----------------------------------------------------------------------------
# Fidelity tests
# ----------------------------------------------------------------------------
def _not_eval(reason: str, **extra) -> dict:
    return {"status": "not evaluable", "reason": reason, "pass": False, **extra}


def _first20(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep reply_rank <= 20 (pre-registered first 20 public replies). Returns (kept, n_dropped)."""
    if df is None or len(df) == 0:
        return (df if df is not None else pd.DataFrame()), 0
    kept = df[df["reply_rank"] <= THREAD_MAX_RANK]
    return kept, int(len(df) - len(kept))


def fid_ks(threads_real: pd.DataFrame, threads_sim: pd.DataFrame) -> dict:
    tr, dr = _first20(threads_real)
    ts, ds = _first20(threads_sim)
    drop = {"n_real_rows_dropped_rank_gt20": dr, "n_sim_rows_dropped_rank_gt20": ds}
    if len(tr) == 0 or len(ts) == 0:
        return _not_eval("empty or missing thread data", ks=None, n_real=int(len(tr)), n_sim=int(len(ts)), **drop)
    r = engagement(tr.likes, tr.replies)
    s = engagement(ts.likes, ts.replies)
    d = ks_distance(r, s)
    return {"status": "evaluated", "ks": d, "pass": bool(d < KS_PASS), "n_real": int(len(r)), "n_sim": int(len(s)),
            **drop, "note": "per-reply engagement in threads = likes + 5*replies (no reposts column); reply_rank <= 20 only"}


def fid_time(field_inc: pd.DataFrame, sim_inc: pd.DataFrame) -> dict:
    f = field_inc.first_response_min.dropna()
    s = sim_inc.sim_first_response_min.dropna()
    base = {"n_field": int(len(f)), "n_field_no_response": int(len(field_inc) - len(f)),
            "n_sim": int(len(s)), "n_sim_no_response": int(len(sim_inc) - len(s))}
    if not len(f) or not len(s) or np.median(f) <= 0:
        return _not_eval("no responses observed in an arm", median_sim=_f(np.median(s)) if len(s) else None,
                         median_field=_f(np.median(f)) if len(f) else None, ratio=None, **base)
    ratio = float(np.median(s) / np.median(f))
    ok = bool(TIME_RATIO_PASS[0] <= ratio <= TIME_RATIO_PASS[1])
    return {"status": "evaluated", "median_sim": _f(np.median(s)), "median_field": _f(np.median(f)),
            "ratio": ratio, "pass": ok, **base}


def fid_sentiment(threads_real: pd.DataFrame, threads_sim: pd.DataFrame) -> dict:
    """Tone (v1.1): pass if total variation distance between real and sim sentiment shares < 0.15 AND both arms have
    >= 50 labelled replies. Sim counts are divided by the number of seeds of the SAME target post (per-post), so
    relabelling seeds cannot change the result. The chi-square test of homogeneity is reported descriptively."""
    tr, dr = _first20(threads_real)
    ts, ds = _first20(threads_sim)
    drop = {"n_real_rows_dropped_rank_gt20": dr, "n_sim_rows_dropped_rank_gt20": ds}
    if len(tr) == 0 or len(ts) == 0:
        return _not_eval("empty or missing thread data", **drop)
    cr = tr.sentiment.value_counts().reindex(SENTIMENTS3).fillna(0).values.astype(float)
    per_post = ts.groupby("target_post_id")["seed"].nunique()
    w = 1.0 / ts["target_post_id"].map(per_post).astype(float)
    cs = w.groupby(ts["sentiment"]).sum().reindex(SENTIMENTS3).fillna(0).values.astype(float)
    if cr.sum() == 0 or cs.sum() == 0:
        return _not_eval("no labelled sentiment in an arm", **drop)
    pr, ps = cr / cr.sum(), cs / cs.sum()
    tvd = float(0.5 * np.abs(pr - ps).sum())
    chi2 = p = dof = None
    keep = (cr + cs) > 0
    if keep.sum() >= 2:
        c2, pp, dd, _ = stats.chi2_contingency(np.vstack([cr, cs])[:, keep])
        chi2, p, dof = float(c2), float(pp), int(dd)
    n_ok = bool(cr.sum() >= MIN_LABELLED and cs.sum() >= MIN_LABELLED)
    return {"status": "evaluated", "tvd": tvd, "chi2": chi2, "p": p, "dof": dof,
            "counts_real": cr.tolist(), "counts_sim_per_seed": cs.tolist(), "categories": SENTIMENTS3,
            "n_real_labelled": float(cr.sum()), "n_sim_labelled_per_seed": float(cs.sum()),
            "n_seeds_per_post_min": int(per_post.min()), "n_seeds_per_post_max": int(per_post.max()),
            "enough_labelled": n_ok, "pass": bool(tvd < TVD_PASS and n_ok), **drop,
            "note": "pass = TVD < 0.15 and >= 50 labelled replies per arm (sim: per-seed-averaged count); chi-square p is descriptive"}


def fid_diversity(div: pd.DataFrame) -> dict:
    if div is None or len(div) == 0:
        return _not_eval("empty or missing diversity data")
    out = {"status": "evaluated"}
    ok = True
    for m in ("embed_spread", "distinct2"):
        piv = div.pivot_table(index="target_post_id", columns="source", values=m, aggfunc="mean")
        both = piv.dropna(subset=["real", "sim"]) if {"real", "sim"} <= set(piv.columns) else piv.iloc[0:0]
        ratio = float(both["sim"].mean() / both["real"].mean()) if len(both) and both["real"].mean() > 0 else float("nan")
        out[m] = {"ratio": ratio, "n_posts": int(len(both)), "pass": bool(np.isfinite(ratio) and ratio >= DIVERSITY_PASS)}
        ok &= out[m]["pass"]
    if out["embed_spread"]["n_posts"] == 0:
        return _not_eval("no target post has both real and sim diversity", **{k: out[k] for k in ("embed_spread", "distinct2")})
    out["pass"] = bool(ok)
    return out


def fid_blind(blind: pd.DataFrame, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """Blind test (v1.1): pass if the upper bound of a 95% percentile CI on accuracy is <= 0.65, with the CI from a
    bootstrap over ITEMS (all judgements of an item stay together). Real/sim item balance reported; warn outside 40/60."""
    if blind is None or len(blind) == 0:
        return _not_eval("no blind-test judgements")
    n = int(len(blind))
    ok = (blind.truth == blind.guess)
    k = int(ok.sum())
    g = pd.DataFrame({"item": blind.item_id.values, "ok": ok.values, "truth": blind.truth.values}).groupby("item").agg(
        k=("ok", "sum"), m=("ok", "size"), truth=("truth", "first"))
    kk, mm = g["k"].values.astype(float), g["m"].values.astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(g), size=(n_boot, len(g)))
    accb = kk[draws].sum(axis=1) / mm[draws].sum(axis=1)
    lo, hi = pct_ci(accb)
    lo_w, hi_w = wilson_ci(k, n)
    n_real_items = int((g.truth == "real").sum())
    share_real = n_real_items / len(g)
    balanced = bool(BLIND_BALANCE[0] <= share_real <= BLIND_BALANCE[1])
    warns = []
    if not balanced:
        w = f"blind items unbalanced: {share_real:.0%} real (acceptable 40% to 60%)"
        warns.append(w); warnings.warn(w)
    return {"status": "evaluated", "accuracy": k / n, "k": k, "n": n, "ci95_item_bootstrap": [lo, hi],
            "wilson95_judgement_level": [lo_w, hi_w], "n_boot": int(n_boot), "seed": int(seed),
            "pass": bool(np.isfinite(hi) and hi <= BLIND_UPPER_PASS),
            "n_items": int(len(g)), "n_real_items": n_real_items, "n_sim_items": int(len(g) - n_real_items),
            "real_item_share": share_real, "item_balance_ok": balanced, "warnings": warns,
            "n_raters": int(blind.rater.nunique()),
            "note": "pass if upper 95% bound (bootstrap over items) <= 0.65; Wilson CI over raw judgements is shown for reference only"}


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# ----------------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------------
THREAD_COLS = {"threads_real": SCHEMAS["threads_real"]["required"], "threads_sim": SCHEMAS["threads_sim"]["required"]}


def load_inputs(data_dir) -> dict:
    """Load and validate all tables. Missing thread files are tolerated (empty frame; the thread-based fidelity tests
    then report 'not evaluable'). Everything else must exist."""
    d = Path(data_dir)
    data = {}
    for name in SCHEMAS:
        p = d / f"{name}.csv"
        if not p.exists():
            if name in THREAD_COLS:
                data[name] = pd.DataFrame(columns=THREAD_COLS[name])
                continue
            raise FileNotFoundError(p)
        data[name] = validate_schema(pd.read_csv(p), name)
    data["synthetic"] = detect_synthetic(data, d)
    return data


def _v(x, spec=".2f"):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, spec)


def run_analysis(data: dict, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    field, sim = data["field"], data["sim_replies"]
    empty_thr = lambda k: data.get(k) if data.get(k) is not None else pd.DataFrame(columns=THREAD_COLS[k])
    threads_real, threads_sim = empty_thr("threads_real"), empty_thr("threads_sim")
    validate_sim_input_no_outcomes(sim)
    warn_list: list[str] = []
    inc0, excluded_ids = split_complete(field)
    inc, outside_ids, no_time_ids = split_check_window(inc0)
    spr = sim_per_reply(sim)
    merged = inc.merge(spr, on="reply_id", how="inner")
    n_no_sim = int(len(inc) - len(merged))
    merged["real_eng"] = engagement(merged.likes, merged.replies_to_us, merged.reposts)
    merged["real_likes"] = merged.likes.astype(float)
    sim_inc = sim[sim.reply_id.isin(merged.reply_id)]
    bad_seed_ids = merged.loc[merged.n_seeds != EXPECTED_SEEDS, "reply_id"].astype(str).tolist()
    if bad_seed_ids:
        msg = f"{len(bad_seed_ids)} analysed replies have a seed count other than {EXPECTED_SEEDS}"
        warn_list.append(msg); warnings.warn(msg)

    res = {"synthetic": detect_synthetic(data),
           "counts": {"n_field_total": int(len(field)), "n_excluded_no_24h_data": int(len(excluded_ids)),
                      "excluded_reply_ids": excluded_ids,
                      "n_excluded_outside_check_window": int(len(outside_ids)),
                      "outside_check_window_reply_ids": outside_ids,
                      "n_excluded_no_valid_check_time": int(len(no_time_ids)),
                      "no_valid_check_time_reply_ids": no_time_ids,
                      "check_window_h": list(CHECK_WINDOW_H),
                      "n_included_without_sim_rows": n_no_sim,
                      "n_analysed": int(len(merged)),
                      "n_sim_seeds_per_reply_median": float(spr.n_seeds.median()) if len(spr) else None,
                      "n_replies_not_5_seeds": int(len(bad_seed_ids)), "not_5_seeds_reply_ids": bad_seed_ids},
           "warnings": warn_list,
           "bootstrap": {"n_boot": int(n_boot), "seed": int(seed), "scheme": "cluster bootstrap over target_post_id"},
           "definitions": {"engagement": "likes + 5*replies + reposts", "likes_only": "likes",
                           "sim_engagement": "median over seeds of sim_likes + 5*sim_replies + sim_reposts"}}
    boot = _boot_for(merged, n_boot, seed) if len(merged) else ([], 0)   # one shared set of cluster resamples
    res["counts"]["n_clusters"] = int(boot[1])
    res["H1"] = analysis_h1(merged, n_boot, seed, boot)
    res["H2_C3"] = analysis_h2(merged, n_boot, seed, boot)
    res["baseline"] = analysis_baseline(merged, n_boot, seed, boot)
    res["H3"] = analysis_h3(inc)
    res["C4"] = analysis_c4(merged)
    res["H4"] = analysis_h4(sim_inc, merged)
    fid = {"ks": fid_ks(threads_real, threads_sim),
           "first_response_time": fid_time(merged, sim_inc),
           "sentiment_chi2": fid_sentiment(threads_real, threads_sim),
           "diversity": fid_diversity(data["diversity"]),
           "blind": fid_blind(data["blind"])}
    res["fidelity"] = fid
    res["counts"]["thread_rows_dropped_rank_gt20"] = {
        "real": fid["ks"].get("n_real_rows_dropped_rank_gt20", 0), "sim": fid["ks"].get("n_sim_rows_dropped_rank_gt20", 0)}
    for k in ("blind",):
        warn_list += fid[k].get("warnings", [])
    h1 = res["H1"]["engagement"]; c3 = res["H2_C3"]
    h1_lo = h1["ci95"][0]
    h1_ok = bool(np.isfinite(h1["rho"]) and np.isfinite(h1_lo))
    res["kill_flags"] = {
        "C2_killed": (not (h1_lo > 0)) if h1_ok else None,
        "C3_killed": bool(not (c3["rho_resid_vs_sim"] > 0) or not (c3["ci95"][0] > 0)) if np.isfinite(c3["rho_resid_vs_sim"]) else None,
        "baseline_not_beaten": bool(not res["baseline"]["sim_beats_baseline"]),
        "rule": "C2 killed if H1 CI includes 0 (lower bound <= 0); C3 killed if residual rho <= 0 or its CI includes 0; "
                "baseline_not_beaten if the rho-difference CI is not above 0"}
    behaviours = {"B1_ks": fid["ks"]["pass"], "B2_first_response_time": fid["first_response_time"]["pass"],
                  "B3_sentiment_tone": fid["sentiment_chi2"]["pass"], "B4_diversity": fid["diversity"]["pass"],
                  "B5_blind_test": fid["blind"]["pass"], "B6_H1_lower_bound_gt_0": bool(h1.get("pass", False))}
    not_eval = [k for k, f in (("B1_ks", fid["ks"]), ("B2_first_response_time", fid["first_response_time"]),
                               ("B3_sentiment_tone", fid["sentiment_chi2"]), ("B4_diversity", fid["diversity"]),
                               ("B5_blind_test", fid["blind"])) if f.get("status") == "not evaluable"]
    if not h1_ok:
        not_eval.append("B6_H1_lower_bound_gt_0")
    n_eval = 6 - len(not_eval)
    n_pass = int(sum(behaviours.values()))
    evaluable = bool(len(merged) >= MIN_ANALYSED and n_eval >= MIN_EVALUABLE)
    res["verdict"] = {"behaviours": behaviours, "n_pass": n_pass, "n_total": 6, "n_evaluable": int(n_eval),
                      "not_evaluable_behaviours": not_eval, "n_analysed": int(len(merged)),
                      "rule": f"not evaluable if < {MIN_ANALYSED} analysed replies or < {MIN_EVALUABLE} evaluable behaviours; "
                              f"else pass if at least {VERDICT_MIN_PASS} of 6 behaviours pass",
                      "overall": ("pass" if n_pass >= VERDICT_MIN_PASS else "fail") if evaluable else "not evaluable",
                      "overall_pass": bool(n_pass >= VERDICT_MIN_PASS) if evaluable else None}
    res["_merged"] = merged  # stripped before JSON writing
    return res


def captions(res: dict) -> dict:
    h1 = res["H1"]["engagement"]; n = res["counts"]["n_analysed"]; f = res["fidelity"]
    tag = "SYNTHETIC DATA. " if res.get("synthetic") else ""
    c = res["C4"]; b = f["blind"]; sc = f["sentiment_chi2"]
    return {
        "fig1": f"{tag}Hook Lab median simulated engagement vs real 24 h engagement per reply (n={n}, {h1['n_clusters']} target posts; axes show engagement+1, log scale). "
                f"Spearman rank correlation rho={_v(h1['rho'])}, cluster-bootstrap 95% CI [{_v(h1['ci95'][0])}, {_v(h1['ci95'][1])}]; "
                f"likes-only rho={_v(res['H1']['likes_only']['rho'])}.",
        "fig2": f"{tag}Per-reply engagement (likes + 5*replies) in the first 20 replies per thread, real vs Hook Lab; KS distance={_v(f['ks'].get('ks'))} (pass < 0.2).",
        "fig3": f"{tag}ECDF of time to first response; sim/real median ratio={_v(f['first_response_time'].get('ratio'))} (pass 0.5 to 2).",
        "fig4": f"{tag}Sentiment shares in threads, real vs Hook Lab (sim counts averaged per seed); total variation distance={_v(sc.get('tvd'), '.3f')} (pass < 0.15 with >= 50 labelled replies per arm).",
        "fig5": f"{tag}Diversity per target thread, real vs Hook Lab; dashed line = equal. Ratios: embed_spread {_v(f['diversity'].get('embed_spread', {}).get('ratio'))}, distinct2 {_v(f['diversity'].get('distinct2', {}).get('ratio'))} (pass >= 0.8).",
        "fig6": f"{tag}Blind-test accuracy {_v(b.get('accuracy'))} with item-bootstrap 95% CI [{_v((b.get('ci95_item_bootstrap') or [None, None])[0])}, {_v((b.get('ci95_item_bootstrap') or [None, None])[1])}] ({b.get('n')} guesses on {b.get('n_items')} items); chance = 0.5, pass if the upper bound <= 0.65.",
        "fig7": f"{tag}Rank of angle by median engagement (1 = highest), field vs Hook Lab; Kendall tau={_v(c['kendall_tau'])} over 4 angles; tied medians share a rank.",
    }


def write_results(res: dict, out_dir) -> Path:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    clean = _sanitize({k: v for k, v in res.items() if not k.startswith("_")})
    p = out / "results.json"
    p.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")
    return p


def _sanitize(o):
    """Make numpy scalars JSON-native and non-finite floats null."""
    if isinstance(o, dict):
        return {str(k): _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o
