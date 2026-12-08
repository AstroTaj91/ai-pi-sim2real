"""SYNTHETIC data generator for the AI-PI pipeline. Nothing here is real data.

Every file written by `write_dataset` is accompanied by SYNTHETIC.txt, replies carry the
reply_id prefix SYN_ and targets the prefix SYNTH_target_. The simulator is called Hook Lab.

Design (all synthetic):
  * latent reply quality z (standardised; angle shifts its mean),
  * real 24 h outcomes depend on target size (views) AND z, heavy tailed,
  * Hook Lab sees z only through perceived quality zs with corr(zs, z) = rho_true. It does NOT see
    target size or any real outcome (simulate_replies has no outcome parameters).
Independent RNG streams (design / real outcomes / simulation) guarantee that changing the real
outcome process cannot change the simulation output.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ANGLE_SHIFT = {"Insight": 0.3, "Visual": 0.2, "One-liner": 0.0, "Math": -0.3}
POS = ["great", "love", "brilliant", "useful", "agree", "insightful", "exactly", "clear"]
NEG = ["wrong", "doubt", "boring", "misleading", "weak", "overrated"]
FILL = ["the", "model", "agents", "data", "thread", "point", "scale", "that", "this", "with", "because",
        "signal", "noise", "result", "test", "sample", "rank", "claim", "paper", "idea", "run"]
N_AGENTS = 500


def simulate_replies(reply_ids, perceived_quality, n_seeds, rng) -> pd.DataFrame:
    """Hook Lab stand-in. Inputs: reply ids and the quality Hook Lab perceives. NO outcome inputs."""
    rows = []
    zs = np.asarray(perceived_quality, float)
    for s in range(n_seeds):
        noise = rng.normal(0, 0.3, len(zs))
        mu = 8.0 * np.exp(0.9 * zs + noise)
        likes = rng.poisson(mu)
        replies = rng.poisson(mu * 0.15)
        reposts = rng.poisson(mu * 0.10)
        frt = np.exp(np.log(20.0) - 0.3 * zs + rng.normal(0, 0.6, len(zs)))
        rows.append(pd.DataFrame({"reply_id": list(reply_ids), "seed": s, "sim_likes": likes,
                                  "sim_replies": replies, "sim_reposts": reposts,
                                  "sim_first_response_min": np.round(frt, 1)}))
    return pd.concat(rows, ignore_index=True)


def _text(rng, z, sent_tilt):
    n_words = int(np.clip(round(18 + 4 * z + rng.normal(0, 8)), 4, 45))
    words = list(rng.choice(FILL, n_words))
    for _ in range(rng.poisson(1.0)):
        words[rng.integers(0, n_words)] = rng.choice(POS if rng.random() < 0.5 + sent_tilt else NEG)
    return " ".join(words)


def generate(n=100, rho_true=0.4, seed=0, n_seeds=5, core_only=False, missing_frac=0.05,
             real_noise_scale=1.0, fidelity_gap=0.2, n_thread_replies=25, n_blind_items=40, n_raters=5,
             n_out_of_window=0):
    """Return dict of DataFrames: field, sim_replies, threads_real, threads_sim, diversity, blind.

    Check times: checked_utc = posted_utc + U(23, 25) h for replies with outcomes (empty when outcomes are missing).
    n_out_of_window (default 0) moves that many complete replies to 10-20 h or 28-40 h after posting; the default
    is 0 so the plain fixture keeps every complete reply analysable. Early targets (age 0.1-0.5 h) are about 25%."""
    ss = np.random.SeedSequence(seed)
    r_design, r_real, r_sim, r_aux = [np.random.default_rng(s) for s in ss.spawn(4)]

    # --- design: targets, angles, latent quality ---
    n_targets = max(5, n // 3)
    t_views = np.round(np.exp(r_design.normal(np.log(50_000), 0.8, n_targets)))
    t_age = np.round(np.where(r_design.random(n_targets) < 0.25, r_design.uniform(0.1, 0.5, n_targets),
                              r_design.uniform(1, 48, n_targets)), 1)
    t_replies = r_design.poisson(t_views / 500)
    t_idx = r_design.integers(0, n_targets, n)
    angles = r_design.choice(list(ANGLE_SHIFT), n)
    z_raw = np.array([ANGLE_SHIFT[a] for a in angles]) + r_design.normal(0, 1, n)
    z = (z_raw - z_raw.mean()) / z_raw.std()
    e = r_design.normal(0, 1, n)
    zs = rho_true * z + np.sqrt(max(0.0, 1 - rho_true ** 2)) * e
    ids = [f"SYN_{i:04d}" for i in range(n)]
    tpid = [f"SYNTH_{1000 + j}" for j in t_idx]

    # --- real outcomes (never passed to the simulator) ---
    k = real_noise_scale
    views = np.round(t_views[t_idx] * 0.02 * np.exp(0.6 * z + 0.5 * k * r_real.normal(size=n)))
    lam = views * 0.02 * np.exp(0.4 * z + 0.3 * k * r_real.normal(size=n))
    likes = r_real.poisson(lam)
    rep = r_real.poisson(likes * 0.15)
    rps = r_real.poisson(likes * 0.10)
    frt = np.round(np.exp(np.log(25.0) - 0.3 * z + 0.6 * r_real.normal(size=n)), 1)
    frt[r_real.random(n) < 0.10] = np.nan
    eng_prob = 1 / (1 + np.exp(-(z - 1.0)))
    u = r_real.random(n)
    author = np.where(u < eng_prob * 0.4, "Replied", np.where(u < eng_prob, "Liked", "No"))
    sent = r_real.choice(["Positive", "Neutral", "Negative", "None yet"], n, p=[0.3, 0.4, 0.1, 0.2])
    texts = [_text(r_aux, z[i], 0.1) for i in range(n)]
    posted = pd.Timestamp("2027-01-15", tz="UTC") + pd.to_timedelta(np.round(r_aux.uniform(0, 14 * 24 * 60, n)), unit="min")
    chk_h = np.round(r_aux.uniform(23, 25, n) * 60) / 60      # whole minutes
    field = pd.DataFrame({
        "reply_id": ids,
        "posted_utc": [p.isoformat() for p in posted],
        "target": [f"SYNTH_target_{j:02d}" for j in t_idx], "target_post_id": tpid, "angle": angles,
        "reply_text": texts, "target_age_h": t_age[t_idx], "target_views": t_views[t_idx],
        "target_replies": t_replies[t_idx], "views": views, "likes": likes, "replies_to_us": rep,
        "reposts": rps, "author_engaged": author, "sentiment": sent, "first_response_min": frt,
        "checked_utc": [(p + pd.Timedelta(hours=float(h))).isoformat() for p, h in zip(posted, chk_h)]})
    miss = r_real.random(n) < missing_frac
    for c in ["views", "likes", "replies_to_us", "reposts"]:
        field[c] = field[c].astype(float)
        field.loc[miss, c] = np.nan
    field.loc[miss, "checked_utc"] = np.nan          # no 24 h check was made
    if n_out_of_window:
        cand = np.flatnonzero(~miss)
        pick = r_aux.choice(cand, size=min(n_out_of_window, len(cand)), replace=False)
        for j, i in enumerate(pick):
            h = round((r_aux.uniform(10, 20) if j % 2 == 0 else r_aux.uniform(28, 40)) * 60) / 60
            field.loc[i, "checked_utc"] = (posted[i] + pd.Timedelta(hours=float(h))).isoformat()

    sim = simulate_replies(ids, zs, n_seeds, r_sim)
    out = {"field": field, "sim_replies": sim}
    if core_only:
        return out

    g = fidelity_gap
    # --- threads ---
    uniq = sorted(set(tpid))
    tr, ts, dv = [], [], []
    p_real = np.array([0.35, 0.50, 0.15])
    p_sim = np.clip(p_real + g * np.array([0.25, -0.15, -0.10]), 0.01, None); p_sim /= p_sim.sum()
    labs = np.array(["Positive", "Neutral", "Negative"])
    m = n_thread_replies
    for t in uniq:
        lam_r = np.exp(r_aux.normal(1.2, 1.1, m))
        tr.append(pd.DataFrame({"target_post_id": t, "reply_rank": np.arange(1, m + 1),
                                "likes": r_aux.poisson(lam_r), "replies": r_aux.poisson(lam_r * 0.2),
                                "minutes_after_post": np.round(r_aux.exponential(60, m), 1),
                                "sentiment": r_aux.choice(labs, m, p=p_real)}))
        for s in range(n_seeds):
            lam_s = np.exp(r_aux.normal(1.2 + g * 1.0, 1.1, m))
            ts.append(pd.DataFrame({"target_post_id": t, "seed": s, "reply_rank": np.arange(1, m + 1),
                                    "likes": r_aux.poisson(lam_s), "replies": r_aux.poisson(lam_s * 0.2),
                                    "minutes_after_post": np.round(r_aux.exponential(60 * (1 + g), m), 1),
                                    "sentiment": r_aux.choice(labs, m, p=p_sim)}))
        es = float(np.clip(r_aux.normal(0.55, 0.05), 0.2, 0.9))
        d2 = float(np.clip(r_aux.normal(0.80, 0.04), 0.3, 0.99))
        dv.append({"target_post_id": t, "source": "real", "embed_spread": es, "distinct2": d2})
        dv.append({"target_post_id": t, "source": "sim", "embed_spread": es * (1 - 0.3 * g) + r_aux.normal(0, 0.02),
                   "distinct2": d2 * (1 - 0.3 * g) + r_aux.normal(0, 0.02)})
    out["threads_real"] = pd.concat(tr, ignore_index=True)
    out["threads_sim"] = pd.concat(ts, ignore_index=True)
    out["diversity"] = pd.DataFrame(dv)
    # --- blind test ---
    rows = []
    p_correct = 0.5 + 0.3 * g
    for it in range(n_blind_items):
        truth = "real" if it % 2 == 0 else "sim"
        for rt in range(n_raters):
            ok = r_aux.random() < p_correct
            guess = truth if ok else ("sim" if truth == "real" else "real")
            rows.append({"item_id": it, "truth": truth, "rater": f"R{rt}", "guess": guess})
    out["blind"] = pd.DataFrame(rows)
    return out


def write_dataset(data: dict, out_dir) -> Path:
    d = Path(out_dir); d.mkdir(parents=True, exist_ok=True)
    for name, df in data.items():
        df.to_csv(d / f"{name}.csv", index=False)
    (d / "SYNTHETIC.txt").write_text(
        "SYNTHETIC. Every file in this folder was generated by analysis/synth.py. It contains no real data "
        "and must never be reported as a result.\n", encoding="utf-8")
    return d
