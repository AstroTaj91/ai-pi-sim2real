"""Injection-recovery for H1 on SYNTHETIC data (amendment v1.1: cluster bootstrap, pass if lower bound > 0).

For true latent correlation in {0, 0.3, 0.5} and n in {50, 100, 200}, N_REP replications each:
share of runs where the cluster-bootstrap 95% lower bound of rho is above 0 (the v1.1 H1 pass rule: power, and the
false-positive rate at true_corr 0), the two-sided "CI excludes 0" share for reference, and mean bias of rho. To keep run time reasonable the bootstrap inside this loop uses VAL_BOOT=1000
resamples (not the pre-registered 10,000); the final analysis uses 10,000.
Bias is reported against (a) the nominal latent correlation and (b) the large-sample population
Spearman of this generator (n=20000), because size variation and count noise attenuate rho.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ai_pi  # noqa: E402
import synth  # noqa: E402

RHOS = (0.0, 0.3, 0.5)
NS = (50, 100, 200)
N_REP = 200
VAL_BOOT = 1000


def one_rep(n, rho_true, seed, n_boot=VAL_BOOT):
    d = synth.generate(n=n, rho_true=rho_true, seed=seed, core_only=True)
    inc, _ = ai_pi.split_complete(d["field"])
    m = inc.merge(ai_pi.sim_per_reply(d["sim_replies"]), on="reply_id")
    m["real_eng"] = ai_pi.engagement(m.likes, m.replies_to_us, m.reposts)
    b = ai_pi.cluster_bootstrap_spearman(m.sim_eng.values, m.real_eng.values, m.target_post_id.values,
                                         n_boot, seed=seed + 12345)
    return b["rho"], b["ci95"]


def population_rho(rho_true, n=20000, seed=777):
    d = synth.generate(n=n, rho_true=rho_true, seed=seed, core_only=True, missing_frac=0.0)
    inc, _ = ai_pi.split_complete(d["field"])
    m = inc.merge(ai_pi.sim_per_reply(d["sim_replies"]), on="reply_id")
    m["real_eng"] = ai_pi.engagement(m.likes, m.replies_to_us, m.reposts)
    return ai_pi.spearman(m.sim_eng.values, m.real_eng.values)


def _cell(args):
    rho, n, n_rep, n_boot = args
    rhos, lower, excl = [], [], []
    for rep in range(n_rep):
        seed = 100_000 * int(rho * 10) + 1000 * n + rep
        r, (lo, hi) = one_rep(n, rho, seed, n_boot)
        rhos.append(r)
        lower.append(bool(lo > 0))
        excl.append(bool(lo > 0 or hi < 0))
    return rho, n, rhos, lower, excl


def run(n_rep=N_REP, n_boot=VAL_BOOT, processes=2):
    from multiprocessing import Pool
    pop = {r: population_rho(r) for r in RHOS}
    jobs = [(rho, n, n_rep, n_boot) for rho in RHOS for n in NS]
    with Pool(processes) as p:
        done = p.map(_cell, jobs)
    rows = []
    for rho, n, rhos, lower, excl in done:
        if True:
            rows.append({"true_corr": rho, "n": n, "n_rep": n_rep, "n_clusters_approx": max(5, n // 3),
                         "share_lower_bound_gt_0": float(np.mean(lower)),
                         "share_ci_excludes_0": float(np.mean(excl)),
                         "mean_rho": float(np.mean(rhos)), "bias_vs_nominal": float(np.mean(rhos) - rho),
                         "population_rho_large_n": pop[rho], "bias_vs_population": float(np.mean(rhos) - pop[rho]),
                         "sd_rho": float(np.std(rhos, ddof=1))})
    return {"synthetic": True, "n_boot_in_loop": n_boot, "n_rep": n_rep, "rows": rows,
            "bootstrap": "cluster (target post)", "h1_rule": "pass if lower 95% bound > 0",
            "note": "At true_corr=0 share_lower_bound_gt_0 is the false-positive rate of the v1.1 H1 rule; otherwise power."}


if __name__ == "__main__":
    res = run()
    out = Path(__file__).resolve().parent / "validation_results.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in res["rows"]:
        print(r)
