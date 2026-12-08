"""Seven PNG figures for the AI-PI analysis. Hook Lab = the in-house simulator.

`plot_all(data, res, out_dir, hooks)`: `hooks` optionally carries apply_figure_style, panel_letter and
render_check from the sci-core-figure-style helpers (loaded by the caller). Without them plain matplotlib is used.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, FixedLocator

from ai_pi import ANGLES, SENTIMENTS3, engagement

C_REAL, C_SIM, C_ALARM, GREY = "#1f4e79", "#e08a1e", "#b03a2e", "#8a8a8a"


def _kfmt(v, _=None):
    if v >= 1e6: return f"{v/1e6:g}M"
    if v >= 1e3: return f"{v/1e3:g}k"
    return f"{v:g}"


def _logaxis(ax, which="x"):
    getattr(ax, f"set_{which}scale")("log")
    getattr(ax, f"{which}axis").set_major_formatter(FuncFormatter(_kfmt))


def _mark(fig, synthetic):
    if synthetic:
        fig.text(0.995, 0.998, "SYNTHETIC", ha="right", va="top", color=C_ALARM, fontweight="bold")


def plot_all(data: dict, res: dict, out_dir, hooks: dict | None = None) -> dict:
    hooks = hooks or {}
    if hooks.get("apply_figure_style"):
        hooks["apply_figure_style"]()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    syn = bool(res.get("synthetic"))
    merged = res["_merged"]
    fid = res["fidelity"]
    checks = {}

    def save(fig, name, final_w):
        _mark(fig, syn)
        if syn and fig.get_layout_engine() is not None:
            fig.get_layout_engine().set(rect=(0, 0, 1, 0.94))
        p = out / name
        fig.savefig(p)
        if hooks.get("render_check"):
            f = hooks["render_check"](fig, final_width_in=final_w, min_pt=7)
            checks[name] = {k: [str(x) for x in v] for k, v in f.items() if v}
        plt.close(fig)

    # 1 scatter sim vs real
    fig, ax = plt.subplots(figsize=(3.5, 3.3), layout="constrained")
    ax.scatter(merged.sim_eng + 1, merged.real_eng + 1, s=14, color=C_REAL, alpha=0.7, lw=0)
    _logaxis(ax, "x"); _logaxis(ax, "y"); ax.margins(0.06)
    ax.set_xlabel("Hook Lab median engagement + 1"); ax.set_ylabel("Real 24 h engagement + 1")
    ax.set_title("Simulated vs real engagement per reply", loc="left")
    save(fig, "fig1_scatter_sim_vs_real.png", 3.5)

    # 2 overlaid distributions
    tr20 = data["threads_real"][data["threads_real"].reply_rank <= 20]
    ts20 = data["threads_sim"][data["threads_sim"].reply_rank <= 20]
    r = engagement(tr20.likes, tr20.replies) + 1
    s = engagement(ts20.likes, ts20.replies) + 1
    fig, ax = plt.subplots(figsize=(3.5, 2.8), layout="constrained")
    if len(r) and len(s):
      bins = np.logspace(0, np.log10(max(r.max(), s.max()) * 1.05), 28)
      ax.hist(r, bins=bins, density=True, histtype="step", color=C_REAL, lw=1.6, label="Real threads")
      ax.hist(s, bins=bins, density=True, histtype="step", color=C_SIM, lw=1.6, label="Hook Lab threads")
      _logaxis(ax, "x"); ax.margins(x=0.03); ax.legend(loc="upper right")
    else:
      ax.text(0.5, 0.5, "not evaluable: no thread data", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Per-reply engagement + 1"); ax.set_ylabel("Density")
    ax.set_title("Engagement distributions, real vs simulated", loc="left")
    save(fig, "fig2_engagement_distributions.png", 3.5)

    # 3 ECDF first response
    f = merged.first_response_min.dropna().values
    sm = res["_sim_inc"].sim_first_response_min.dropna().values
    fig, ax = plt.subplots(figsize=(3.5, 2.8), layout="constrained")
    for v, c, lab in ((f, C_REAL, "Real"), (sm, C_SIM, "Hook Lab")):
        v = np.sort(v); ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1.6, label=lab)
    _logaxis(ax, "x"); ax.margins(x=0.03, y=0.04)
    ax.set_xlabel("Time to first response (min)"); ax.set_ylabel("Cumulative share")
    ax.set_title("Time to first response, real vs simulated", loc="left"); ax.legend(loc="lower right")
    save(fig, "fig3_ecdf_first_response.png", 3.5)

    # 4 sentiment shares
    sc = fid["sentiment_chi2"]
    fig, ax = plt.subplots(figsize=(3.5, 2.8), layout="constrained")
    if sc.get("status") == "evaluated":
        cr = np.array(sc["counts_real"]); cs = np.array(sc["counts_sim_per_seed"])
        x = np.arange(3); w = 0.38
        ax.bar(x - w / 2, cr / cr.sum(), w, color=C_REAL, label="Real")
        ax.bar(x + w / 2, cs / cs.sum(), w, color=C_SIM, label="Hook Lab")
        ax.set_xticks(x, SENTIMENTS3); ax.margins(y=0.08); ax.legend(loc="upper right")
    else:
        ax.text(0.5, 0.5, "not evaluable: no thread data", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel("Share of replies")
    ax.set_title("Sentiment shares, real vs simulated", loc="left")
    save(fig, "fig4_sentiment_shares.png", 3.5)

    # 5 diversity per post
    div = data["diversity"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    for ax, m, lab in zip(axs, ("embed_spread", "distinct2"), ("Embedding spread", "Distinct-2")):
        piv = div.pivot_table(index="target_post_id", columns="source", values=m).dropna()
        ax.scatter(piv["real"], piv["sim"], s=16, color=C_SIM, lw=0, alpha=0.8)
        lo = min(piv.min().min(), 1e9); hi = piv.max().max(); pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", color=GREY, lw=1)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(f"Real {lab.lower()}"); ax.set_ylabel(f"Hook Lab {lab.lower()}")
    axs[0].set_title("Diversity per thread, real vs simulated", loc="left")
    save(fig, "fig5_diversity.png", 7.2)

    # 6 blind accuracy
    b = fid["blind"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
    if b.get("status") == "evaluated":
        lo, hi = b["ci95_item_bootstrap"]
        ax.errorbar([0], [b["accuracy"]], yerr=[[b["accuracy"] - lo], [hi - b["accuracy"]]],
                    fmt="o", color=C_REAL, capsize=3, ms=6)
    else:
        ax.text(0.5, 0.5, "not evaluable", ha="center", va="center", transform=ax.transAxes)
    ax.axhline(0.5, color=GREY, ls="--", lw=1); ax.axhline(0.65, color=C_ALARM, ls=":", lw=1)
    ax.text(0.42, 0.505, "chance 50%", color=GREY, va="bottom", ha="right")
    ax.text(0.42, 0.655, "pass: upper bound <= 65%", color=C_ALARM, va="bottom", ha="right")
    ax.set_xlim(-0.5, 0.5); ax.set_ylim(0.3, 1.0); ax.set_xticks([])
    ax.set_ylabel("Raters' accuracy (real vs simulated)")
    ax.set_title("Can raters tell Hook Lab from real?", loc="left")
    save(fig, "fig6_blind_accuracy.png", 3.5)

    # 7 slope chart of angle ranks
    c4 = res["C4"]
    fig, ax = plt.subplots(figsize=(3.0, 2.9), layout="constrained")
    cols = {a: c for a, c in zip(ANGLES, ["#1f4e79", "#e08a1e", "#3c8d5a", "#7b4f9d"])}
    for a in ANGLES:
        rf, rs_ = c4["rank_field"][a], c4["rank_sim"][a]
        if rf is None or rs_ is None: continue
        ax.plot([0, 1], [rf, rs_], marker="o", color=cols[a], lw=1.6)
        offs = lambda r, key: 0.3 * (sorted([x for x in ANGLES if c4[key][x] == r]).index(a) - 0.5 * (sum(c4[key][x] == r for x in ANGLES) - 1))
        ax.text(-0.06, rf + offs(rf, "rank_field"), a, ha="right", va="center", color=cols[a])
        ax.text(1.06, rs_ + offs(rs_, "rank_sim"), a, ha="left", va="center", color=cols[a])
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(4.5, 0.5); ax.set_yticks([1, 2, 3, 4])
    ax.set_xticks([0, 1], ["Field", "Hook Lab"]); ax.set_ylabel("Rank (1 = highest median)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Angle rank, field vs simulated", loc="left")
    save(fig, "fig7_angle_rank_slope.png", 3.5)
    return checks
