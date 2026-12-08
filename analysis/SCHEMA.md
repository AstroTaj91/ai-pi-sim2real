# Input schemas and metric definitions

All inputs are CSV with a header row. The simulator is called Hook Lab throughout. Validation is enforced by
`ai_pi.validate_schema`: missing columns, bad enum values, non-numeric or negative counts, duplicate `reply_id`,
duplicate `(reply_id, seed)` in sim_replies, blind items with conflicting `truth`, unparseable `checked_utc`, and
forbidden text/handle columns in anonymous files.

**Synthetic flag.** A run is flagged SYNTHETIC in `results.json` and on every figure if `SYNTHETIC.txt` exists in the
data folder, OR any `reply_id` starts with `SYN_`, OR any `target_post_id` starts with `SYNTH_` (`ai_pi.detect_synthetic`).

**Amendment v1.1** (pre-registration amendment, made before any outcome was opened) changes the bootstrap (clustered),
the H1 pass rule, the tone and blind-test pass marks, the baseline, and the verdict rule; each is marked "v1.1" below.

## 1. field.csv (one row per posted reply)
| column | type | notes |
|---|---|---|
| reply_id | str, unique | |
| posted_utc | ISO datetime | |
| target | str | target account label (never used in anonymous files) |
| target_post_id | str | also the bootstrap cluster |
| angle | Insight / Visual / One-liner / Math | |
| reply_text | str | used only by the baseline model |
| target_age_h | float >= 0 | age of the target post when replied to (H3 split at 0.5 h) |
| target_views, target_replies | numeric >= 0 | target size at reply time |
| views, likes, replies_to_us, reposts | numeric >= 0 or empty | 24 h outcomes. Empty = no 24 h data |
| author_engaged | No / Liked / Replied | |
| sentiment | Positive / Neutral / Negative / None yet | |
| first_response_min | numeric or empty | empty = no response observed |
| checked_utc | ISO datetime or empty | when the outcomes were read (new). Empty = no check made |

**Exclusion rules (applied in this order, each counted and listed separately in `results.json: counts`):**
1. Any empty value in views, likes, replies_to_us or reposts -> `n_excluded_no_24h_data`, `excluded_reply_ids`. Nothing is imputed.
2. Of the rest, `checked_utc` outside 22 to 26 hours after `posted_utc` (both parsed as UTC; window inclusive) ->
   `n_excluded_outside_check_window`, `outside_check_window_reply_ids`.
3. Of the rest, `checked_utc` empty or unparseable (or `posted_utc` unparseable) -> `n_excluded_no_valid_check_time`, `no_valid_check_time_reply_ids`.
Replies with no simulation rows are counted in `n_included_without_sim_rows` and dropped from the merged analyses.

## 2. sim_replies.csv (one row per reply x seed; 5 seeds, 500 agents)
reply_id, seed, sim_likes, sim_replies, sim_reposts, sim_first_response_min (empty allowed).
This table may contain no other columns (`validate_sim_input_no_outcomes`). `(reply_id, seed)` must be unique (rejected otherwise).
A reply with fewer or more than 5 seeds is kept but warned about (`UserWarning`) and counted:
`counts.n_replies_not_5_seeds`, `not_5_seeds_reply_ids`, and `warnings`.

## 3. threads_real.csv / threads_sim.csv (long format, no text, no handles)
`target_post_id, [seed (sim only)], reply_rank, likes, replies, minutes_after_post, sentiment (Positive/Neutral/Negative)`.
**Only `reply_rank <= 20` is used** in the KS and sentiment tests; rows dropped (rank > 20 or missing rank) are reported in
`fidelity.*.n_real_rows_dropped_rank_gt20`, `n_sim_rows_dropped_rank_gt20` and `counts.thread_rows_dropped_rank_gt20`.
A missing thread file loads as an empty table; empty or missing thread data makes those tests `status: "not evaluable"` (`pass: false`), never a crash.

## 4. diversity.csv
`target_post_id, source (real|sim), embed_spread, distinct2`, computed at capture time; text is never stored.

## 5. blind.csv
`item_id, truth (real|sim), rater, guess (real|sim)`; one row per rater judgement. An `item_id` with more than one `truth` value is rejected.

## Definitions
* **Engagement** = likes + 5*replies + reposts (field: replies_to_us). Likes-only is reported as well.
* **Simulated engagement per reply** = median over seeds of sim_likes + 5*sim_replies + sim_reposts.
* **Cluster bootstrap (v1.1)**: for every bootstrap CI (H1, H2/C3, baseline difference) the resampling unit is the
  **target post**: target posts are drawn with replacement and all their replies come along. 10,000 resamples, seed 20261208,
  one shared set of resamples per run. `n_clusters` is reported next to each CI. Percentile 95% intervals.
* **H1 (v1.1)**: Spearman rho(simulated, real 24 h engagement), cluster-bootstrap 95% CI. **Pass if the lower bound > 0.**
  rho >= 0.3 (the smallest effect of interest) is a descriptive flag, `rho_ge_0_3`, not the pass rule.
* **H2/C3**: OLS log1p(real engagement) ~ log1p(target_views) + target_age_h; Spearman(residuals, simulated engagement). The regression is refit in every (cluster) bootstrap resample.
* **H3**: replies with `target_age_h <= 0.5` vs `> 0.5` (analysed replies after all exclusions), one-sided Mann-Whitney U (early > late) on `views`.
  Reports n per group, median views per group, U and p. `status: "not evaluable"` if either group has fewer than 5 replies. The test is not cluster-adjusted (descriptive of the field arm).
* **Baseline (v1.1)**: 5-fold cross-validation repeated 20 times (fold seed 20261209): OLS of log1p(real engagement) on word count
  and lexicon sentiment = (positive hits - negative hits) / words (`POS_WORDS` / `NEG_WORDS` in `ai_pi.py`, lowercase tokens `[A-Za-z']+`),
  fitted within training folds only; held-out predictions are averaged over the 20 repeats, then Spearman with real engagement.
  Predictions are the deviation from the training-fold mean (yhat - ybar_train): without that, pooled out-of-fold predictions are
  spuriously negatively correlated with the outcome under the null. The CV **is refitted inside every cluster-bootstrap resample**
  (closed-form weighted fits; folds are assigned on the original rows, so duplicated rows never sit in both train and test).
  Simulation "beats" the baseline if the 95% CI of (rho_sim - rho_baseline), on shared resamples, is above 0.
  Null Monte Carlo (n = 50, 200 datasets, independent features and sim): see `tests/test_fixes.py::test_null_mc_baseline_cluster_structure`.
* **C4**: median engagement per angle (field; simulated), Kendall tau between the two 4-angle orders (ties share a rank).
* **H4**: field rate = (likes + replies_to_us + reposts) / views, mean over replies with views > 0.
  Simulated rate = (sim_likes + sim_replies + sim_reposts) / 500, i.e. interactions per agent-exposure, assuming each of the
  500 agents is exposed once per seed run. Mean over all reply x seed rows of included replies.
* **Kill flags (v1.1)**, `results.json: kill_flags`: `C2_killed` = H1 CI includes 0 (lower bound <= 0); `C3_killed` = residual rho point estimate <= 0 or its CI includes 0;
  `baseline_not_beaten` = rho-difference CI not above 0. (null = not evaluable.)
* **Fidelity (pre-registered pass marks, amended v1.1)**
  * KS distance on per-reply thread engagement (likes + 5*replies; first 20 replies per thread), real vs all sim rows pooled: pass < 0.2.
  * Median time-to-first-response ratio sim/real: pass 0.5 to 2. No-response counts are reported for both arms (`n_field_no_response`, `n_sim_no_response`).
  * **Tone (v1.1)**: total variation distance between real and simulated sentiment shares (Positive/Neutral/Negative) < 0.15 **and** at least 50 labelled replies in each arm.
    Simulated counts are divided, **per target post**, by the number of seeds of that post (so seed labels cannot matter); the per-seed-averaged count must be >= 50.
    The chi-square test of homogeneity (same scaling) is reported descriptively and no longer decides the pass.
  * Diversity ratio = mean(sim)/mean(real) over posts present in both, for embed_spread and distinct2; both must be >= 0.8 (one behaviour).
  * **Blind test (v1.1)**: accuracy over all judgements; 95% percentile CI from a **bootstrap over items** (all judgements of an item move together; 10,000 resamples);
    pass if the **upper bound <= 0.65**. The real/sim item balance is reported (`n_real_items`, `n_sim_items`, `real_item_share`); a warning is raised outside 40/60. The judgement-level Wilson CI is shown for reference only.
* **Verdict (v1.1)**: six behaviours = KS, time ratio, tone, diversity, blind test, H1 (lower bound > 0).
  `overall = "not evaluable"` if fewer than 30 replies were analysed or fewer than 4 behaviours are evaluable; otherwise "pass" if at least 4 of 6 pass, else "fail".
  `overall_pass` is true/false, or null when not evaluable; `not_evaluable_behaviours` lists the behaviours whose test had no data.
