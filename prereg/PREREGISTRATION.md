# Pre-registration: AI PIs and sim-to-real engagement

Authors: Taj Sarin, Tempus Innovation Corp.
Frozen: 2026-12-08, before any simulation run and before the first 24-hour field check.
Status of data at freezing: 6 field replies posted (2026-12-08 03:18 to 03:20 UTC); no outcome data opened; no simulation run.

## 1. Research questions

**RQ1 (prediction).** Across matched replies, does a 500-agent Hook Lab simulation rank replies by engagement in the same order real X users do, once target account size and reply timing are accounted for?

**RQ2 (fidelity).** Do simulated agents behave like the real crowd on six measurable behaviours?

## 2. Typed claims

| # | Claim | Type |
| --- | --- | --- |
| C1 | AI PIs can be measured consistently for AI-drafted outreach at a fixed 24-hour window | Method |
| C2 | Simulated engagement correlates with real engagement at the reply level (Spearman rho >= 0.3) | Empirical, primary |
| C3 | The correlation holds after removing what target size and timing explain | Empirical, robustness |
| C4 | The simulation ranks reply angles in the same order as the field | Empirical, secondary |
| C5 | Simulated sentiment matches real sentiment better than chance | Empirical, secondary |

## 3. Hypotheses

- **H1:** Spearman rho between median simulated engagement and real 24 h engagement >= 0.3.
- **H2:** Partial rho, controlling for log target views and reply age, > 0.
- **H3:** Replies posted within 30 minutes of the target post earn more views than later replies (field only).
- **H4:** Simulated agents over-engage: the simulation's mean engagement rate exceeds the field's.

## 4. Prior beliefs (p_hold), logged before any test

- C2 / H1 holds: 0.30
- H4 holds: 0.75
- Behaviour verdict "agents behave like people" (>= 4 of 6 pass): 0.25

Reasoning: published work finds simulated crowds more positive, more uniform and sometimes worse than simple text baselines at predicting individual reactions.

## 5. Design

**Field arm.** One account (@TiAIconsulting, X Premium). Target n = 100 replies, first read at n = 50. First 20 replies = control group, 5 per angle (Insight, Visual, One-liner, Math). Later batches change one variable at a time (timing, target size, angle). About 10 replies per day. Every reply drafted by AI to fixed rules and approved by a human before posting. Outcomes recorded at 24 h +/- 2 h: views, likes, replies, reposts, target author engagement (No / Liked / Replied), response sentiment, minutes to first response. Thread statistics: counts, timings and sentiment labels of the first 20 public replies under each target post; diversity statistics computed at capture; no third-party text or handles stored.

**Simulation arm.** Hook Lab, 500 agents, persona mix written down before the first run. Seed = target post, its visible context, and our reply text. No field outcome in any seed or prompt. 5 random seeds per reply; median used. A 50-agent pilot on 6 replies runs first to set cost and check stability. LLM spend approved by Taj before each batch.

## 6. Measures

- Engagement score = likes + 5 x replies + reposts (likes-only reported alongside).
- Engagement rate (field) = (likes + replies + reposts) / views.

## 7. Analysis plan

- **Primary (H1):** Spearman rho, median simulated vs real engagement; bootstrap 95% CI, 10,000 resamples, fixed seed.
- **Robustness (H2/C3):** residuals of log1p(real engagement) on log1p(target views) and target age, correlated with simulated engagement.
- **Baseline:** reply length plus lexicon sentiment. The simulation counts as useful only if its rho beats the baseline's (bootstrap CI of the difference above 0).
- **Angles (C4):** angle order by median engagement, field vs simulation; Kendall tau.
- **H4:** mean engagement rate, simulation vs field.
- **Exclusions:** replies without a 24 h check are excluded and counted; outcomes are never imputed.

## 8. Fidelity tests and pass marks

| Behaviour | Test | Pass mark |
| --- | --- | --- |
| Engagement volume | KS distance, real vs simulated per-reply engagement in threads | < 0.2 |
| Who gets engagement | Spearman rho (H1) | >= 0.3 |
| Response speed | Median time-to-first-response ratio, sim / real | 0.5 to 2 |
| Tone | Chi-square on sentiment counts | p >= 0.05 |
| Variety of voices | Diversity ratio sim / real (embedding spread, distinct-2) | >= 0.8 |
| Distinguishability | Blind test, AI judge + 3 human raters, 50 real + 50 simulated replies; Wilson 95% CI | Accuracy <= 0.60 |

Verdict "agents behave like people" requires at least 4 of 6 passes.

## 9. Sample size

At alpha 0.05 and 80% power: about 50 replies to detect rho = 0.4; about 90 to detect rho = 0.3. Planned n = 100.

## 10. Kill criteria

- C2 dies if the bootstrap 95% CI for rho includes 0 at n = 100.
- C3 dies if the residual correlation is <= 0.
- The simulation is "no better than baseline" if it does not beat the length-and-sentiment model.
- All results are reported, including nulls.

## 11. Deviations

Any change to this plan after freezing is listed here and in the paper with its date and reason.

### Amendment v1.1 — 2026-12-08, before any field outcome was opened or any simulation run

Reason: an independent audit of the analysis code and an injection-recovery study on synthetic data showed that parts of v1.0 were unsound. All changes below were made before any 24-hour field check and before any Hook Lab run.

1. **H1 decision rule.** H1 now passes if the 95% lower bound of rho is above 0. Rho = 0.3 is kept as the smallest effect of interest and reported descriptively. Reason: target size and count noise shrink the measured correlation by about 40% (a latent 0.3 appears as about 0.18), so an observed-rho threshold of 0.3 would get harder to pass as n grows.
2. **Cluster bootstrap.** Every confidence interval resamples target posts with all their replies, not single replies, because several replies share a target post.
3. **H2 clarified.** H2 is the semi-partial correlation between simulated engagement and the residuals of log1p(real engagement) on log1p(target views) and target post age at reply time. "Reply age" in section 3 means the target post's age when the reply was posted.
4. **H3 analysis specified.** One-sided Mann-Whitney U on views, replies posted at target age of 0.5 h or less vs later; "not evaluable" if either group has fewer than 5 replies.
5. **Baseline model.** 5-fold cross-validation repeated 20 times replaces leave-one-out, which was shown to favour the simulation under a null.
6. **24-hour window enforced.** Each reply records its check time; replies checked outside 22 to 26 hours after posting are excluded and counted.
7. **Thread statistics** use only the first 20 public replies per post, as section 5 states.
8. **Equivalence-style pass marks.** Tone passes if the total variation distance between real and simulated sentiment shares is under 0.15 with at least 50 labelled replies per arm. The blind test passes if the upper 95% bound of accuracy (bootstrap over items) is at or below 0.65. Reason: v1.0 marks let a small, noisy sample pass by failing to reach significance.
9. **Verdict rule.** "Not evaluable" with fewer than 30 analysed replies or fewer than 4 evaluable behaviours; otherwise pass with at least 4 of 6.
10. **Kill flags** for C2, C3 and the baseline comparison are written into the results file.
11. **Power, stated openly.** On the synthetic generator, power to detect a latent correlation of 0.3 is low at n = 100 (see the injection-recovery table in the paper's appendix). Target n stays 100, with extension towards 200 to 240 if time allows; whichever n is reached is reported with its power.
