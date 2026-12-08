---
title: "AI PIs: Can 500 Simulated Agents Predict Real Engagement?"
subtitle: "Pre-registered study protocol, version 1.0"
author: "Taj Sarin, Tempus Innovation Corp."
date: "8 December 2026"
---

> **Protocol version 1.0.** This document fixes the question, hypotheses, measures, analysis plan and kill criteria before any results are analysed. Field data collection started on 8 December 2026 (6 of a planned 100 replies at the time of writing). The frozen pre-registration (v1.0 with Amendment v1.1), analysis code and simulation protocol are in the accompanying repository. Results will be added in version 2.

## Abstract

AI now drafts much of the outreach people send, yet teams measure the business result, not the AI's own performance. We propose AI PIs (Artificial Intelligence Performance Indexes), a loop-engineering framework that sets a baseline, logs every AI output, measures the response it earns at a fixed window, and changes one variable per cycle. We test it in a field study of 100 (up to 200) AI-drafted, human-approved replies on X, and ask whether a 500-agent simulation of the same threads in our in-house Hook Lab can predict which replies earn engagement. The primary result is the rank correlation between simulated and real engagement after controlling for target account size and reply timing. *Results pending.*

## 1. Introduction

The question is whether a cheap simulation can tell you which AI-written message will land before you send it. Companies already use AI to draft replies, posts, emails and sales messages at volume. They track the outcome (followers, leads, revenue) but rarely the AI's own output: which drafts earned a response, how fast, and with what tone.

Two gaps follow. First, there is no shared way to measure an AI's work as work, separate from the business KPI it feeds. Second, LLM multi-agent social simulators promise to rehearse public reaction before anything is published, but they are seldom checked against what real people did with the exact same content.

This paper addresses both. It defines AI PIs as a measurement loop, runs that loop in the open on X, and uses the field data as ground truth for a 500-agent simulation of the same threads. A positive result would make pre-testing outreach in simulation credible. A null result is just as useful: it tells practitioners where simulated audiences should not be trusted.

## 2. The AI PI framework

An AI PI measures the AI's output and the response it earns, so the AI itself can be tuned. KPIs say how the business is doing; AI PIs say how well the AI is doing the work handed to it.

The loop has five steps:

1. **Baseline.** Record the outcome metric before the AI acts.
1. **Act.** The AI drafts; a human approves anything sent under a person's name.
1. **Measure.** Check every output at one fixed window (24 hours on X).
1. **Learn.** Compare against the baseline and across variants.
1. **Adjust.** Change one variable (angle, timing, target size), then repeat.

| AI PI | Definition |
|---|---|
| Reach per output | Views of the reply at 24 h |
| Resonance | Likes on the reply at 24 h |
| Engagement rate | (likes + replies + reposts) / views |
| Conversation rate | Share of replies that drew at least one reply |
| Target engagement rate | Share where the original author liked or replied |
| Response sentiment | Positive, neutral or negative share of responses |
| Time to first response | Minutes from posting to the first response |
| Conversion per 10 outputs | Followers gained per 10 replies |
| Negative signals | Mutes, blocks, hidden replies, negative replies |
| Mission index | The single outcome that defines success (here, a reply from Elon Musk) |

## 3. Related work

No study we found checks an LLM-agent simulation against real engagement on individual replies, and none tests the kind of practitioner simulation tool teams now use to rehearse posts. The closest work splits into four groups.

**Simulations checked against reality, but only in aggregate.** [OASIS](https://arxiv.org/abs/2411.11581) (Yang et al., 2024) reproduces herd effects and polarization on simulated X and Reddit. [Tomašević et al. (2025)](https://arxiv.org/abs/2508.21740) ran Y Social 30 times against 30 real Voat windows: overall activity matched, but simulated toxicity and thread length ran high. [Composta et al. (2025)](https://arxiv.org/abs/2509.18985) found calibrated agents less varied in tone than real users. [Münker et al. (2025)](https://arxiv.org/abs/2506.21974) benchmark agent realism on X. None compares single posts.

**Simulations that predict popularity.** [PopSim (Liu et al., 2025)](https://arxiv.org/abs/2512.02533) feeds a 1,000-agent LLM sandbox into a popularity predictor and reaches Spearman 0.70 on SMPD, ahead of the best baseline at 0.68. It scores original posts through a separately trained predictor, from a single seed, and never compares simulated actions with real replies or retweets. [Bojic et al. (2026)](https://arxiv.org/abs/2604.19787) built over 120,000 persona-agent pairs from 1,511 real people: on 56 researcher-written posts, the best model predicted like or dislike at a Matthews correlation of 0.30, below a simple TF-IDF classifier at 0.36, and overall reaction accuracy (70.7%) did not beat always guessing the most common reaction. That result is why this study requires the simulation to beat a plain text baseline.

**Persona panels that rank items.** Persona prompts that score items one by one, without agents interacting on a simulated platform, have also been checked against real engagement. On 188 Upworthy headline packages, a generic-reader prompt ranked variants better than a ten-persona panel ([Maiorano, 2026](https://arxiv.org/abs/2609.25010)). Simple age-and-gender personas sorted brand tweets into high and low engagement at about 62% accuracy, ahead of richer customer profiles ([Bhattacharyya et al., 2026](https://arxiv.org/abs/2606.18263)). Both support testing against a plain baseline, and neither uses a multi-agent simulation, live posts or reply threads.

**Field experiments with AI accounts.** [Askari et al. (2024)](https://arxiv.org/abs/2403.13362) ran 28 GPT-2 reply bots on Twitter against 28,457 users for two weeks and found small effects; it is the nearest field design. The 2025 University of Zurich study on Reddit's r/changemyview used undisclosed AI personas and drew wide criticism; [Jaidka and Ahmed (2026)](https://arxiv.org/abs/2606.05256) later found identity targeting in over two-thirds of its released comments. [Li and Bakker (2026)](https://arxiv.org/abs/2604.02592) found LLM-written Community Notes on X were rated more helpful than human ones. This study differs: one real, named account, every reply human-approved, no personas, no persuasion goal.

**Known limits of simulated people.** Simulated societies skew positive and agreeable ([Bian et al., 2025](https://arxiv.org/abs/2510.21180)), converge on opinions quickly ([Brockers et al., 2025](https://arxiv.org/abs/2509.06858)), behave inconsistently ([Mooney et al., 2025](https://arxiv.org/abs/2509.03736)), and generate replies to news that are distributionally distant from real audience replies (Buitrago López et al., 2026, arXiv 2605.28598). Agreement with a human panel can also arise without faithful personas (Pakdamansavoji and Fadaeinejad, 2026, arXiv 2611.38245). These findings motivate H4 (simulated over-engagement) and the fidelity tests.

**Telling simulated from real text.** In a [Collective Turing Test](https://arxiv.org/abs/2511.08592) on Reddit, people mistook LLM-written discussions for human 39% of the time. [ThreadBench](https://arxiv.org/abs/2606.14715) scored 9,817 real Reddit threads on 12 metrics, and annotators judged 78.7% of generated-versus-real pairs indistinguishable. Both judge text at the discussion level; neither ties it to engagement on the same live posts, which is what our blind test and engagement comparison do together.

**Measurement frameworks.** [AlShikh et al. (2025)](https://arxiv.org/abs/2511.08242) propose eleven outcome metrics for AI agents, such as goal completion rate and an autonomy index; vendor guides track AI-SDR reply and meeting rates. Neither ties a simulator and the field into one measurement loop, which is what AI PIs add.

**Novelty verdict (Dec 8 2026; about 40 searches, full-text reads of the closest papers, re-checked before upload):** the combination is new. Reply-level sim-to-real testing of a multi-agent simulation, a first field check of a practitioner simulation tool, and a human-approved field arm have no direct prior. Item-level engagement prediction from persona panels does exist (headlines, brand tweets), so the contribution is the multi-agent, same-thread, live-field design rather than engagement prediction as such. The AI PI metric set overlaps with agent-KPI work and is framed as an outreach-specific loop, not a new metric theory. Full-text reads of PopSim, Tomašević, Bojic, Askari and Maiorano confirm that none pairs simulated and real engagement on the same live posts.

## 4. Research question, claims and hypotheses

**The one question:** across matched replies, does a 500-agent Hook Lab simulation rank replies by engagement in the same order real X users do, once target account size and reply timing are accounted for?

**Typed claims** (each is tested and can fail on its own):

| # | Claim | Type |
|---|---|---|
| C1 | AI PIs can be measured consistently for AI-drafted outreach at a fixed 24-hour window | Method |
| C2 | Simulated engagement correlates with real engagement at the reply level (Spearman rho above 0; 0.3 is the smallest effect of interest) | Empirical, primary |
| C3 | The correlation holds after removing what target size and timing explain | Empirical, robustness |
| C4 | The simulation ranks reply angles (insight, visual, one-liner, math) in the same order as the field | Empirical, secondary |
| C5 | Simulated sentiment matches real sentiment better than chance | Empirical, secondary |

**Pre-registered hypotheses** (frozen before the simulation runs):

- **H1:** Spearman rho between simulated and real engagement is above 0 (95% lower bound above 0); 0.3 is the smallest effect of interest.
- **H2:** The correlation between simulated engagement and the part of real engagement that target size and post age do not explain is above 0.
- **H3:** Replies posted within 30 minutes of the target post earn more views than later replies (field only).
- **H4:** Simulated agents over-engage: the simulation's average engagement rate exceeds the field's.

**Prior belief (p_hold), logged Dec 8 2026 before any test:** C2 holds with probability 0.30; H4 holds with 0.75. Simulated crowds are known to be more agreeable and more active than real ones, so a weak or null C2 is the most likely outcome.

**Rival explanations the design must separate:**

- Real reach is driven mostly by X's ranking (target size, timing, early position), not by reply content. That is why C3 removes those factors first.
- The simulation may simply reward longer, more positive text. A length and sentiment baseline model is run as a comparison: the simulation must beat it to count.

## 4a. Do agents behave like real people? The fidelity tests

The second question asks whether simulated agents act like the real crowd, not just whether they pick the same winners. For each target post we compare the real thread with a simulated thread seeded with the same post, on six behaviours. Each test has a pass mark set before any data is seen.

| Behaviour | Real measure | Simulated measure | Test | Pass mark |
|---|---|---|---|---|
| How much people engage | Likes and replies per reply at 24 h | Same, from the simulated thread | Kolmogorov-Smirnov distance, first 20 replies per post | Distance under 0.2 |
| Who gets engagement | Rank of each reply by real engagement | Rank by simulated engagement | Spearman rho (H1) | 95% lower bound above 0 |
| How fast people respond | Minutes to first reply on each post | Simulated steps converted to minutes | Median ratio, sim over real | Between 0.5 and 2 |
| Tone of responses | Share positive, neutral, negative | Same, scored by the same classifier | Total variation distance between sentiment shares | Under 0.15, with at least 50 labelled replies per arm |
| Variety of voices | Spread of real replies in an embedding space, plus distinct-word ratio | Same for simulated replies | Ratio sim over real | At least 0.8 (agents not more uniform than people) |
| Can you tell them apart? | 50 real replies to the target posts | 50 simulated replies to the same posts | Blind test: an AI judge and 3 human raters guess which is real | Upper 95% bound of accuracy at or below 65% |

**Real data used:** our own replies' metrics, plus summary statistics of the first 20 public replies under each target post. Only counts, timings, sentiment labels and embedding statistics are stored, never the replies' text or handles. For the blind test, real reply texts are shown to raters privately and not published.

**Planned figures:**

1. Simulated versus real engagement, one dot per reply, with the rank line (the headline figure).
1. Engagement distributions, real and simulated, as overlaid curves on a log scale.
1. Time to first response, real and simulated, as cumulative curves.
1. Tone of responses, real and simulated, side by side.
1. Variety of voices: real against simulated spread, per post.
1. Blind test: rater accuracy with its interval against the 50% line.
1. Reply angles ranked in the field and in the simulation, as a slope chart.

A "behaves like people" verdict needs at least four of the six behaviours to pass, and is reported as not evaluable below 30 analysed replies. Each failure is reported with its size, since knowing where agents differ is itself the most useful result for practitioners.

## 5. Field study on X

The field arm is 100 replies (extended towards 200 if time allows) from one account, @TiAIconsulting, on space and AI posts, each measured at 24 hours. Baseline on Dec 8 2026: 1 follower, 27 following, X Premium active.

- **Drafting:** an AI model drafts each reply to fixed rules (under 25 words, specific to the post, no links, hashtags or politics). A human approves every reply before it is posted.
- **Design:** the first 20 replies are the control group, 5 per angle (insight, visual, one-liner, math). Later batches change one variable at a time: timing, target size or angle.
- **Pace:** about 10 replies a day, spread out, to look and behave like a person.
- **Recorded at posting:** target account, target post age, target views and reply count, angle, reply text and link.
- **Recorded at 24 h:** views, likes, replies, reposts, whether the target author engaged, response sentiment, minutes to first response.
- **Account log:** followers and following snapshot at each check.

All data lives in the AI PI tracker sheet. Published data will hold aggregate figures and post IDs only, not other people's handles or text.

## 6. Simulation: Hook Lab

The simulation arm runs in Hook Lab, our in-house multi-agent simulation environment, on the author's own machine. Hook Lab builds a knowledge graph from seed documents, generates agent personas, and runs them on a simulated Twitter where they post, reply, like and follow.

- **Agents:** 500 personas drawn to match the audience of the target accounts (space fans, engineers, AI builders, investors, casual scrollers, skeptics, journalists). Persona mix is written down before the first run.
- **Seeding:** for each real reply, the seed holds the original post, its visible context, and our reply text. Nothing about the real outcome goes into the seed.
- **Runs:** each reply is simulated in 5 independent runs (the engine takes no random seed, so runs are repeats, not reproducible draws); the median engagement is used. A 50-agent pilot on 6 replies runs first to check cost and stability.
- **Outputs per reply:** simulated likes, replies, reposts, sentiment of simulated responses, and time to first simulated response.
- **Blinding:** simulations run before the 24-hour field numbers are opened where possible, and in any case without the field numbers in any prompt.
- **Cost control:** agents run either on a cloud language model (cost per reply measured in the pilot and approved before the full run) or on a local model on the author's GPU (no API cost; run time measured in the pilot). The choice, model and memory backend stay fixed for the whole study and are recorded per run. The full protocol and persona mix are in the repository.

Hook Lab is already used to forecast audience reaction and to score those forecasts against what later happened. This study applies the same idea at the scale of single posts.

## 7. Analysis plan, power and kill criteria

The primary test is one number: Spearman rho between median simulated engagement and real 24-hour engagement, across all replies.

- **Engagement score:** likes + 5 x replies + reposts, mirroring X's published weighting of replies over likes. A plain likes-only version is reported alongside.
- **Robustness (C3):** regress log real engagement on log target views and reply age, then correlate the residuals with simulated engagement.
- **Baseline model:** a simple predictor from reply length and sentiment, fitted with 5-fold cross-validation repeated 20 times. The simulation counts as useful only if it beats this baseline.
- **Angles (C4):** compare the order of the four angles by median engagement in field and simulation.
- **Uncertainty:** cluster bootstrap 95% intervals for every correlation: 10,000 resamples of target posts, each taken with all its replies, because several replies share a post.

**Sample size.** On synthetic data, target size and count noise shrink the measured correlation by about 40%: a true link of 0.3 shows up as about 0.18. Power at n = 100 is therefore modest (Appendix B). The plan is 100 replies, extended towards 200 if time allows, and the power actually reached is reported.

**Kill criteria** (written before any simulation runs):

- C2 dies if the bootstrap interval for rho includes 0 at n = 100.
- C3 dies if the residual correlation is at or below 0 or its interval includes 0. These rules follow pre-registration v1.1, amended on Dec 8 2026 before any outcome was opened.
- The simulation is called no better than a baseline if it does not beat the length-and-sentiment model.
- Either way, the result is reported. A clean null is a publishable finding.

## 8. Results

Not yet available. This protocol version is posted before any field outcome or simulation output has been analysed. Version 2 will report every pre-registered test, including failures and nulls, under the same Zenodo record. Planned exhibits: a scatter of simulated versus real engagement with the fitted rank line; a side-by-side of angle rankings; the AI PI scorecard for the field arm; the cost per simulated reply.

## 9. Limits, ethics and disclosure

The main limit is scale: one account, one niche, 100 to 200 replies. Results speak to space and AI audiences on X, not to social media in general.

- **One account, low followers.** A brand-new account is in X's new-author window, so reach may differ from an established account.
- **The platform moves.** X changes ranking weights by configuration; dates of all checks are logged.
- **Simulated people are not people.** Hook Lab agents are AI personas. Their reactions are treated as predictions to test, never as human data.
- **Ethics.** Every reply was approved by a human before posting and was a genuine, on-topic contribution under the author's real account. No deception, no fake accounts, no automated posting at scale, no targeting of private individuals. Drafts were written by an AI model, and approved replies were entered by an AI browser agent working in the author's own logged-in account; this paper discloses both.
- **Data.** Only aggregate figures and post IDs are published; no third-party handles or post text.
- **Licensing.** Hook Lab is built on open-source simulation components. The repository credits them and keeps their licenses, and any modified component code is released under the same license.

## Appendix A: Repository and publication

The paper, pre-registration, analysis code, simulation protocol and reusable agent skills are released together on Zenodo and GitHub ([github.com/AstroTaj91/ai-pi-sim2real](https://github.com/AstroTaj91/ai-pi-sim2real), release v1.0-protocol).

```
ai-pi-sim2real/
  README.md            what it is, how to reproduce
  paper/               preprint source, figures, references
  skills/              ai-pi-loop, x-growth-playbook (personal details removed)
  simulation/          Hook Lab configs, persona definitions, run scripts
  data/                aggregate results and post IDs only
  analysis/            scripts that produce every number in the paper
  tracker-template/    blank AI PI sheet as .xlsx and .csv
  LICENSE              code MIT or AGPL as required; text CC BY 4.0
```


## Appendix B: Pipeline validation

The analysis code was checked before any field outcome or simulation output was opened. It was built to the pre-registered spec, audited by a separate agent that had not seen it being written, fixed, and then re-tested by the lead.

**Independent audit.** The audit proved these defects, each with a failing test, and all of them are fixed:

- The leave-one-out baseline was biased towards the simulation (about 29% false wins under the null). It was replaced by centred 5-fold cross-validation repeated 20 times and refitted inside every bootstrap resample.
- H3 was specified but never analysed.
- The chi-square seed scaling was wrong.
- The tracker had no check-time column.
- Synthetic data was detected only through a sidecar file.
- Threads were not cut at 20 replies.
- The schema had gaps.
- The code crashed on an empty thread file.

The design changes in Amendment v1.1 (cluster bootstrap, H1 lower-bound rule, amended pass marks, verdict rule) were made in the same round, before any outcome was seen.

**Test suite.** 44 tests pass: 18 core, 9 audit and 17 fix tests. The suite includes a null Monte Carlo of the baseline comparison under the cluster structure.

**Injection-recovery.** Synthetic data with a known latent correlation between simulated and real engagement shows how often H1 passes (cluster bootstrap):

| Latent rho | n = 50 | n = 100 | n = 200 |
|---|---|---|---|
| 0 (false positives) | 0.025 | 0.020 | 0.030 |
| 0.3 | 0.255 | 0.435 | 0.730 |
| 0.5 | 0.610 | 0.865 | 1.00 |

The false positive rate stays at or below the nominal 2.5%. Measurement noise attenuates the effect: a latent 0.3 appears as about 0.18 observed. A study of 50 replies can therefore detect only a strong effect. Around 200 replies are needed for a moderate one.

**End to end on synthetic data** (n = 100, latent 0.4): H1 rho 0.237, 95% CI 0.072 to 0.403. The baseline was not beaten. These numbers test the pipeline only and say nothing about Hook Lab. Every synthetic output is stamped SYNTHETIC.

**Simulation pilot set-up** (fixed Dec 8, before the pilot ran):

- **Crowd:** 50 fictional English-speaking personas in the pre-registered mix, plus two posting accounts that are excluded from every count.
- **Run:** simulated X only, 24 rounds of 60 simulated minutes, the 6 posted replies × 5 seed labels.
- **Modelling limits:** the engine takes no random seed, so the five runs are independent repeats rather than reproducible draws. It has no threaded replies, so our reply is seeded as a post that names its target. Target post text is a short paraphrase, because the exact text was not stored.
- **Language fix:** the engine's default persona bios were not in English and were replaced.
- **Guards:** an estimated spend cap of $20, and a stop if more than 20% of simulated replies are not in English.

The pilot's cost per reply, run time and seed spread will set the rounds and budget for the 500-agent run. The full set-up is in `simulation/HOOK_LAB_PROTOCOL.md`.

## Declarations

**Competing interests.** The author founded Tempus Innovation Corp., an AI consulting company, and the X account studied (@TiAIconsulting) belongs to it. A positive result would favour the kind of tooling the company uses.

**Use of AI.** Reply drafts, the analysis code, the simulation runner and parts of this manuscript were produced with an AI assistant (Anthropic's Claude) and reviewed by the author. Code was checked by an independent AI audit and a test suite (Appendix B).

**Data and code availability.** Code: MIT licence. Text, figures and aggregate data: CC BY 4.0. Third-party reply text and handles are not released.
