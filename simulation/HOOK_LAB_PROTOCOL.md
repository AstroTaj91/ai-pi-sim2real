# Hook Lab run protocol

Hook Lab is the in-house multi-agent simulation environment used for the simulation arm. It builds a knowledge graph from seed documents, generates agent personas and runs them on a simulated Twitter-like platform where they post, reply, like, repost and follow.

## Fixed before the first run

| Setting | Value |
| --- | --- |
| Agents | 500 (pilot: 50) |
| Seeds per reply | 5, fixed list: 11, 22, 33, 44, 55 |
| Rounds per run | Set by the pilot, then fixed for all runs |
| Model | Recorded per run, unchanged for the whole study. Either a cloud LLM API (cost per reply measured in the pilot, budget approved before the full run) or a local model on the operator's GPU (no API cost; run time measured in the pilot). Agent memory backend recorded likewise. |
| Persona mix | Table below, written before the pilot |

## Persona mix (share of 500 agents)

| Persona group | Share |
| --- | --- |
| Space enthusiasts and launch watchers | 25% |
| Engineers and scientists | 15% |
| AI builders and developers | 15% |
| Tech investors and founders | 10% |
| Casual scrollers | 20% |
| Skeptics and critics | 10% |
| Journalists and creators | 5% |

The mix is set to match the audiences of the target accounts. It is not tuned after seeing any field outcome.

## Seeding each reply

The seed for each run holds only:

1. the target post text and its visible context (author type, topic, media description);
2. our reply text.

It never holds any field outcome (views, likes, replies, reposts, author engagement, sentiment, response time) or the thread's real replies.

## Outputs per run (one row per reply and seed)

`reply_id, seed, sim_likes, sim_replies, sim_reposts, sim_first_response_min`, plus the simulated thread in long format (`target_post_id, seed, reply_rank, likes, replies, minutes_after_post, sentiment`) and diversity statistics computed from simulated reply text (`embed_spread, distinct2`, source = sim). Simulated text is kept privately for the blind test.

## Steps

1. **Pilot.** 50 agents, 6 replies, 5 seeds. Record cost per reply, run time, and seed-to-seed spread. Taj approves the full-run budget.
2. **Freeze.** Rounds and time conversion (simulated step to minutes) fixed from the pilot; written into this file with the date.
3. **Full run.** 500 agents, all replies with a 24 h check, 5 seeds each. Runs happen before field outcomes are opened where possible.
4. **Export.** CSVs into `data/` in the schema of `analysis/SCHEMA.md`.
5. **Log.** Each run's date, model, agents, seeds and cost go in the tracker's Simulation sheet.

## Pilot set-up (written Dec 8 2026, before the pilot ran and before any 24 h outcome was read)

Runner: `simulation/aipi-pilot/aipi_pilot.py` (uses the Hook Lab engine; launcher `RUN-AIPI-PILOT.bat`).

| Setting | Pilot value |
| --- | --- |
| Crowd | `x-crowd.md`: 50 fictional English-speaking personas in the persona mix above (13, 7, 8, 5, 10, 5, 2), plus 2 posting accounts (a "Target Poster" that posts each target post, and our account) that are excluded from all counts |
| Platform | Simulated X only |
| Rounds | 24, at 60 simulated minutes per round (24 simulated hours, matching the 24 h field check). Outcomes are also exported at round 12 so the pilot can show whether the later rounds add anything |
| Model | Recorded from the simulator config per run (gpt-4o-mini at the time of writing) |
| Seeds | 11, 22, 33, 44, 55 are run labels. The engine takes no random seed, so the five runs are independent repeats rather than reproducible draws |
| How a reply is modelled | The engine has no threaded replies in its seed posts, so our reply is seeded as a second post that names the target post. sim_likes = likes of it; sim_replies = comments on it; sim_reposts = reposts plus quotes of it |
| Simulated thread | Comments on the target post, ranked by comment likes then time, first 20; replies per comment = 0 (the engine has no nested comments) |
| Sentiment of simulated replies | The analysis lexicon (`POS_WORDS`, `NEG_WORDS`). The real threads must be labelled by the same rule before the tone test |
| Language | The engine's default persona bios were not in English; they are replaced with the English descriptions in `x-crowd.md`. The pilot stops after 3 runs if more than 20% of simulated replies are not in English |
| Cost guard | Estimate = actions x (3,000 input + 150 output tokens) at list price; the runner stops before a run that would pass $20 |
| Target post text | Short paraphrases of what each target post showed (`replies.yaml`), because the exact text was not stored; recorded as a limitation |
