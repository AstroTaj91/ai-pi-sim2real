AI PI PILOT (Hook Lab)

What it does
  Runs each of the 6 replies posted Dec 8 through Hook Lab 5 times (labels 11, 22, 33, 44, 55)
  on a 50 person simulated X crowd, 24 simulated hours per run, and exports the results in the
  paper's data format.

How to run
  Double-click RUN-AIPI-PILOT.bat in the HOOKLAB folder. Leave the window open.
  It starts the backend if needed, builds the crowd the first time, then runs.
  If it stops partway (sleep, restart), double-click it again: finished runs are skipped.

Guards
  - Never reads real results. Seeds hold only the target post's context and our reply text.
  - Stops before a run that would push the estimated spend past 20 dollars (replies.yaml).
  - After 3 runs, stops if more than 20% of simulated replies are not in English.
  - Uses its own crowd and state, so your reel crowd and forecast runs are untouched.

Output (aipi-pilot\out)
  pilot_report.md      cost per reply, run time, seed spread, late engagement share
  sim_replies.csv      one row per reply and seed (the analysis input)
  threads_sim.csv      simulated thread under each target post, first 20 replies
  pilot_runs.csv       run log for the tracker's Simulation sheet
  private\sim_texts.jsonl  simulated reply text, kept private for the blind test

Simulated agents, not real people. Text is sent to your LLM provider and Zep, as with reels.
