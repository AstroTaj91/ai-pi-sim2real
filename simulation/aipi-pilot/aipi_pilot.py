#!/usr/bin/env python3
"""
AI PI pilot: run the 6 posted replies through Hook Lab (50 agents, 5 seeds each)
and export the results in the schema of analysis/SCHEMA.md.

  python aipi_pilot.py crowd    # one time: build the 50-person X crowd (English personas)
  python aipi_pilot.py run      # 6 replies x 5 seeds, resumable (skips runs already saved)
  python aipi_pilot.py export   # rewrite CSVs and the pilot report from saved runs (no new cost)
  python aipi_pilot.py all      # crowd if missing, then run, then export

Rules this runner keeps:
  * Seeds hold only the target post's visible context and our reply text. It never reads field outcomes.
  * Its own crowd and state file, so the reel crowd and the foresight runs are untouched.
  * Estimated spend is checked before every run and the run stops at the cap in replies.yaml.
  * After 3 runs it stops if too many simulated replies are not in English.

"Seed" 11..55 is a run label. The simulator samples its LLM agents freshly each run and takes no
random seed, so the five runs per reply are independent repeats, not bit-for-bit reproducible draws.
"""

import argparse
import csv
import json
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hook-lab"))
from hooklab import Api, wait, log, norm, fetch_actions, DONE_STATES, POLL  # noqa: E402
import requests  # noqa: E402
import yaml  # noqa: E402

STATE = HERE / "state" / "crowd.json"
RUNS = HERE / "runs"
OUT = HERE / "out"
PRIVATE = HERE / "private"

REQUIREMENT = (
    "Simulate how an English-speaking audience on X (Twitter) of space fans, engineers, scientists, AI builders, "
    "investors, casual scrollers, skeptics and journalists reacts to posts from big space and tech accounts and to "
    "short replies under them. Everyone writes only in English, in short X-style posts and replies. Each person "
    "reacts in their own way: liking, replying, reposting, quoting, disagreeing, or scrolling past."
)
DIRECTION = ("No set direction. Each person reacts the way they naturally would. Everyone writes only in English.")
ENGLISH = " Always writes in English, in short X-style replies."

# USD per million tokens (input, output). Unknown models use the expensive row so the cap trips early.
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1-nano": (0.10, 0.40),
          "gpt-4o": (2.50, 10.0), "gpt-4.1": (2.00, 8.00), "deepseek-chat": (0.27, 1.10)}
TOKENS_IN, TOKENS_OUT = 3000, 150   # per agent action, a deliberately high guess

POS = set("agree amazing beautiful best brilliant clear cool elegant exactly excellent fun good great helpful impressive "
          "insightful interesting love loved nice right smart strong thank thanks true useful win wins".split())
NEG = set("awful bad boring broken confusing doubt fail fails false hate hated lame misleading never nonsense "
          "overrated poor sad stupid terrible ugly unlikely useless weak worse worst wrong".split())
WORD = re.compile(r"[A-Za-z']+")
CJK = re.compile(r"[　-鿿가-힯＀-￯]")


# ------------------------------------------------------------------ small helpers

def load_pack():
    return yaml.safe_load((HERE / "replies.yaml").read_text(encoding="utf-8"))


def sim_dir(args, sim_id):
    return Path(args.mirofish_dir).expanduser() / "backend" / "uploads" / "simulations" / sim_id


def wait_for_backend(base, limit=600):
    start = time.time()
    while True:
        try:
            requests.get(base, timeout=5)
            return
        except requests.RequestException:
            if time.time() - start > limit:
                sys.exit(f"Hook Lab backend not reachable at {base}. Double-click 2-START-MIROFISH.bat and try again.")
            log("Waiting for the Hook Lab backend to come up...")
            time.sleep(10)


def personas():
    """name -> (group, English description) from x-crowd.md."""
    out, group = {}, "Posting accounts"
    for line in (HERE / "x-crowd.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## Group:"):
            group = line.split(":", 1)[1].strip()
        m = re.match(r"\*\*(.+?)\*\*(.*)", line.strip())
        if m:
            out[m.group(1).strip()] = (group, (m.group(1) + m.group(2)).strip())
    return out


def is_english(text):
    t = text or ""
    return len(CJK.findall(t)) <= 0.05 * max(len(t), 1)


def sentiment(text):
    toks = [w.lower() for w in WORD.findall(text or "")]
    s = sum(t in POS for t in toks) - sum(t in NEG for t in toks)
    return "Positive" if s > 0 else "Negative" if s < 0 else "Neutral"


def distinct2(texts):
    grams = []
    for t in texts:
        toks = [w.lower() for w in WORD.findall(t)]
        grams += list(zip(toks, toks[1:]))
    return round(len(set(grams)) / len(grams), 4) if grams else None


def price(model):
    for k in sorted(PRICES, key=len, reverse=True):
        if k in (model or "").lower():
            return PRICES[k], True
    return PRICES["gpt-4o"], False


def est_cost(n_actions, model):
    (pin, pout), _ = price(model)
    return n_actions * (TOKENS_IN * pin + TOKENS_OUT * pout) / 1e6


def find_agent(cfg, words, fallback):
    for a in cfg.get("agent_configs", []):
        name = (a.get("entity_name") or "").lower()
        if all(w in name for w in words):
            return a["agent_id"]
    log(f"WARNING: no agent named like '{' '.join(words)}'; using agent {fallback}")
    return fallback


# ------------------------------------------------------------------ crowd (one time)

def fix_profiles(args, sim_id):
    """The simulator writes persona bios in Chinese by default. Replace each bio with our English one."""
    path = sim_dir(args, sim_id) / "twitter_profiles.csv"
    if not path.exists():
        log(f"WARNING: {path} not found; personas left as generated")
        return
    shutil.copy(path, path.with_name("twitter_profiles.original.csv"))
    ours = personas()
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    matched = 0
    for r in rows:
        name = (r.get("name") or "").strip()
        hit = ours.get(name) or next((v for k, v in ours.items() if k.lower() == name.lower()), None)
        if hit:
            matched += 1
            r["user_char"] = r["description"] = hit[1] + ENGLISH
        else:
            r["user_char"] = r["description"] = f"{name} is an X user who follows space and tech news." + ENGLISH
            log(f"   no English persona for '{name}', gave a generic one")
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"English personas written for {matched} of {len(rows)} agents")


def cmd_crowd(args):
    wait_for_backend(args.base_url)
    api = Api(args.base_url)
    log("1/4 Reading x-crowd.md and generating the ontology (LLM)...")
    with (HERE / "x-crowd.md").open("rb") as fh:
        data = api.post("/api/graph/ontology/generate", timeout=900,
                        files={"files": ("x-crowd.md", fh, "text/markdown")},
                        data={"simulation_requirement": REQUIREMENT, "project_name": "AI PI pilot crowd"})
    project_id = data["project_id"]
    log("2/4 Building the knowledge graph...")
    task_id = api.post("/api/graph/build", {"project_id": project_id})["task_id"]
    wait(lambda: api.get(f"/api/graph/task/{task_id}"),
         lambda d: "ok" if d.get("status") == "completed" else ("fail" if d.get("status") == "failed" else None),
         "graph build")
    graph_id = api.get(f"/api/graph/project/{project_id}").get("graph_id")
    log("3/4 Creating the simulation (X only)...")
    sim_id = api.post("/api/simulation/create", {"project_id": project_id, "graph_id": graph_id,
                                                 "enable_twitter": True, "enable_reddit": False})["simulation_id"]
    log("4/4 Generating personas (LLM, the slow part)...")
    prep = api.post("/api/simulation/prepare", {"simulation_id": sim_id, "use_llm_for_profiles": True,
                                                "parallel_profile_count": 5}, timeout=300)
    if not prep.get("already_prepared"):
        tid = prep.get("task_id")
        wait(lambda: api.post("/api/simulation/prepare/status", {"task_id": tid, "simulation_id": sim_id}),
             lambda d: "ok" if d.get("status") in ("completed", "ready") or d.get("already_prepared")
             else ("fail" if d.get("status") == "failed" else None), "prepare")
    fix_profiles(args, sim_id)
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({"project_id": project_id, "graph_id": graph_id, "simulation_id": sim_id,
                                 "created": time.strftime("%Y-%m-%d %H:%M")}, indent=2), encoding="utf-8")
    cfg = json.loads((sim_dir(args, sim_id) / "simulation_config.json").read_text(encoding="utf-8"))
    log(f"Crowd ready: {len(cfg.get('agent_configs', []))} agents (50 audience + 2 posting accounts expected)")


# ------------------------------------------------------------------ runs

def target_post(r):
    return f"Post by {r['target']} ({r['target_context']})\n\n{r['target_text']}"


def reply_post(r):
    return f"Reply to {r['target']}'s post about: {r['target_text'][:120]}\n\n{r['reply_text']}"


def patch(base_cfg, r, seed, poster_id, us_id):
    cfg = json.loads(json.dumps(base_cfg))
    ev = cfg.setdefault("event_config", {})
    ev["initial_posts"] = [
        {"content": target_post(r), "poster_type": "Person", "poster_agent_id": poster_id},
        {"content": reply_post(r), "poster_type": "Organization", "poster_agent_id": us_id},
    ]
    ev["hot_topics"] = [r["target"], "space", "AI"]
    ev["narrative_direction"] = DIRECTION
    ev.pop("scheduled_events", None)
    cfg["aipi_run_label"] = {"reply_id": r["reply_id"], "seed": seed}
    shift = 9   # round 1 = 9 am local, as in hooklab.py
    sh = lambda hrs: sorted({(h - shift) % 24 for h in hrs})
    for a in cfg.get("agent_configs", []):
        a["active_hours"] = sh(a.get("active_hours", list(range(8, 23))))
    tc = cfg.setdefault("time_config", {})
    for k in ("peak_hours", "off_peak_hours", "morning_hours", "work_hours"):
        if k in tc:
            tc[k] = sh(tc[k])
    return cfg


def run_one(api, args, sim_id, cfg_path, base_cfg, r, seed, rounds, poster_id, us_id, model):
    cfg_path.write_text(json.dumps(patch(base_cfg, r, seed, poster_id, us_id), ensure_ascii=False, indent=2),
                        encoding="utf-8")
    label = f"{r['target']} seed {seed}"
    log(f"{label}: starting")
    t0 = time.time()
    for attempt in range(1, 19):
        try:
            api.post("/api/simulation/start", {"simulation_id": sim_id, "platform": "twitter",
                                               "max_rounds": rounds, "force": True,
                                               "enable_graph_memory_update": False}, timeout=300)
            break
        except SystemExit as e:
            if attempt < 18 and ("WinError 32" in str(e) or "being used" in str(e) or "clean previous" in str(e).lower()):
                time.sleep(10)
                continue
            raise
    time.sleep(5)
    wait(lambda: api.get(f"/api/simulation/{sim_id}/run-status"),
         lambda d: ("fail" if d.get("runner_status") == "failed"
                    else "ok" if (d.get("runner_status") in DONE_STATES
                                  or (d.get("twitter_completed") and (d.get("twitter_current_round") or 0) >= rounds))
                    else None),
         label, every=POLL * 1.5)
    actions = fetch_actions(api, sim_id)
    try:
        api.post("/api/simulation/close-env", {"simulation_id": sim_id, "timeout": 30}, timeout=60)
    except SystemExit:
        pass
    for _ in range(30):
        try:
            if not api.post("/api/simulation/env-status", {"simulation_id": sim_id}).get("env_alive"):
                break
        except SystemExit:
            break
        time.sleep(2)
    time.sleep(5)
    rec = {"reply_id": r["reply_id"], "target_post_id": r["target_post_id"], "seed": seed, "rounds": rounds,
           "minutes_per_round": base_cfg.get("time_config", {}).get("minutes_per_round", 60),
           "agents_total": len(base_cfg.get("agent_configs", [])), "poster_id": poster_id, "us_id": us_id,
           "model": model, "runtime_s": round(time.time() - t0), "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "target_post": target_post(r), "reply_post": reply_post(r), "actions": actions}
    rec["est_cost_usd"] = round(est_cost(len(actions), model), 4)
    (RUNS / f"{r['reply_id']}-s{seed}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"{label}: {len(actions)} actions, {rec['runtime_s']} s, est ${rec['est_cost_usd']}")
    return rec


def cmd_run(args):
    pack = load_pack()
    st = pack["settings"]
    if not STATE.exists():
        sys.exit("No crowd yet. Run:  python aipi_pilot.py crowd")
    wait_for_backend(args.base_url)
    sim_id = json.loads(STATE.read_text(encoding="utf-8"))["simulation_id"]
    api = Api(args.base_url)
    cfg_path = sim_dir(args, sim_id) / "simulation_config.json"
    base_path = cfg_path.with_name("simulation_config.aipi-base.json")
    if not base_path.exists():
        shutil.copy(cfg_path, base_path)
    base_cfg = json.loads(base_path.read_text(encoding="utf-8"))
    model = base_cfg.get("llm_model", "unknown")
    (_, known) = price(model)
    if not known:
        log(f"Model '{model}' has no price in the table; estimating with gpt-4o prices (conservative)")
    poster_id = find_agent(base_cfg, ["target", "poster"], 0)
    us_id = find_agent(base_cfg, ["tempus"], 1)
    RUNS.mkdir(exist_ok=True)
    spent = sum(json.loads(p.read_text(encoding="utf-8")).get("est_cost_usd", 0) for p in RUNS.glob("*.json"))
    rounds, cap = int(st["rounds"]), float(st["cost_cap_usd"])
    per_run_guess = est_cost(len(base_cfg.get("agent_configs", [])) * rounds * 0.4, model)
    log(f"Model {model}; {len(pack['replies'])} replies x {len(st['seeds'])} seeds, {rounds} rounds each; "
        f"estimated so far ${spent:.2f} of the ${cap:.0f} cap")
    try:
        for seed in st["seeds"]:          # round-robin, so drift hits every reply equally
            for r in pack["replies"]:
                if (RUNS / f"{r['reply_id']}-s{seed}.json").exists():
                    continue
                if spent + per_run_guess > cap:
                    log(f"STOP: next run could pass the ${cap:.0f} cap (estimated ${spent:.2f} so far)")
                    return
                rec = run_one(api, args, sim_id, cfg_path, base_cfg, r, seed, rounds, poster_id, us_id, model)
                spent += rec["est_cost_usd"]
                per_run_guess = max(per_run_guess, rec["est_cost_usd"])
                done = sorted(RUNS.glob("*.json"))
                if len(done) == 3:
                    share = language_share(done)
                    if share is not None and share > float(st["stop_if_non_english_over"]):
                        log(f"STOP: {share:.0%} of simulated replies are not in English. Fix the personas first.")
                        return
    finally:
        shutil.copy(base_path, cfg_path)


def language_share(paths):
    texts = [t for p in paths for t in texts_of(json.loads(p.read_text(encoding="utf-8")))]
    return None if not texts else sum(not is_english(t) for t in texts) / len(texts)


def texts_of(rec):
    return [(a.get("action_args") or {}).get("content") or (a.get("action_args") or {}).get("quote_content") or ""
            for a in rec["actions"] if a.get("action_type") in ("CREATE_COMMENT", "QUOTE_POST", "CREATE_POST")
            and a.get("agent_id") not in (rec["poster_id"], rec["us_id"])]


# ------------------------------------------------------------------ scoring and export

def score(rec, max_round=None):
    """Engagement with our reply post, and the simulated thread under the target post."""
    mpr = rec["minutes_per_round"]
    ours, target = norm(rec["reply_post"])[:160], norm(rec["target_post"])[:160]
    skip = (rec["poster_id"], rec["us_id"])
    m = {"sim_likes": 0, "sim_replies": 0, "sim_reposts": 0}
    first = None
    comments, comment_likes = {}, {}
    for a in rec["actions"]:
        rnd = a.get("round_num") or 0
        if max_round is not None and rnd > max_round:
            continue
        args = a.get("action_args") or {}
        t = a.get("action_type", "")
        if t == "LIKE_COMMENT" and args.get("comment_id") is not None:
            comment_likes[args["comment_id"]] = comment_likes.get(args["comment_id"], 0) + 1
            continue
        if a.get("agent_id") in skip:
            continue
        on = norm(args.get("post_content") or args.get("original_content"))[:160]
        if on == ours:
            key = {"LIKE_POST": "sim_likes", "CREATE_COMMENT": "sim_replies",
                   "REPOST": "sim_reposts", "QUOTE_POST": "sim_reposts"}.get(t)
            if key:
                m[key] += 1
                first = rnd if first is None else min(first, rnd)
        elif on == target and t == "CREATE_COMMENT":
            cid = args.get("comment_id", f"r{rnd}-{a.get('agent_id')}")
            comments[cid] = {"round": rnd, "text": args.get("content") or ""}
    m["sim_first_response_min"] = "" if first is None else first * mpr
    thread = sorted(({"likes": comment_likes.get(cid, 0), "minutes_after_post": c["round"] * mpr,
                      "sentiment": sentiment(c["text"]), "text": c["text"]} for cid, c in comments.items()),
                    key=lambda x: (-x["likes"], x["minutes_after_post"]))
    return m, thread


def eng(m):
    return m["sim_likes"] + 5 * m["sim_replies"] + m["sim_reposts"]


def cmd_export(args):
    pack = load_pack()
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("*.json"))]
    if not recs:
        sys.exit(f"No runs in {RUNS}")
    OUT.mkdir(exist_ok=True)
    PRIVATE.mkdir(exist_ok=True)
    rounds_full = max(r["rounds"] for r in recs)
    half = rounds_full // 2
    names = {r["reply_id"]: r["target"] for r in pack["replies"]}
    sim_rows, half_rows, thread_rows, run_rows, texts_by_post = [], [], [], [], {}
    with (PRIVATE / "sim_texts.jsonl").open("w", encoding="utf-8") as priv:
        for rec in recs:
            m, thread = score(rec)
            mh, _ = score(rec, max_round=half)
            sim_rows.append({"reply_id": rec["reply_id"], "seed": rec["seed"], **m})
            half_rows.append({"reply_id": rec["reply_id"], "seed": rec["seed"], **mh})
            for rank, c in enumerate(thread[:20], 1):
                thread_rows.append({"target_post_id": rec["target_post_id"], "seed": rec["seed"], "reply_rank": rank,
                                    "likes": c["likes"], "replies": 0, "minutes_after_post": c["minutes_after_post"],
                                    "sentiment": c["sentiment"]})
                priv.write(json.dumps({"target_post_id": rec["target_post_id"], "seed": rec["seed"],
                                       "rank": rank, "text": c["text"]}, ensure_ascii=False) + "\n")
            texts_by_post.setdefault(rec["target_post_id"], []).extend(c["text"] for c in thread[:20])
            tx = texts_of(rec)
            run_rows.append({"reply_id": rec["reply_id"], "target": names.get(rec["reply_id"], ""), "seed": rec["seed"],
                             "run_utc": rec["run_utc"], "model": rec["model"], "agents_total": rec["agents_total"],
                             "audience_agents": rec["agents_total"] - 2, "rounds": rec["rounds"],
                             "actions": len(rec["actions"]), "runtime_s": rec["runtime_s"],
                             "est_cost_usd": rec["est_cost_usd"],
                             "non_english_share": round(sum(not is_english(t) for t in tx) / len(tx), 3) if tx else ""})

    def write(name, rows, cols):
        with (OUT / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    cols = ["reply_id", "seed", "sim_likes", "sim_replies", "sim_reposts", "sim_first_response_min"]
    write("sim_replies.csv", sim_rows, cols)
    write(f"sim_replies_first{half}rounds.csv", half_rows, cols)
    write("threads_sim.csv", thread_rows, ["target_post_id", "seed", "reply_rank", "likes", "replies",
                                          "minutes_after_post", "sentiment"])
    write("pilot_runs.csv", run_rows, list(run_rows[0].keys()))
    write("diversity_sim_distinct2_only.csv",
          [{"target_post_id": k, "source": "sim", "distinct2": distinct2(v)} for k, v in texts_by_post.items()],
          ["target_post_id", "source", "distinct2"])

    # ---- pilot report
    lines = ["# AI PI pilot report (Hook Lab)", "",
             f"_{time.strftime('%Y-%m-%d %H:%M')} · {len(recs)} runs · simulated agents, not real people. "
             "Field outcomes were not read by this runner._", "",
             "| Reply to | Runs | Sim engagement per seed (likes + 5 x replies + reposts) | Median | Spread (max - min) | "
             f"Share of engagement after round {half} |", "|---|---|---|---|---|---|"]
    late_shares = []
    for r in pack["replies"]:
        full = [eng(x) for x in sim_rows if x["reply_id"] == r["reply_id"]]
        early = [eng(x) for x in half_rows if x["reply_id"] == r["reply_id"]]
        if not full:
            continue
        late = (sum(full) - sum(early)) / sum(full) if sum(full) else 0.0
        late_shares.append(late)
        lines.append(f"| {r['target']} | {len(full)} | {', '.join(map(str, full))} | {statistics.median(full)} | "
                     f"{max(full) - min(full)} | {late:.0%} |")
    cost = sum(x["est_cost_usd"] for x in run_rows)
    n_replies = len({x["reply_id"] for x in run_rows})
    ne = [x["non_english_share"] for x in run_rows if x["non_english_share"] != ""]
    lines += ["", "**Pilot numbers for the protocol**", "",
              f"- Model: {', '.join(sorted({x['model'] for x in run_rows}))}. Agents per run: "
              f"{', '.join(sorted({str(x['audience_agents']) for x in run_rows}))} audience + 2 posting accounts.",
              f"- Estimated LLM spend: ${cost:.2f} in all, ${cost / max(n_replies, 1):.2f} per reply (5 seeds). "
              f"Estimate = actions x {TOKENS_IN} input + {TOKENS_OUT} output tokens; the provider dashboard has the real figure.",
              f"- Run time: median {statistics.median(x['runtime_s'] for x in run_rows) / 60:.1f} min per run.",
              f"- Engagement arriving after round {half}: mean {statistics.mean(late_shares):.0%} across replies "
              f"(small means the full run can use fewer rounds).",
              f"- Replies not in English: mean {statistics.mean(ne):.1%} per run." if ne else "- No simulated reply text.",
              "", "**Scale-up estimate for 500 agents** (cost grows roughly with agents x rounds): "
              f"about ${cost / max(n_replies, 1) * 10:.2f} per reply at the same rounds.",
              "", "Files in out/: sim_replies.csv, sim_replies_first" + str(half) + "rounds.csv, threads_sim.csv, "
              "diversity_sim_distinct2_only.csv (embed_spread is computed later from private/sim_texts.jsonl), pilot_runs.csv.",
              "", "Sentiment on simulated replies uses the same word lists as the analysis baseline (lexicon); "
              "the real threads must be labelled by the same rule before the tone test."]
    (OUT / "pilot_report.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"Exported {len(sim_rows)} rows to {OUT}")
    print("\n".join(lines))


def cmd_all(args):
    if not STATE.exists():
        cmd_crowd(args)
    cmd_run(args)
    cmd_export(args)


def main():
    p = argparse.ArgumentParser(description="AI PI pilot runner for Hook Lab")
    p.add_argument("--base-url", default="http://localhost:5001")
    p.add_argument("--mirofish-dir", default=str(HERE.parent / "MiroFish"))
    p.add_argument("cmd", choices=["crowd", "run", "export", "all"])
    args = p.parse_args()
    {"crowd": cmd_crowd, "run": cmd_run, "export": cmd_export, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    main()
