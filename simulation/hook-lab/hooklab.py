#!/usr/bin/env python3
"""
Hook Lab: A/B test reel hooks inside a MiroFish social simulation.

  python hooklab.py crowd                         # one time: build the simulated crowd
  python hooklab.py run reels/<slug>/reel.yaml    # every reel: test the hook variants
  python hooklab.py score reels/<slug>/reel.yaml  # re-score saved runs (no new sim cost)

How it stays fair and cheap:
  The crowd (graph + personas) is built once from audience/crowd.md and reused.
  For each variant, Hook Lab writes the reel as the creator's opening post into the
  prepared simulation config, restarts the same simulation, and records how the same
  crowd reacts. Only the hook text changes between runs.

This is a gut check on simulated reactions, not a forecast of real views.
"""

import argparse
import json
import os
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

try:
    import requests
    import yaml
except ImportError:
    sys.exit("Missing packages. Run:  pip install requests pyyaml")

ROOT = Path(__file__).resolve().parent
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
STATE_FILE = ROOT / "state" / "crowd.json"

CROWD_REQUIREMENT = (
    "Simulate how an online audience of science and tech fans, skeptics, students, "
    "educators and professionals reacts to short 3D science explainer videos posted by "
    "the Science Reel Creator. Each person reacts in their own way: liking, reposting, "
    "quoting, commenting, disagreeing, or scrolling past."
)
NEUTRAL_DIRECTION = (
    "No set direction. Each person reacts to the creator's video post the way they "
    "naturally would, based on their own interests and pet peeves."
)
DONE_STATES = {"completed", "stopped", "failed"}
POLL = float(os.environ.get("HOOKLAB_POLL", "10"))  # seconds between status checks


# ---------------------------------------------------------------- helpers

def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Api:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def _check(self, r):
        try:
            body = r.json()
        except ValueError:
            raise SystemExit(f"Non-JSON reply from {r.url} ({r.status_code}): {r.text[:300]}")
        if not body.get("success", False):
            raise SystemExit(f"MiroFish error at {r.url}: {body.get('error')}")
        return body.get("data", {})

    def get(self, path, **params):
        return self._check(requests.get(self.base + path, params=params, timeout=120))

    def post(self, path, payload=None, timeout=120, **kw):
        if "files" in kw:
            return self._check(requests.post(self.base + path, timeout=timeout, **kw))
        return self._check(requests.post(self.base + path, json=payload or {}, timeout=timeout))


def wait(fn, done, label, every=None, limit=7200):
    every = POLL if every is None else every
    start = time.time()
    last = None
    while True:
        data = fn()
        state = done(data)
        if state == "fail":
            raise SystemExit(f"{label} failed: {json.dumps(data)[:500]}")
        if state == "ok":
            return data
        msg = data.get("message") or data.get("runner_status") or ""
        pct = data.get("progress", data.get("progress_percent", ""))
        line = f"{label}: {pct}% {msg}".strip()
        if line != last:
            log(line)
            last = line
        if time.time() - start > limit:
            raise SystemExit(f"{label} timed out after {limit}s")
        time.sleep(every)


def norm(text):
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def load_state():
    if not STATE_FILE.exists():
        sys.exit("No crowd yet. Run:  python hooklab.py crowd")
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def sim_dir(args, sim_id):
    return Path(args.mirofish_dir).expanduser() / "backend" / "uploads" / "simulations" / sim_id


# ---------------------------------------------------------------- crowd (one time)

def cmd_crowd(args):
    api = Api(args.base_url)
    crowd = ROOT / "audience" / "crowd.md"

    log("1/4 Reading the crowd file and generating the ontology (LLM)...")
    with crowd.open("rb") as fh:
        data = api.post(
            "/api/graph/ontology/generate",
            timeout=900,
            files={"files": ("crowd.md", fh, "text/markdown")},
            data={"simulation_requirement": CROWD_REQUIREMENT,
                  "project_name": "Hook Lab crowd"},
        )
    project_id = data["project_id"]
    log(f"   project {project_id}")

    log("2/4 Building the knowledge graph in Zep...")
    task_id = api.post("/api/graph/build", {"project_id": project_id})["task_id"]
    wait(lambda: api.get(f"/api/graph/task/{task_id}"),
         lambda d: "ok" if d.get("status") == "completed" else ("fail" if d.get("status") == "failed" else None),
         "graph build")
    graph_id = api.get(f"/api/graph/project/{project_id}").get("graph_id")
    if not graph_id:
        sys.exit("Graph built but no graph_id came back; check the MiroFish UI.")

    log("3/4 Creating the simulation...")
    sim_id = api.post("/api/simulation/create", {
        "project_id": project_id, "graph_id": graph_id,
        "enable_twitter": True, "enable_reddit": True,
    })["simulation_id"]

    log("4/4 Generating personas and settings (LLM, the slow part)...")
    prep = api.post("/api/simulation/prepare", {
        "simulation_id": sim_id, "use_llm_for_profiles": True,
        "parallel_profile_count": 5,
    }, timeout=300)
    if not prep.get("already_prepared"):
        tid = prep.get("task_id")
        wait(lambda: api.post("/api/simulation/prepare/status", {"task_id": tid, "simulation_id": sim_id}),
             lambda d: "ok" if d.get("status") in ("completed", "ready") or d.get("already_prepared")
             else ("fail" if d.get("status") == "failed" else None),
             "prepare")

    STATE_FILE.parent.mkdir(exist_ok=True)
    STATE_FILE.write_text(encoding="utf-8", data=json.dumps({
        "project_id": project_id, "graph_id": graph_id, "simulation_id": sim_id,
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }, indent=2))

    cfg_path = sim_dir(args, sim_id) / "simulation_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        agents = cfg.get("agent_configs", [])
        log(f"Crowd ready: {len(agents)} simulated people. Saved to {STATE_FILE}")
    else:
        log(f"Crowd ready, but the config file wasn't found at {cfg_path}. "
            "Pass --mirofish-dir pointing at your MiroFish folder.")


# ---------------------------------------------------------------- run variants

def build_post(reel, variant):
    hooks = "\n".join(variant["hooks"])
    caption = variant.get("caption", reel.get("caption", ""))
    return (
        f"[New reel, 9:16 video, about {reel.get('length_seconds', 60)} seconds]\n"
        f"Opening seconds, spoken and in big text on screen:\n{hooks}\n\n"
        f"Rest of the voiceover:\n{variant.get('script', reel['script']).strip()}\n\n"
        f"On screen: {reel.get('on_screen_notes', '')}\n\n"
        f"Caption: {caption}"
    ).strip()


def find_creator(cfg):
    for a in cfg.get("agent_configs", []):
        if "creator" in (a.get("entity_name", "") + a.get("entity_type", "")).lower():
            return a["agent_id"], a.get("entity_type", "Person")
    first = (cfg.get("agent_configs") or [{"agent_id": 0, "entity_type": "Person"}])[0]
    return first["agent_id"], first.get("entity_type", "Person")


def patch_config(base_cfg, reel, post, creator_id, creator_type):
    cfg = json.loads(json.dumps(base_cfg))
    ev = cfg.setdefault("event_config", {})
    ev["initial_posts"] = [{"content": post, "poster_type": creator_type, "poster_agent_id": creator_id}]
    ev["hot_topics"] = reel.get("keywords", [])
    ev["narrative_direction"] = NEUTRAL_DIRECTION
    ev.pop("scheduled_events", None)
    # MiroFish starts every run at simulated midnight, when most personas are asleep.
    # Shift everyone's clock so round 1 is 9 am local time (same fix as the foresight runner).
    shift = 9
    sh = lambda hrs: sorted({(h - shift) % 24 for h in hrs})
    for a in cfg.get("agent_configs", []):
        a["active_hours"] = sh(a.get("active_hours", list(range(8, 23))))
    tc = cfg.setdefault("time_config", {})
    tc["peak_hours"] = sh(tc.get("peak_hours", [9, 10, 11, 14, 15, 20, 21, 22]))
    tc["off_peak_hours"] = sh(tc.get("off_peak_hours", [0, 1, 2, 3, 4, 5]))
    return cfg


def fetch_actions(api, sim_id):
    out, offset = [], 0
    while True:
        batch = api.get(f"/api/simulation/{sim_id}/actions", limit=500, offset=offset).get("actions", [])
        out.extend(batch)
        if len(batch) < 500:
            return out
        offset += 500


def run_one(api, args, state, cfg_path, base_cfg, reel, variant, rep, outdir):
    sim_id = state["simulation_id"]
    post = build_post(reel, variant)
    creator_id, creator_type = find_creator(base_cfg)
    cfg = patch_config(base_cfg, reel, post, creator_id, creator_type)
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"Variant {variant['id']} rep {rep}: starting simulation")
    for attempt in range(1, 19):  # Windows can hold the old run's log files for a few seconds
        try:
            api.post("/api/simulation/start", {
                "simulation_id": sim_id, "platform": "parallel",
                "max_rounds": int(args.rounds), "force": True,
                "enable_graph_memory_update": False,
            }, timeout=300)
            break
        except SystemExit as e:
            msg = str(e)
            if attempt < 18 and ("WinError 32" in msg or "being used by another process" in msg
                                 or "clean previous" in msg.lower()):
                log(f"Variant {variant['id']} rep {rep}: previous run still releasing files, retrying in 10s")
                time.sleep(10)
                continue
            raise
    time.sleep(min(5, POLL))
    rounds = int(args.rounds)
    # Newer MiroFish keeps the environment open after the last round (for interviews),
    # so "done" means both platforms finished their rounds, not runner_status == completed.
    final = wait(lambda: api.get(f"/api/simulation/{sim_id}/run-status"),
                 lambda d: ("fail" if d.get("runner_status") == "failed"
                            else "ok" if (d.get("runner_status") in DONE_STATES
                                          or (d.get("twitter_completed") and d.get("reddit_completed")
                                              and min(d.get("twitter_current_round") or 0,
                                                      d.get("reddit_current_round") or 0) >= rounds))
                            else None),
                 f"{variant['id']} rep {rep}", every=POLL * 1.5)
    actions = fetch_actions(api, sim_id)
    try:
        api.post("/api/simulation/close-env", {"simulation_id": sim_id, "timeout": 30}, timeout=60)
    except SystemExit:
        pass  # env may already be closed
    for _ in range(30):  # let the simulation process exit before the next run
        try:
            if not api.post("/api/simulation/env-status", {"simulation_id": sim_id}).get("env_alive"):
                break
        except SystemExit:
            break
        time.sleep(2)
    time.sleep(5)

    record = {
        "variant": variant["id"], "label": variant.get("label", ""), "rep": rep,
        "post": post, "creator_agent_id": creator_id,
        "agents": len(base_cfg.get("agent_configs", [])),
        "rounds": final.get("current_round"), "actions": actions,
    }
    (outdir / f"{variant['id']}-rep{rep}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Variant {variant['id']} rep {rep}: {len(actions)} actions saved")


def cmd_run(args):
    reel_file = Path(args.reel).resolve()
    pack = yaml.safe_load(reel_file.read_text(encoding="utf-8"))
    reel, variants = pack["reel"], pack["variants"]
    settings = pack.get("settings", {})
    args.reps = args.reps or settings.get("reps", 3)
    args.rounds = args.rounds or settings.get("max_rounds", 8)

    state = load_state()
    api = Api(args.base_url)
    cfg_path = sim_dir(args, state["simulation_id"]) / "simulation_config.json"
    if not cfg_path.exists():
        sys.exit(f"Can't find {cfg_path}. Pass --mirofish-dir pointing at your MiroFish folder.")
    base_path = cfg_path.with_name("simulation_config.hooklab-base.json")
    if not base_path.exists():
        shutil.copy(cfg_path, base_path)  # untouched crowd config, reused every run
    base_cfg = json.loads(base_path.read_text(encoding="utf-8"))

    outdir = reel_file.parent / "runs"
    outdir.mkdir(exist_ok=True)
    total = len(variants) * args.reps
    log(f"Testing {len(variants)} variants x {args.reps} reps = {total} runs, "
        f"{args.rounds} rounds each, {len(base_cfg.get('agent_configs', []))} simulated people")

    # Round-robin order (A1 B1 C1 A2 B2 C2 ...) so drift hits every variant equally.
    try:
        for rep in range(1, args.reps + 1):
            for v in variants:
                if args.skip_done and (outdir / f"{v['id']}-rep{rep}.json").exists():
                    log(f"Variant {v['id']} rep {rep}: already done, skipping")
                    continue
                run_one(api, args, state, cfg_path, base_cfg, reel, v, rep, outdir)
    finally:
        shutil.copy(base_path, cfg_path)  # leave the crowd config clean

    cmd_score(args)


# ---------------------------------------------------------------- scoring

def score_run(rec):
    seed = norm(rec["post"])[:160]
    creator = rec.get("creator_agent_id")
    n = max(rec.get("agents") or 1, 1)
    m = dict(likes=0, dislikes=0, comments=0, reposts=0, quotes=0, comment_votes_up=0, comment_votes_down=0)
    reactors, early, texts = set(), set(), []

    for a in rec["actions"]:
        args = a.get("action_args") or {}
        t = a.get("action_type", "")
        target = norm(args.get("post_content") or args.get("original_content"))[:160]
        on_seed = bool(seed) and target == seed
        if t == "LIKE_COMMENT":
            m["comment_votes_up"] += 1
        elif t == "DISLIKE_COMMENT":
            m["comment_votes_down"] += 1
        if not on_seed or a.get("agent_id") == creator:
            continue
        key = {"LIKE_POST": "likes", "DISLIKE_POST": "dislikes", "CREATE_COMMENT": "comments",
               "REPOST": "reposts", "QUOTE_POST": "quotes"}.get(t)
        if not key:
            continue
        m[key] += 1
        reactors.add(a.get("agent_id"))
        if (a.get("round_num") or 0) <= 2:
            early.add(a.get("agent_id"))
        body = args.get("content") or args.get("quote_content")
        if t in ("CREATE_COMMENT", "QUOTE_POST") and body:
            texts.append({"who": a.get("agent_name"), "type": "quote" if t == "QUOTE_POST" else "comment",
                          "platform": a.get("platform"), "text": body})

    engaged = m["likes"] + m["dislikes"] + m["comments"] + m["reposts"] + m["quotes"]
    score = (3 * (m["reposts"] + m["quotes"]) + 2 * m["comments"] + m["likes"] - 0.5 * m["dislikes"]) / n * 10
    heat = (m["comments"] + m["quotes"] + m["dislikes"] + m["comment_votes_down"])
    return {
        **m,
        "score": round(score, 1),
        "reach_pct": round(100 * len(reactors) / n, 1),
        "early_pull_pct": round(100 * len(early) / n, 1),
        "debate_heat_pct": round(100 * heat / max(engaged + m["comment_votes_down"], 1), 1),
        "texts": texts,
    }


def summarize(texts, label, args):
    env = {}
    env_path = Path(args.mirofish_dir).expanduser() / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    key = env.get("LLM_API_KEY") or os.environ.get("LLM_API_KEY")
    if not key or not texts:
        return None
    base = (env.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    model = env.get("LLM_MODEL_NAME") or "gpt-4o-mini"
    sample = "\n".join(f"- ({x['type']}) {x['text'][:300]}" for x in texts[:80])
    prompt = (f"These are simulated comments on a science reel (variant: {label}). "
              "In under 120 words, list: 1) the top 3 objections or pushbacks, "
              "2) what people praised, 3) the single line or claim people argued about most. "
              "Plain bullets, no preamble.\n\n" + sample)
    try:
        r = requests.post(f"{base}/chat/completions", timeout=120,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "temperature": 0.2,
                                "messages": [{"role": "user", "content": prompt}]})
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:  # summary is optional
        return f"(summary failed: {e})"


def cmd_score(args):
    reel_file = Path(args.reel).resolve()
    pack = yaml.safe_load(reel_file.read_text(encoding="utf-8"))
    labels = {v["id"]: v.get("label", "") for v in pack["variants"]}
    hooks = {v["id"]: " / ".join(v["hooks"]) for v in pack["variants"]}
    runs_dir = reel_file.parent / "runs"
    recs = sorted(runs_dir.glob("*-rep*.json"))
    if not recs:
        sys.exit(f"No runs found in {runs_dir}")

    by_var = {}
    for p in recs:
        rec = json.loads(p.read_text(encoding="utf-8"))
        by_var.setdefault(rec["variant"], []).append(score_run(rec))

    rows = []
    for vid, runs in by_var.items():
        scores = [r["score"] for r in runs]
        avg = lambda k: round(statistics.mean(r[k] for r in runs), 1)
        rows.append({
            "id": vid, "label": labels.get(vid, ""), "hooks": hooks.get(vid, ""), "runs": len(runs),
            "score": round(statistics.mean(scores), 1), "low": min(scores), "high": max(scores),
            "reach": avg("reach_pct"), "early": avg("early_pull_pct"), "heat": avg("debate_heat_pct"),
            "reposts": avg("reposts"), "quotes": avg("quotes"), "comments": avg("comments"),
            "likes": avg("likes"), "dislikes": avg("dislikes"),
            "texts": [t for r in runs for t in r["texts"]],
        })
    rows.sort(key=lambda r: r["score"], reverse=True)

    best = rows[0]
    if len(rows) > 1:
        second = rows[1]
        clear = best["low"] > second["high"]
        verdict = (f"**{best['id']} ({best['label']}) wins clearly**: its worst run beat {second['id']}'s best run."
                   if clear else
                   f"**{best['id']} ({best['label']}) leads, but it's too close to call** against "
                   f"{second['id']}. Their run ranges overlap, so treat them as a tie or add reps.")
    else:
        verdict = "Only one variant tested."

    lines = [
        f"# Hook Lab results: {pack['reel'].get('title', reel_file.parent.name)}",
        "",
        f"_{time.strftime('%Y-%m-%d %H:%M')} · simulated crowd, not real viewers. "
        "Use this to pick between hooks and to prep replies, not to predict views._",
        "",
        verdict,
        "",
        "| Rank | Variant | Sim score (low to high) | Reach | Early pull | Debate heat | Reposts + quotes | Comments | Likes | Dislikes |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | {r['id']} · {r['label']} | {r['score']} ({r['low']} to {r['high']}) | "
                     f"{r['reach']}% | {r['early']}% | {r['heat']}% | {r['reposts'] + r['quotes']} | "
                     f"{r['comments']} | {r['likes']} | {r['dislikes']} |")
    lines += [
        "",
        "**How to read it**",
        "- Sim score: shares count 3, comments 2, likes 1, dislikes minus half, per 10 simulated people. Averaged over reps.",
        "- Reach: share of the crowd that reacted at all. Early pull: share that reacted in the first two rounds (the closest thing to hook strength).",
        "- Debate heat: share of reactions that were comments, quotes or dislikes. High heat means a comment fight; good for reach, risky if the fight is about accuracy.",
        "",
    ]
    for r in rows:
        lines += [f"## {r['id']} · {r['label']}", "", f"Hooks: {r['hooks']}", ""]
        if args.summarize:
            s = summarize(r["texts"], r["label"], args)
            if s:
                lines += ["**What the crowd argued about**", "", s, ""]
        if r["texts"]:
            lines += ["**Sample simulated comments**", ""]
            for t in r["texts"][:6]:
                lines.append(f"- {t['who']} ({t['type']}, {t['platform']}): {t['text'][:220]}")
            lines.append("")

    out_md = reel_file.parent / "hooklab-report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    (reel_file.parent / "hooklab-results.json").write_text(encoding="utf-8", data=
        json.dumps([{k: v for k, v in r.items() if k != "texts"} for r in rows], indent=2))
    log(f"Report written to {out_md}")
    print("\n" + "\n".join(lines[:12 + len(rows)]))


# ---------------------------------------------------------------- cli

def main():
    p = argparse.ArgumentParser(description="A/B test reel hooks in a MiroFish simulation")
    p.add_argument("--base-url", default="http://localhost:5001", help="MiroFish backend URL")
    p.add_argument("--mirofish-dir", default=str(ROOT.parent / "MiroFish"),
                   help="Path to your MiroFish folder (default: ../MiroFish)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("crowd", help="one time: build the simulated crowd")
    r = sub.add_parser("run", help="test the hook variants in a reel.yaml")
    r.add_argument("reel")
    r.add_argument("--reps", type=int)
    r.add_argument("--rounds", type=int)
    r.add_argument("--skip-done", action="store_true", help="resume: skip runs already saved")
    r.add_argument("--summarize", action="store_true", help="LLM summary of objections per variant")
    s = sub.add_parser("score", help="re-score saved runs without running the sim")
    s.add_argument("reel")
    s.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    {"crowd": cmd_crowd, "run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
