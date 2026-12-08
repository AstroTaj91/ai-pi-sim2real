"""Entry point: python run_analysis.py --data DIR --out DIR [--n-boot N]
Writes results.json and figures/*.png. Data dirs holding SYNTHETIC.txt are flagged SYNTHETIC everywhere."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ai_pi  # noqa: E402
import figures  # noqa: E402


def main(argv=None, hooks=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=ai_pi.BOOT_N)
    ap.add_argument("--seed", type=int, default=ai_pi.BOOT_SEED)
    a = ap.parse_args(argv)
    data = ai_pi.load_inputs(a.data)
    res = ai_pi.run_analysis(data, a.n_boot, a.seed)
    merged = res["_merged"]
    res["_sim_inc"] = data["sim_replies"][data["sim_replies"].reply_id.isin(merged.reply_id)]
    out = Path(a.out)
    res["captions"] = ai_pi.captions(res)
    checks = figures.plot_all(data, res, out / "figures", hooks)
    res["figure_layout_checks"] = checks if checks else "not run"
    ai_pi.write_results(res, out)
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps(r["verdict"], indent=2))
