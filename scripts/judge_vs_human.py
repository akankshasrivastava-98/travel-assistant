"""How well does a judge agree with the human verdicts in evals/human_verdicts.jsonl?

    python scripts/judge_vs_human.py evals/results/answers__..._v1__dev.json [more runs ...]

The human labels were made by checking every judge verdict on the dev split by
hand. Use this whenever the judge (model or prompt) changes: a judge change is
only an improvement if agreement with the human goes UP.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
human = {}
for line in open(ROOT / "evals/human_verdicts.jsonl", encoding="utf-8"):
    r = json.loads(line)
    human[r["id"]] = r["verdict"]

if len(sys.argv) < 2:
    sys.exit(__doc__)

for path in sys.argv[1:]:
    run = json.load(open(path, encoding="utf-8"))
    rows = [q for q in run["questions"] if q.get("judge") and q["id"] in human]
    agree = [q for q in rows if q["judge"]["correct"] == human[q["id"]]]
    # within one step = yes/partial or partial/no confusion, not yes/no
    order = {"no": 0, "partial": 1, "yes": 2}
    far = [q for q in rows if abs(order[q["judge"]["correct"]] - order[human[q["id"]]]) == 2]
    print(f"\n{Path(path).name}\n  judge {run['judge_model']} (prompt {run['judge_prompt_version']})"
          f"\n  agrees with human on {len(agree)}/{len(rows)} ({len(agree) / len(rows):.0%})"
          f", yes-vs-no disagreements: {len(far)}")
    for q in rows:
        if q["judge"]["correct"] != human[q["id"]]:
            print(f"    {q['id']}: human {human[q['id']]:<7} judge {q['judge']['correct']:<7} "
                  f"{q['judge'].get('reason', '')[:90]}")