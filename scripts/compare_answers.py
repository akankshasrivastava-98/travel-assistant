"""Compare two answer-eval runs (e.g. prompt v1 vs v2), question by question.

    python scripts/compare_answers.py evals/results/answers__..._v1__dev.json \
                                      evals/results/answers__..._v2__dev.json

Only a fair comparison if both runs used the same judge, judge prompt, labels,
split and date: the script checks the first four it can see and warns.
"""
import json
import statistics
import sys

from travel_assistant.evals.answer_judge import summarise

if len(sys.argv) != 3:
    sys.exit(__doc__)
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:])

for key in ("judge_model", "judge_prompt_version", "split", "today"):
    if a.get(key) != b.get(key):
        print(f"WARNING: different {key}: {a.get(key)} vs {b.get(key)}. Not a fair comparison.")

print(f"A = {a['answer_model']} prompt {a['prompt_version']}   "
      f"B = {b['answer_model']} prompt {b['prompt_version']}   judge {b['judge_model']} "
      f"({b['judge_prompt_version']})\n")

# Compare only questions graded in BOTH runs, so an incomplete run (quota) or a
# judge failure can't make the totals compare different question sets.
graded_a = {q["id"]: q for q in a["questions"] if q.get("judge")}
graded_b = {q["id"]: q for q in b["questions"] if q.get("judge")}
common_ids = [i for i in graded_a if i in graded_b]
if len(common_ids) < max(len(graded_a), len(graded_b)):
    print(f"NOTE: only {len(common_ids)} questions were graded in both runs "
          f"(A {len(graded_a)}, B {len(graded_b)}). All numbers below use those {len(common_ids)}.\n")
sum_a = summarise([graded_a[i] for i in common_ids])
sum_b = summarise([graded_b[i] for i in common_ids])

metrics = ["correct", "fully_correct", "key_fact_recall", "faithful", "self_contradiction",
           "language_ok", "false_refusal", "cited_right_doc"]
better_low = {"self_contradiction", "false_refusal"}
print(f"{'':<18}{'A':>7}{'B':>7}{'B-A':>8}")
for m in metrics:
    va, vb = sum_a.get(m), sum_b.get(m)
    if va is None or vb is None:
        continue
    d = vb - va
    good = (d < 0) if m in better_low else (d > 0)
    mark = "" if abs(d) < 1e-9 else ("  better" if good else "  worse")
    print(f"{m:<18}{va:>7.2f}{vb:>7.2f}{d:>+8.2f}{mark}")


def tokens(run):
    t = [q["output_tokens"] for q in run["questions"] if q.get("output_tokens")]
    return statistics.median(t) if t else None


ta, tb = tokens(a), tokens(b)
if ta and tb:
    print(f"{'output tokens p50':<18}{ta:>7.0f}{tb:>7.0f}{tb - ta:>+8.0f}  (cost and latency)")

order = {"no": 0, "partial": 1, "yes": 2}
qa = {q["id"]: q for q in a["questions"] if q.get("judge")}
qb = {q["id"]: q for q in b["questions"] if q.get("judge")}
common = [i for i in qa if i in qb]
up = [i for i in common if order[qb[i]["judge"]["correct"]] > order[qa[i]["judge"]["correct"]]]
down = [i for i in common if order[qb[i]["judge"]["correct"]] < order[qa[i]["judge"]["correct"]]]


def show(title, ids):
    print(f"\n{title} ({len(ids)})")
    for i in ids:
        print(f"  {i} [{qa[i]['category']}, {qa[i]['language']}] "
              f"{qa[i]['judge']['correct']} -> {qb[i]['judge']['correct']}   "
              f"{qb[i]['judge'].get('reason', '')[:100]}")


show("B better", up)
show("B worse  <- read these answers before accepting B", down)
print(f"\nunchanged: {len(common) - len(up) - len(down)}")