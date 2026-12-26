"""Evaluate the assistant's ANSWERS on the eval set (retrieval + generation).

    python scripts/eval_answers.py                        # dev split, all questions
    python scripts/eval_answers.py --limit 5              # quick try on 5 questions
    python scripts/eval_answers.py --review               # also write a file to check the judge by hand
    python scripts/eval_answers.py --judge-model gemini/gemini-3.5-flash
    python scripts/eval_answers.py --split test           # only for final numbers!

Two LLM calls per question: one answer, one judgement. Both are cached in
data/cache/llm, so a re-run with nothing changed costs no quota and gives
identical results. Change the prompt, the model or the judge and only the
affected calls are made again.

Unlike the retrieval eval, ALL questions are used here, including the
unanswerable ones: for those, the right answer is a clear "I don't know".
"""
import argparse
import json
import statistics
import subprocess
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from travel_assistant.config import settings
from travel_assistant.evals.retrieval_metrics import doc_group
from travel_assistant.evals.answer_judge import (
    JUDGE_PROMPT_VERSION, exact_checks, judge_messages, parse_judge_json, summarise)
from travel_assistant.generation.answer import Assistant
from travel_assistant.generation.llm import LLMError, QuotaExhausted, complete
from travel_assistant.generation.prompt import DEFAULT_PROMPT_VERSION, PROMPTS

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
ap.add_argument("--model", help="answer model (default: LLM_MODEL)")
ap.add_argument("--prompt", default=DEFAULT_PROMPT_VERSION, choices=list(PROMPTS),
                help="assistant prompt version")
ap.add_argument("--judge-model", help="judge model (default: JUDGE_MODEL, else LLM_MODEL)")
ap.add_argument("--limit", type=int, help="only the first N questions")
ap.add_argument("--review", action="store_true", help="write a Markdown file to check the judge")
ap.add_argument("--today", default="2026-12-22",
                help="the date the assistant is told it is. Fixed, so the prompt (and so the "
                     "cache) is the same on every day the eval runs")
args = ap.parse_args()

answer_model = args.model or settings.llm_model
judge_model = args.judge_model or settings.judge_model or answer_model
if judge_model == answer_model:
    print(f"NOTE: the judge is the same model as the answerer ({judge_model}).\n"
          "      Models tend to rate their own answers too kindly; a different judge is better.\n")

questions = [json.loads(line) for line in open(ROOT / "evals/questions.jsonl", encoding="utf-8")]
questions = [q for q in questions if args.split == "all" or q["split"] == args.split]
questions = questions[:args.limit] if args.limit else questions

PROMPT_VERSION = args.prompt
assistant = Assistant(model=answer_model, today=args.today, prompt_version=PROMPT_VERSION)
assistant.retriever.retrieve("warm-up", k=1)

rows = []
stopped = None
for i, q in enumerate(questions, 1):
    print(f"[{i}/{len(questions)}] {q['id']} ...", end=" ", flush=True)
    row = {k: q[k] for k in ("id", "question", "language", "category", "answerable",
                             "expected_answer", "key_facts", "source_files")}
    try:
        a = assistant.ask(q["question"])
    except QuotaExhausted as e:
        stopped = str(e)
        print(f"\nSTOPPED: {e}")
        break
    except LLMError as e:
        print(f"ANSWER FAILED: {e}")
        rows.append({**row, "error": str(e), "judge": None})
        continue
    got = {doc_group(h.doc_file) for h in a.hits}
    need = {doc_group(d) for d in q["source_files"]}
    row.update(answer=a.text, working=a.working, output_tokens=a.output_tokens,
               model_answerable=a.answerable, format_ok=a.format_ok,
               cited=a.cited, cited_docs=a.cited_docs,
               retrieved=[h.doc_file for h in a.hits], checks=exact_checks(q, a),
               # did the LLM even get every document it needed? If not, a wrong
               # answer is a retrieval problem, not a prompt problem
               retrieval_ok=need <= got if need else None,
               retrieval_ms=a.retrieval_ms, llm_ms=a.llm_ms, answer_cached=a.cached)
    try:
        reply = complete(judge_messages(q, a), model=judge_model)
        row["judge"] = parse_judge_json(reply.text)
    except QuotaExhausted as e:
        stopped = str(e)
        print(f"\nSTOPPED: {e}")
        break
    except (LLMError, ValueError) as e:
        print(f"JUDGE FAILED: {e}")
        row["judge"] = None
        row["error"] = f"judge: {e}"
        rows.append(row)
        continue
    rows.append(row)
    j = row["judge"]
    flags = [f for f, on in [("abstained", j["abstained"]),
                             ("UNSUPPORTED", bool(j["unsupported_claims"])),
                             ("CONTRADICTS", j["contradicts_itself"]),
                             ("LANG", not (j["language_ok"] and row["checks"]["script_ok"]))] if on]
    print(f"{j['correct']:<7} {' '.join(flags)}{'  (cached)' if a.cached and reply.cached else ''}")

# ------------------------------------------------------------------ report

if stopped:
    print(f"\nINCOMPLETE: {len(rows)} of {len(questions)} questions done. Everything finished is "
          "cached; run the same command again after the quota resets (or with another --judge-model).")

COLS = ["correct", "fully_correct", "key_fact_recall", "faithful", "self_contradiction",
        "language_ok", "correct_refusal", "false_refusal", "cited_right_doc"]
SHORT = {"correct": "correct", "fully_correct": "fully", "key_fact_recall": "facts",
         "faithful": "faithful", "self_contradiction": "contradict", "language_ok": "lang",
         "correct_refusal": "refuse_ok", "false_refusal": "refuse_bad",
         "cited_right_doc": "right_doc"}


def print_table(title, groups):
    print(f"\n{title:<13}{'n':>4}" + "".join(f"{SHORT[c]:>11}" for c in COLS))
    for name, subset in groups.items():
        s = summarise(subset)
        cells = "".join(f"{'-' if s[c] is None else format(s[c], '.2f'):>11}" for c in COLS)
        print(f"{name:<13}{s['n']:>4}{cells}")


def grouped(field):
    out = defaultdict(list)
    for r in rows:
        out[str(r[field])].append(r)
    return dict(sorted(out.items()))


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                        capture_output=True, text=True).stdout.strip() or "unknown"
llm_times = [r["llm_ms"] for r in rows if r.get("llm_ms") and not r.get("answer_cached")]
summary = summarise(rows)
print(f"\nanswers: {answer_model} (prompt {PROMPT_VERSION})   judge: {judge_model} "
      f"(judge prompt {JUDGE_PROMPT_VERSION})   split: {args.split}   today: {args.today}"
      f"   commit: {commit}")
if llm_times:
    print(f"answer latency (uncached calls): p50 {statistics.median(llm_times):.0f} ms")
empty = [r["id"] for r in rows if "answer" in r and not r["answer"].strip()]
if empty:
    print(f"FORMAT: {len(empty)} answers are empty after removing the working "
          f"(model broke the <working> format): {', '.join(empty)}")
bad_json = [r["id"] for r in rows if r.get("format_ok") is False]
if bad_json:
    print(f"FORMAT: {len(bad_json)} structured replies were not valid JSON (fell back to the "
          f"tag parser): {', '.join(bad_json)}")
declared = [r for r in rows if r.get("model_answerable") is not None]
if declared:
    agree = sum(r["model_answerable"] == r["answerable"] for r in declared)
    print(f"the model's own 'answerable' matches the label on {agree}/{len(declared)} questions")
leaks = [r["id"] for r in rows if r.get("checks", {}).get("format_leak")]
if leaks:
    print(f"FORMAT: {len(leaks)} answers contain leftover tags or notes about the instructions "
          f"(the user would see them): {', '.join(leaks)}")
out_tokens = [r["output_tokens"] for r in rows if r.get("output_tokens")]
if out_tokens:
    print(f"answer length: median {statistics.median(out_tokens):.0f} output tokens "
          "(includes the hidden working for prompt v2+)")
print_table("overall", {"all": rows})
print_table("category", grouped("category"))
print_table("language", grouped("language"))
print("\nrefuse_ok = unanswerable questions answered with 'I don't know' (higher is better)\n"
      "refuse_bad = answerable questions wrongly refused (lower is better)")

bad = [r for r in rows if r.get("judge") and r["judge"]["correct"] != "yes"]
print(f"\nnot fully correct ({len(bad)}):   R+ = the LLM had every needed document, "
      "R- = retrieval missed one (fix retrieval, not the prompt)")
for r in bad:
    tag = {True: "R+", False: "R-", None: "  "}[r.get("retrieval_ok")]
    print(f"  {r['id']} [{r['category']}, {r['language']}] {r['judge']['correct']:<7} {tag}  "
          f"{r['judge'].get('reason', '')}")
if summary["judge_errors"]:
    print(f"\n{summary['judge_errors']} questions could not be graded (see 'error' in the JSON)")

name = f"answers__{answer_model.replace('/', '_')}__{PROMPT_VERSION}__{args.split}"
out = ROOT / f"evals/results/{name}.json"
out.write_text(json.dumps({
    "answer_model": answer_model, "prompt_version": PROMPT_VERSION,
    "judge_model": judge_model, "judge_prompt_version": JUDGE_PROMPT_VERSION,
    "split": args.split, "today": args.today, "commit": commit, "run_at": datetime.now().isoformat(timespec="seconds"),
    "incomplete": bool(stopped), "summary": summary,
    "by_category": {g: summarise(s) for g, s in grouped("category").items()},
    "by_language": {g: summarise(s) for g, s in grouped("language").items()},
    "questions": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nsaved {out.relative_to(ROOT)}")

if args.review:
    lines = [f"# Judge review: {name}\n",
             "For each question, decide whether YOU agree with the judge. Note disagreements "
             "in the last line. Do not edit this file to change results; it is regenerated.\n"]
    for r in rows:
        j = r.get("judge") or {}
        lines += [f"## {r['id']} ({r['category']}, {r['language']}): judge says **{j.get('correct')}**\n",
                  f"**Question:** {r['question']}\n", f"**Reference:** {r['expected_answer']}\n",
                  f"**Answer:**\n\n{r.get('answer', r.get('error'))}\n",
                  *([f"<details><summary>Model's working (hidden from the user)</summary>\n\n"
                     f"{r['working']}\n\n</details>\n"] if r.get("working") else []),
                  f"**Judge:** key facts {j.get('key_facts')}, abstained {j.get('abstained')}, "
                  f"unsupported {j.get('unsupported_claims')}, contradicts {j.get('contradicts_itself')}"
                  f" | {j.get('reason')}\n",
                  "**Do I agree?** \n\n---\n"]
    review = ROOT / f"evals/results/{name}__review.md"
    review.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {review.relative_to(ROOT)}")