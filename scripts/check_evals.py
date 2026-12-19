"""Validate evals/questions.jsonl and print a summary.

    python scripts/check_evals.py           # check + summary
    python scripts/check_evals.py --table   # also write evals/review.md for reading
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
EVALS = ROOT / "evals/questions.jsonl"
DATA = ROOT / "data"

REQUIRED = {"id": str, "question": str, "language": str, "category": str,
            "answerable": bool, "expected_answer": str, "key_facts": list,
            "source_files": list, "split": str, "verified": bool, "notes": str}
LANGUAGES = {"en", "hi", "hinglish"}
CATEGORIES = {"lookup", "boundary", "comparison", "conflict", "versioning",
              "distractor", "calculation", "unanswerable"}
SPLITS = {"dev", "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()

    rows, errors = [], []
    for n, line in enumerate(EVALS.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            errors.append(f"line {n}: invalid JSON ({e})")

    seen = set()
    for r in rows:
        rid = r.get("id", "?")
        for field, typ in REQUIRED.items():
            if not isinstance(r.get(field), typ):
                errors.append(f"{rid}: field '{field}' missing or not {typ.__name__}")
        if rid in seen:
            errors.append(f"{rid}: duplicate id")
        seen.add(rid)
        if r.get("language") not in LANGUAGES:
            errors.append(f"{rid}: unknown language {r.get('language')!r}")
        if r.get("category") not in CATEGORIES:
            errors.append(f"{rid}: unknown category {r.get('category')!r}")
        if r.get("split") not in SPLITS:
            errors.append(f"{rid}: unknown split {r.get('split')!r}")
        for src in r.get("source_files", []):
            if not (DATA / src).exists():
                errors.append(f"{rid}: source file not found: data/{src}")
        if r.get("answerable") and r.get("category") != "distractor" \
                and not r.get("source_files"):
            errors.append(f"{rid}: answerable but no source_files")
        if not r.get("key_facts"):
            errors.append(f"{rid}: no key_facts")

    print(f"{len(rows)} questions")
    for name in ["category", "language", "split", "answerable", "verified"]:
        counts = Counter(str(r.get(name)) for r in rows)
        print(f"  {name:<11}", dict(sorted(counts.items())))

    if args.table:
        out = ROOT / "evals/review.md"
        lines = ["| id | split | cat | lang | question | expected answer | sources | verified |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            cells = [r["id"], r["split"], r["category"], r["language"], r["question"],
                     r["expected_answer"], "<br>".join(r["source_files"]) or "—",
                     "✅" if r["verified"] else ""]
            lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {out}")

    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()