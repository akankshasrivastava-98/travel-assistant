"""Download the public policy pages listed in data/public/manifest.csv and
convert them to Markdown with a metadata header.

    python scripts/fetch_public.py            # fetch pages not saved yet
    python scripts/fetch_public.py --force    # re-fetch everything
    python scripts/fetch_public.py --check    # only report on the saved files

Rows with method=manual are never fetched: copy those pages by hand into
data/public/<file> (with the header), and this script will still check them.
"""
import argparse
import csv
import re
import time
from datetime import date
from pathlib import Path

import httpx
import pymupdf4llm
import trafilatura

ROOT = Path(__file__).parent.parent
PUBLIC = ROOT / "data/public"
RAW = PUBLIC / "raw"
MANIFEST = PUBLIC / "manifest.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (personal research project; "
                         "travel-assistant portfolio)"}
MIN_CHARS = 400          # less than this usually means a JS-only page or a block


def front_matter(row, saved_on):
    return ("---\n"
            f"doc_type: {row['doc_type']}\n"
            f"operator: {row['operator']}\n"
            f"language: {row['language']}\n"
            f"source: {row['source']}\n"
            f"saved_on: {saved_on}\n"
            "---\n\n")


def download(url):
    """Return (bytes, kind) where kind is 'pdf' or 'html'."""
    r = httpx.get(url, headers=HEADERS, timeout=30, follow_redirects=True)
    r.raise_for_status()
    is_pdf = (url.lower().endswith(".pdf")
              or "pdf" in r.headers.get("content-type", ""))
    return r.content, "pdf" if is_pdf else "html"


def to_markdown(raw_path, kind):
    if kind == "pdf":
        return pymupdf4llm.to_markdown(str(raw_path))
    html = raw_path.read_bytes().decode("utf-8", errors="replace")
    return trafilatura.extract(html, output_format="markdown",
                               include_tables=True, include_links=False,
                               favor_recall=True) or ""


def body_of(md_text):
    """The text after the front matter."""
    parts = md_text.split("---", 2)
    return parts[2] if md_text.startswith("---") and len(parts) == 3 else md_text


def problems(row, path):
    """Simple automatic checks. You still read every file yourself."""
    if not path.exists():
        return ["missing" + (" (copy by hand)" if row["method"] == "manual" else "")]
    text = path.read_text(encoding="utf-8")
    found = []
    if not text.startswith("---"):
        found.append("no metadata header")
    body = body_of(text)
    if len(body.strip()) < MIN_CHARS:
        found.append(f"only {len(body.strip())} characters: JS page or blocked?")
    if row["language"] == "hi":
        letters = [c for c in body if c.isalpha()]
        devanagari = sum("ऀ" <= c <= "ॿ" for c in letters)
        if letters and devanagari / len(letters) < 0.3:
            found.append(f"marked Hindi but only {devanagari / len(letters):.0%} "
                         "Devanagari: English page or broken font encoding?")
    if re.search(r"[ÃÂãÌæð]{3,}", body):
        found.append("looks garbled (encoding problem)")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    for row in rows:
        out = PUBLIC / row["file"]
        if args.check or row["method"] == "manual":
            pass
        elif out.exists() and not args.force:
            pass
        else:
            try:
                content, kind = download(row["source"])
                raw = RAW / (Path(row["file"]).stem + "." + kind)
                raw.write_bytes(content)
                md = to_markdown(raw, kind)
                out.write_text(front_matter(row, date.today()) + md,
                               encoding="utf-8")
                time.sleep(1)                 # be polite to small gov sites
            except Exception as e:            # keep going; report at the end
                print(f"FAILED  {row['file']}: {type(e).__name__}: {e}")
                continue

        issues = problems(row, out)
        status = "ok     " if not issues else "CHECK  "
        print(f"{status} {row['file']:<36} {'; '.join(issues)}")


if __name__ == "__main__":
    main()