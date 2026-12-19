"""Look at the chunks before embedding them.

    python scripts/inspect_chunks.py                       # summary + 5 random chunks
    python scripts/inspect_chunks.py --file public/ksrtc_karnataka_refund_rules.md
    python scripts/inspect_chunks.py --kind table_part     # all split tables
    python scripts/inspect_chunks.py --samples 10
"""
import argparse
import random
import statistics
from collections import Counter
from pathlib import Path

from travel_assistant.ingest.chunker import MAX_CHARS, chunk_all

DATA = Path(__file__).parent.parent / "data"


def show(c):
    m = c.metadata
    print("=" * 80)
    print(f"{m['doc_file']}  #{m['chunk_index']}  kind={m['kind']}  "
          f"chars={m['n_chars']}  lang={m['language']}  current={m['is_current']}")
    print("-" * 80)
    print(c.text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--kind")
    ap.add_argument("--samples", type=int, default=5)
    args = ap.parse_args()

    chunks = chunk_all(DATA)

    if args.file or args.kind:
        for c in chunks:
            if (not args.file or c.metadata["doc_file"] == args.file) and \
               (not args.kind or c.metadata["kind"] == args.kind):
                show(c)
        return

    sizes = [c.metadata["n_chars"] for c in chunks]
    docs = Counter(c.metadata["doc_file"] for c in chunks)
    kinds = Counter(c.metadata["kind"] for c in chunks)
    q = statistics.quantiles(sizes, n=10)
    print(f"{len(docs)} documents -> {len(chunks)} chunks")
    print(f"chunk size (chars): min {min(sizes)}, median {int(statistics.median(sizes))}, "
          f"p90 {int(q[-1])}, max {max(sizes)}   (target max {MAX_CHARS})")
    print("kinds:", dict(kinds))
    print("languages:", dict(Counter(c.metadata["language"] for c in chunks)))
    print("not current (old policy versions):",
          sum(not c.metadata["is_current"] for c in chunks))
    print("ids unique:", len({c.id for c in chunks}) == len(chunks))

    print("\nchunks per document:")
    for name, n in sorted(docs.items(), key=lambda x: -x[1]):
        print(f"  {n:>3}  {name}")

    tiny = [c for c in chunks if c.metadata["n_chars"] < 80]
    big = [c for c in chunks if c.metadata["n_chars"] > MAX_CHARS * 1.2]
    print(f"\ntiny chunks (< 80 chars): {len(tiny)}")
    for c in tiny:
        print(f"  {c.metadata['doc_file']} #{c.metadata['chunk_index']}: "
              f"{c.text.splitlines()[-1][:70]!r}")
    print(f"oversized chunks (> {int(MAX_CHARS * 1.2)} chars): {len(big)}")
    for c in big:
        print(f"  {c.metadata['doc_file']} #{c.metadata['chunk_index']} "
              f"({c.metadata['n_chars']} chars, {c.metadata['kind']})")

    print(f"\n{args.samples} random chunks:")
    for c in random.Random(0).sample(chunks, args.samples):
        show(c)


if __name__ == "__main__":
    main()