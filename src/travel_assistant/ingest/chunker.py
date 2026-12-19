"""Split policy documents (Markdown with a metadata header) into chunks.

Order of operations:
  1. read the metadata header (doc_type, operator, language, source, ...)
  2. split the body into sections at headings
  3. split each section into blocks: paragraphs and tables (never cut here)
  4. pack whole blocks into chunks of up to MAX_CHARS
  5. only a block that is too big on its own is split:
       - paragraphs at sentence ends, with a small overlap
       - tables between rows, repeating the header row in every piece
Every chunk starts with its heading path, so it still makes sense on its own.
"""
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

MAX_CHARS = 800          # body size of a chunk (heading path not counted)
MIN_CHARS = 80           # smaller pieces are merged into the next one
OVERLAP_CHARS = 200      # max size of the sentence carried over between pieces
NAMESPACE = uuid.UUID("6f1c2a52-6f0e-4f8e-9a51-1f5e2b7c9d10")   # for stable ids

SEPARATOR_ROW = re.compile(r"^\|\s*:?-{3,}")
SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")


@dataclass
class Chunk:
    id: str
    text: str                      # what gets embedded: heading path + body
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------- parsing
def read_front_matter(raw):
    """Return (metadata dict, body). Header is simple 'key: value' lines."""
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    meta, i = {}, 1
    while i < len(lines) and lines[i].strip() != "---":
        if ":" in lines[i]:
            key, value = lines[i].split(":", 1)
            meta[key.strip()] = value.strip()
        i += 1
    return meta, "\n".join(lines[i + 1:])


def split_sections(body):
    """Yield (heading_path, lines) for each part of the document."""
    stack, current = [], []
    for line in body.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if current:
                yield list(stack), current
            level = len(m.group(1))
            title = re.sub(r"</?u>|\*\*", "", m.group(2)).strip(" :-")
            stack = [h for h in stack if h[0] < level] + [(level, title)]
            current = []
        else:
            current.append(line)
    if current:
        yield list(stack), current


def split_blocks(lines):
    """Group lines into blocks: ('table', [rows]) or ('text', paragraph)."""
    blocks, buf, kind = [], [], None

    def flush():
        nonlocal buf, kind
        if buf:
            if kind == "table":
                blocks.extend(table_or_text(buf))
            else:
                is_list = any(re.match(r"\s*([-*]|\d+\.)\s", l) for l in buf)
                sep = "\n" if is_list else " "          # keep list items on their own lines
                text = sep.join(l.strip() for l in buf).strip()
                if text:
                    blocks.append(("text", text))
        buf, kind = [], None

    for line in lines:
        is_row = line.lstrip().startswith("|")
        if not line.strip():
            flush()
        elif is_row:
            if kind != "table":
                flush()
                kind = "table"
            buf.append(line.strip())
        else:
            if kind == "table":
                flush()
            kind = "text"
            buf.append(line)
    flush()
    return keep_questions_with_answers(blocks)


def keep_questions_with_answers(blocks):
    """FAQ pages often write questions as plain lines, not headings. A short
    paragraph ending in '?' is joined to the paragraph after it, so a
    question is never separated from its answer."""
    out, i = [], 0
    while i < len(blocks):
        kind, content = blocks[i]
        if (kind == "text" and content.rstrip().endswith("?") and len(content) < 300
                and i + 1 < len(blocks) and blocks[i + 1][0] == "text"):
            out.append(("text", content + "\n" + blocks[i + 1][1]))
            i += 2
        else:
            out.append((kind, content))
            i += 1
    return out


def table_or_text(rows):
    """Real tables stay tables. 'Tables' that are really page layout
    (no separator row and long single cells) are turned back into text."""
    has_separator = any(SEPARATOR_ROW.match(r) for r in rows)
    if has_separator or max(len(r) for r in rows) <= 300:
        return [("table", rows)]
    out = []
    for r in rows:
        cells = [c.strip() for c in r.strip("|").split("|") if c.strip()]
        if cells:
            out.append(("text", " ".join(cells)))
    return out


# ---------------------------------------------------------------- splitting
def split_long_text(text):
    """Split a too-long paragraph or list. Lists are split between items;
    paragraphs at sentence ends, carrying the last sentence over as overlap."""
    if "\n" in text:                                   # a list: items are the units
        units, sep = [], "\n"
        for item in text.split("\n"):
            units.extend(split_long_text(item) if len(item) > MAX_CHARS else [item])
        overlap = False
    else:
        units, sep = [s for s in SENTENCE_END.split(text) if s.strip()], " "
        overlap = True
    pieces, current = [], []
    for u in units:
        while len(u) > MAX_CHARS:                       # one giant "sentence"
            pieces.append(u[:MAX_CHARS])
            u = u[MAX_CHARS - OVERLAP_CHARS // 2:]
        if current and len(sep.join(current + [u])) > MAX_CHARS:
            pieces.append(sep.join(current))
            last = current[-1]
            current = [last] if overlap and len(last) <= OVERLAP_CHARS else []
        current.append(u)
    if current:
        pieces.append(sep.join(current))
    return pieces


def split_long_table(rows):
    """Split a too-long table between rows, repeating its header row."""
    header = []
    if len(rows) > 1 and SEPARATOR_ROW.match(rows[1]):
        header, rows = rows[:2], rows[2:]
    head_len = sum(len(r) + 1 for r in header)
    pieces, current = [], []
    for row in rows:
        size = head_len + sum(len(r) + 1 for r in current) + len(row)
        if current and size > MAX_CHARS:
            pieces.append(header + current)
            current = []
        current.append(row)
    if current:
        pieces.append(header + current)
    return pieces


# ---------------------------------------------------------------- chunking
def doc_root(meta):
    """The first part of every heading path: who the document is about."""
    root = meta.get("operator", "Unknown")
    if meta.get("operator") == "all":
        root = "All operators (platform policy)"
    if meta.get("doc_type") == "operator_policy" and meta.get("policy_version"):
        root += (f" (policy version {meta['policy_version']}, "
                 f"effective {meta.get('effective_from', '?')})")
    return root


def chunk_document(path, rel_name):
    meta, body = read_front_matter(path.read_text(encoding="utf-8"))
    root = doc_root(meta)
    pieces = []                       # (heading_path_str, body_text, kind)

    for stack, lines in split_sections(body):
        titles = [t for _, t in stack]
        # don't repeat the operator name if the title already starts with it
        if titles and titles[0].lower().startswith(meta.get("operator", "~").lower()):
            titles = titles[1:]
        path_str = " › ".join([root] + titles)

        current, current_kind = [], "text"
        def flush():
            nonlocal current, current_kind
            if current:
                pieces.append((path_str, "\n\n".join(current), current_kind))
            current, current_kind = [], "text"

        for kind, content in split_blocks(lines):
            if kind == "table":
                text = "\n".join(content)
                if len(text) > MAX_CHARS:
                    flush()
                    for part in split_long_table(content):
                        pieces.append((path_str, "\n".join(part), "table_part"))
                    continue
                block_kind = "table"
            else:
                text = content
                if len(text) > MAX_CHARS:
                    if current and current_kind == "text" and \
                            sum(len(c) for c in current) < MIN_CHARS:
                        text = " ".join(current) + " " + text   # e.g. a pseudo-heading
                        current = []
                    flush()
                    for part in split_long_text(text):
                        pieces.append((path_str, part, "text_part"))
                    continue
                block_kind = "text"
            size = sum(len(c) + 2 for c in current) + len(text)
            if current and size > MAX_CHARS:
                flush()
            current.append(text)
            if block_kind == "table":
                current_kind = "table"
        flush()

    pieces = merge_tiny(pieces)
    chunks = []
    for i, (path_str, text, kind) in enumerate(pieces):
        chunk_id = str(uuid.uuid5(NAMESPACE, f"{rel_name}#{i}"))
        chunks.append(Chunk(
            id=chunk_id,
            text=f"{path_str}\n\n{text}",
            metadata=dict(
                doc_file=rel_name,
                chunk_index=i,
                heading_path=path_str,
                kind=kind,
                n_chars=len(text),
                doc_type=meta.get("doc_type", ""),
                operator=meta.get("operator", ""),
                language=meta.get("language", "en"),
                source=meta.get("source", ""),
                saved_on=meta.get("saved_on", ""),
                policy_version=int(meta["policy_version"]) if meta.get("policy_version") else None,
                effective_from=meta.get("effective_from", ""),
                is_current=True,          # fixed up across documents below
            )))
    return chunks


def merge_tiny(pieces):
    """A very small text piece (e.g. 'Policy version 2, effective ...' or a
    lone pseudo-heading) is merged into the start of the next piece, if the
    result still fits. Small pieces under a real heading of their own
    (e.g. '› Pets') are kept: their heading path gives them context."""
    out, carry = [], None
    for i, (path_str, text, kind) in enumerate(pieces):
        if carry:
            text = carry + "\n\n" + text
            carry = None
        nxt = pieces[i + 1] if i + 1 < len(pieces) else None
        if (kind == "text" and len(text) < MIN_CHARS and nxt
                and (nxt[0].startswith(path_str) or path_str.startswith(nxt[0]))
                and len(text) + len(nxt[1]) <= MAX_CHARS * 1.2):
            carry = text
            continue
        out.append((path_str, text, kind))
    return out


def mark_current_versions(chunks):
    """For operator policies with several versions, only the latest is current."""
    latest = {}
    for c in chunks:
        m = c.metadata
        if m["doc_type"] == "operator_policy" and m["policy_version"]:
            latest[m["operator"]] = max(latest.get(m["operator"], 0), m["policy_version"])
    for c in chunks:
        m = c.metadata
        if m["doc_type"] == "operator_policy" and m["policy_version"]:
            m["is_current"] = m["policy_version"] == latest[m["operator"]]


def chunk_all(data_dir):
    """Chunk every .md file under data/policies and data/public."""
    chunks = []
    for folder in ["policies", "public"]:
        for path in sorted((data_dir / folder).glob("*.md")):
            chunks.extend(chunk_document(path, f"{folder}/{path.name}"))
    mark_current_versions(chunks)
    return chunks