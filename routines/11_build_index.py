#!/usr/bin/env python3
"""Chunk the corpus, embed with OpenAI, and store in a local LanceDB.

Chunking is a token window rather than a paragraph splitter, so every passage
lands in the 400-600 token band by construction: window 500, stride 425, which
is exactly 15% overlap. A trailing fragment under MIN_TAIL_TOKENS is merged
back into the previous chunk instead of being emitted short.

Each chunk keeps the source url, page title, and nearest preceding heading.
Without those a retrieved chunk is uninterpretable: you can see that something
matched but not which page or section to go fix.

NAMESPACES

Every chunk carries a `namespace`:

    site            your live site, crawled by routines/10_crawl_site.py
    draft:{stem}    one local markdown file that is not on the site yet

Drafts share the table with the site corpus rather than living in a second
store, so routine 12 can score a draft and the live site against the same
prompts and routine 13 can diff them. They never mix at query time, because 12
always scopes to a namespace. This is how you find out whether a page you are
about to publish would actually answer the question it was written for.

Writes are delete-then-append, never whole-table overwrite. Rebuilding the site
corpus deletes only `namespace = 'site'`, so an indexed draft survives a site
rebuild; re-indexing a draft deletes only that draft's namespace, so editing and
re-running never leaves stale chunks from the previous version behind.

tiktoken (cl100k_base) is the right tokenizer here because the chunks are sized
for an OpenAI embedding model. It is NOT a valid tokenizer for Claude calls.
"""

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import lancedb
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
PRICE_PER_MTOK = 0.02  # USD per 1M tokens, text-embedding-3-small
BATCH_SIZE = 100

CHUNK_TOKENS = 500          # inside the 400-600 band
OVERLAP_RATIO = 0.15
STRIDE = int(CHUNK_TOKENS * (1 - OVERLAP_RATIO))  # 425
MIN_TAIL_TOKENS = 120       # shorter tail gets merged into the previous chunk

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "content" / "site"
INDEX_DIR = ROOT / "data" / "index"
TABLE_NAME = "chunks"

SITE_NAMESPACE = "site"
DRAFT_PREFIX = "draft:"

# Crawled files kept on disk but deliberately NOT embedded, by filename as
# written by routines/10_crawl_site.py. Each entry needs a reason, because an
# exclusion is a thumb on the scale of every result the index ever produces and
# a silent one is indistinguishable from a bug.
#
#   llms-txt.md   /llms.txt is a summary written for machines, not a page a
#                 human ever lands on. It restates the whole site in one dense
#                 document, so on a small corpus it wins retrieval for several
#                 prompts at once and answers "your best match is llms.txt",
#                 which is less actionable than a result naming a real page.
#                 Delete this line to put it back.
#
# Exclusions apply to the site namespace only. A --draft is always indexed:
# testing a draft is an explicit request to score that specific file.
EXCLUDE_FROM_INDEX = ["llms-txt.md"]

FRONT_RE = re.compile(r"^---\n(.*?)\n---\n", re.S)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")

_encoder = tiktoken.get_encoding("cl100k_base")


def parse_front_matter(text):
    """Read the small fixed YAML header written by 10_crawl_site.py."""
    match = FRONT_RE.match(text)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta, text[match.end():]


def load_site_documents():
    if not SITE_DIR.exists():
        sys.exit(f"no corpus at {SITE_DIR.relative_to(ROOT)}; "
                 f"run routines/10_crawl_site.py first")
    docs, excluded = [], []
    for path in sorted(SITE_DIR.glob("*.md")):
        if path.name in EXCLUDE_FROM_INDEX:
            excluded.append(path.name)
            continue
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        if not body.strip():
            print(f"  {path.name}: empty after front matter, skipping",
                  file=sys.stderr)
            continue
        docs.append({
            "path": path,
            "namespace": SITE_NAMESPACE,
            "url": meta.get("url", ""),
            "title": meta.get("title", ""),
            "body": body,
        })
    # Printed every run, never silent: the reader of a report has to be able to
    # see what was left out of the corpus that produced it.
    if excluded:
        print(f"excluded from the index by EXCLUDE_FROM_INDEX "
              f"(still on disk): {', '.join(excluded)}")

    if not docs:
        sys.exit(f"{SITE_DIR.relative_to(ROOT)} contains no usable documents "
                 f"after exclusions; refusing to build an empty index")
    return docs


def load_draft_documents(paths, name=None):
    """One or more local files into a SINGLE draft namespace.

    Multiple paths share a namespace rather than getting one each, because the
    question a multi-file draft asks is which of these pages answers a prompt
    best. One namespace per file would score each page in isolation and no page
    could ever outrank another, which is the comparison worth having.

    The namespace defaults to the file stem for a single path, and must be named
    explicitly with --draft-name for several.
    """
    resolved = []
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            sys.exit(f"draft not found: {path}")
        resolved.append(path)

    if name:
        namespace = f"{DRAFT_PREFIX}{name}"
    elif len(resolved) == 1:
        namespace = f"{DRAFT_PREFIX}{resolved[0].stem}"
    else:
        sys.exit(f"{len(resolved)} draft files given; pass --draft-name NAME to "
                 f"say which namespace they share")

    docs = []
    for path in resolved:
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        if not body.strip():
            print(f"  {path.name}: no body text, skipping", file=sys.stderr)
            continue
        docs.append({
            "path": path,
            "namespace": namespace,
            # A draft has no live url yet. Recording the local path keeps a
            # retrieved chunk traceable to the file that produced it.
            "url": f"file://{path}",
            "title": meta.get("title", path.stem),
            "body": body,
        })
    if not docs:
        sys.exit("no draft documents had body text; refusing to index nothing")
    return docs


def tokenise_with_headings(body):
    """Return (token_ids, heading_for_each_token).

    Headings are carried per token so a chunk can report the section it starts
    in, no matter where the window boundary happens to fall.
    """
    tokens, headings = [], []
    current = ""
    for line in body.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            current = match.group(2).strip()
            piece = f"\n{match.group(1)} {current}\n"
        else:
            if not line.strip():
                continue
            piece = line + "\n"
        ids = _encoder.encode(piece)
        tokens.extend(ids)
        headings.extend([current] * len(ids))
    return tokens, headings


def chunk_document(doc):
    tokens, headings = tokenise_with_headings(doc["body"])
    if not tokens:
        return []

    windows = []
    start = 0
    while start < len(tokens):
        end = min(start + CHUNK_TOKENS, len(tokens))
        windows.append((start, end))
        if end == len(tokens):
            break
        start += STRIDE

    # Merge a short trailing window into its predecessor rather than emitting
    # a fragment that would score noisily at retrieval time.
    if len(windows) > 1 and windows[-1][1] - windows[-1][0] < MIN_TAIL_TOKENS:
        prev_start, _ = windows[-2]
        windows[-2] = (prev_start, windows[-1][1])
        windows.pop()

    chunks = []
    for i, (start, end) in enumerate(windows):
        text = _encoder.decode(tokens[start:end]).strip()
        if not text:
            continue
        chunks.append({
            "chunk_id": f"{doc['namespace']}/{doc['path'].stem}#{i}",
            "namespace": doc["namespace"],
            "url": doc["url"],
            "host": urlparse(doc["url"]).netloc,
            "title": doc["title"],
            "heading": headings[start] if start < len(headings) else "",
            "source_file": doc["path"].name,
            "chunk_index": i,
            "token_count": end - start,
            "text": text,
        })
    return chunks


def estimate(chunks):
    total = sum(c["token_count"] for c in chunks)
    cost = total / 1e6 * PRICE_PER_MTOK
    by_ns = {}
    for c in chunks:
        by_ns.setdefault(c["namespace"], [0, 0])
        by_ns[c["namespace"]][0] += 1
        by_ns[c["namespace"]][1] += c["token_count"]

    print(f"model:        {EMBED_MODEL}  (${PRICE_PER_MTOK:.2f} per 1M tokens)")
    for namespace, (n, tok) in sorted(by_ns.items()):
        print(f"  {namespace:20} {n:5} chunks  {tok:8,} tokens")
    print(f"  {'TOTAL':20} {len(chunks):5} chunks  {total:8,} tokens")
    print(f"ESTIMATED COST: ${cost:.5f}")
    return total, cost


def embed_all(client, chunks):
    vectors = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        print(f"  embedding {i + 1}-{i + len(batch)} of {len(chunks)}",
              file=sys.stderr)
        response = client.embeddings.create(
            model=EMBED_MODEL,
            input=[c["text"] for c in batch],
        )
        # The API preserves input order, but sort by index to be certain.
        for item in sorted(response.data, key=lambda d: d.index):
            vectors.append(item.embedding)
    return vectors


def connect():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(INDEX_DIR))


def open_existing(db):
    return db.open_table(TABLE_NAME) if TABLE_NAME in db.table_names() else None


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def replace_namespaces(chunks, vectors, namespaces):
    """Delete the given namespaces, then append. Never a whole-table overwrite.

    Doing it in this order means a rebuild of one namespace cannot take another
    with it, which is what keeps an indexed draft alive across a site rebuild.
    """
    rows = []
    for chunk, vector in zip(chunks, vectors):
        row = dict(chunk)
        row["vector"] = vector
        rows.append(row)

    db = connect()
    table = open_existing(db)
    if table is None:
        table = db.create_table(TABLE_NAME, data=rows)
    else:
        for namespace in namespaces:
            table.delete(f"namespace = {quote(namespace)}")
        table.add(rows)
    write_manifest(table)
    return table


def write_manifest(table):
    counts = namespace_counts(table)
    (INDEX_DIR / "manifest.json").write_text(json.dumps({
        "model": EMBED_MODEL,
        "dimensions": EMBED_DIM,
        "chunk_tokens": CHUNK_TOKENS,
        "stride": STRIDE,
        "overlap_ratio": OVERLAP_RATIO,
        "table": TABLE_NAME,
        "namespaces": counts,
        "chunk_count": sum(counts.values()),
        "built_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n")


def namespace_counts(table):
    counts = {}
    for row in table.search().select(["namespace"]).limit(10_000_000).to_list():
        counts[row["namespace"]] = counts.get(row["namespace"], 0) + 1
    return dict(sorted(counts.items()))


def cmd_list():
    db = connect()
    table = open_existing(db)
    if table is None:
        sys.exit(f"no index at {INDEX_DIR.relative_to(ROOT)}; "
                 f"run this script with --confirm first")
    counts = namespace_counts(table)
    if not counts:
        sys.exit("index exists but contains no chunks")
    print(f"{'namespace':24} chunks")
    print("-" * 32)
    for namespace, n in counts.items():
        print(f"{namespace:24} {n:6}")
    print("-" * 32)
    print(f"{'TOTAL':24} {sum(counts.values()):6}")


def cmd_clear_drafts():
    db = connect()
    table = open_existing(db)
    if table is None:
        sys.exit(f"no index at {INDEX_DIR.relative_to(ROOT)}; nothing to clear")
    before = namespace_counts(table)
    drafts = {k: v for k, v in before.items() if k.startswith(DRAFT_PREFIX)}
    if not drafts:
        print("no draft namespaces present; nothing to clear")
        return
    table.delete(f"namespace LIKE '{DRAFT_PREFIX}%'")
    write_manifest(table)
    print(f"cleared {len(drafts)} draft namespace(s), "
          f"{sum(drafts.values())} chunks:")
    for namespace, n in drafts.items():
        print(f"  {namespace:24} {n:6}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true",
                        help="required to actually embed; without it this is a dry run")
    parser.add_argument("--draft", metavar="PATH", nargs="+",
                        help="index one or more local markdown files into a single "
                             "draft namespace instead of rebuilding the site corpus")
    parser.add_argument("--draft-name", metavar="NAME",
                        help="namespace for --draft; required when several files "
                             "are given, defaults to the file stem for one")
    parser.add_argument("--clear-drafts", action="store_true",
                        help="delete every draft:* namespace and exit")
    parser.add_argument("--list", action="store_true",
                        help="show namespaces and chunk counts, then exit")
    args = parser.parse_args()

    if args.list:
        cmd_list()
        return
    if args.clear_drafts:
        cmd_clear_drafts()
        return

    docs = (load_draft_documents(args.draft, args.draft_name) if args.draft
            else load_site_documents())

    chunks = []
    for doc in docs:
        chunks.extend(chunk_document(doc))
    if not chunks:
        sys.exit("documents produced no chunks; refusing to build an empty index")

    namespaces = sorted({d["namespace"] for d in docs})
    sizes = [c["token_count"] for c in chunks]
    print(f"documents: {len(docs)}   chunks: {len(chunks)}   "
          f"namespace(s): {', '.join(namespaces)}")
    print(f"chunk tokens: min={min(sizes)} max={max(sizes)} "
          f"mean={sum(sizes) / len(sizes):.0f}  (target {CHUNK_TOKENS}, "
          f"stride {STRIDE}, overlap {OVERLAP_RATIO:.0%})")
    out_of_band = sum(1 for s in sizes if not 400 <= s <= 600)
    print(f"chunks outside the 400-600 band: {out_of_band} "
          f"(expected: at most one tail per document)\n")

    estimate(chunks)

    if not args.confirm:
        print("\ndry run: nothing embedded. Re-run with --confirm to build.")
        return

    load_dotenv(override=True)
    client = OpenAI()  # reads OPENAI_API_KEY
    vectors = embed_all(client, chunks)
    if len(vectors) != len(chunks):
        sys.exit(f"embedding count mismatch: {len(vectors)} vectors "
                 f"for {len(chunks)} chunks")

    table = replace_namespaces(chunks, vectors, namespaces)
    print(f"\nwrote {len(chunks)} chunks to {INDEX_DIR.relative_to(ROOT)}/ "
          f"(table '{TABLE_NAME}', namespace(s) {', '.join(namespaces)})")
    print("index now holds: " + ", ".join(
        f"{ns}={n}" for ns, n in namespace_counts(table).items()))


if __name__ == "__main__":
    main()
