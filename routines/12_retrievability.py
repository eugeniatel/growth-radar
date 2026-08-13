#!/usr/bin/env python3
"""Query the local index with the priority prompts and record what surfaces.

For each prompt: embed it, retrieve the top K chunks from one namespace, and
record best rank, best similarity, and which page and heading the winning chunk
came from.

Two modes, matching the two questions the index exists to answer.

  Diagnosis (default). Scope is the live site corpus. A strong score here on a
  prompt that the visibility sweep recorded as `missing` means our page does
  answer the question and the model still did not cite it, which is a
  retrieval or authority problem rather than a content gap. That cross-check
  against the `runs` table is the diagnosis; this table supplies half of it.

  Draft testing (--draft-only, --draft NAME). Scope is a draft namespace that
  is not on the site yet, so a page can be scored against the prompts it was
  written for before it ships. Pair with --prompt-id to score only those
  prompts instead of burying them in the full set.

Results land in data/visibility.db, table `retrievability`, using the same
run_batch convention as the `runs` table (today's ISO date).

Similarity is cosine. LanceDB returns `_distance`; with the cosine metric that
is 1 - cosine_similarity, so similarity is recovered as 1 - distance.

`corpus_chunks` is recorded on every row on purpose. When the namespace holds
fewer chunks than top_k, every query retrieves the whole namespace and rank
carries no information at all. Routine 13 reads this column to decide whether
reporting rank is honest.
"""

import argparse
import json
import sqlite3
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import lancedb
import yaml
from dotenv import load_dotenv
from openai import OpenAI

from _config import config

EMBED_MODEL = "text-embedding-3-small"
TOP_K = 10

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_PATH = ROOT / "prompts" / "priority_prompts.yaml"
INDEX_DIR = ROOT / "data" / "index"
DB_PATH = ROOT / "data" / "visibility.db"
TABLE_NAME = "chunks"

SITE_NAMESPACE = "site"
DRAFT_PREFIX = "draft:"

SCHEMA = """
CREATE TABLE IF NOT EXISTS retrievability (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_batch           TEXT NOT NULL,
    ts                  TEXT NOT NULL,
    prompt_id           TEXT NOT NULL,
    prompt_text         TEXT NOT NULL,
    tier                TEXT,
    intent              TEXT,
    prompt_version      TEXT,
    embed_model         TEXT NOT NULL,
    top_k               INTEGER NOT NULL,
    scope               TEXT NOT NULL,
    namespace           TEXT NOT NULL,
    draft_name          TEXT,
    corpus_chunks       INTEGER NOT NULL,
    present             INTEGER NOT NULL,
    best_rank           INTEGER,
    best_score          REAL,
    best_url            TEXT,
    best_title          TEXT,
    best_heading        TEXT,
    hit_count           INTEGER NOT NULL,
    top_chunks          TEXT
);
CREATE INDEX IF NOT EXISTS idx_retr_prompt_batch
    ON retrievability (prompt_id, run_batch);
CREATE INDEX IF NOT EXISTS idx_retr_scope
    ON retrievability (run_batch, scope, namespace);
"""


def load_prompts(tier, only_ids):
    if not PROMPTS_PATH.exists():
        sys.exit(f"missing {PROMPTS_PATH}")
    data = yaml.safe_load(PROMPTS_PATH.read_text()) or {}
    prompts = []
    for p in data.get("prompts") or []:
        text = p.get("text") or p.get("prompt")
        if not text:
            continue
        pid = p.get("id") or text[:40]
        if only_ids:
            if pid not in only_ids:
                continue
        elif tier and str(p.get("tier", "A")) != str(tier):
            continue
        prompts.append({
            "id": pid,
            "text": text,
            "tier": p.get("tier", "A"),
            "intent": p.get("intent"),
        })

    if only_ids:
        missing = [i for i in only_ids if i not in {p["id"] for p in prompts}]
        if missing:
            sys.exit(f"unknown prompt id(s): {', '.join(missing)}")
    return prompts


def open_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def open_table():
    if not INDEX_DIR.exists():
        sys.exit(f"no index at {INDEX_DIR.relative_to(ROOT)}; "
                 f"run routines/11_build_index.py --confirm first")
    db = lancedb.connect(str(INDEX_DIR))
    if TABLE_NAME not in db.table_names():
        sys.exit(f"table '{TABLE_NAME}' not found in {INDEX_DIR.relative_to(ROOT)}")
    return db.open_table(TABLE_NAME)


def namespace_counts(table):
    counts = {}
    for row in table.search().select(["namespace"]).limit(10_000_000).to_list():
        counts[row["namespace"]] = counts.get(row["namespace"], 0) + 1
    return dict(sorted(counts.items()))


def resolve_namespaces(table, args):
    """Pick which namespaces to query, and fail loudly if they are empty."""
    counts = namespace_counts(table)
    if not counts:
        sys.exit("the index contains no chunks; refusing to classify on no data")

    if args.draft:
        wanted = args.draft if args.draft.startswith(DRAFT_PREFIX) \
            else DRAFT_PREFIX + args.draft
        if wanted not in counts:
            available = [k for k in counts if k.startswith(DRAFT_PREFIX)]
            sys.exit(f"no such draft namespace {wanted!r}. "
                     f"Indexed drafts: {', '.join(available) or 'none'}")
        chosen = [wanted]
    elif args.draft_only:
        chosen = [k for k in counts if k.startswith(DRAFT_PREFIX)]
        if not chosen:
            sys.exit("no draft namespaces in the index. Index one with "
                     "routines/11_build_index.py --draft PATH --confirm")
    else:
        if SITE_NAMESPACE not in counts:
            sys.exit(f"namespace {SITE_NAMESPACE!r} is not in the index. "
                     f"Run routines/10_crawl_site.py then "
                     f"routines/11_build_index.py --confirm")
        chosen = [SITE_NAMESPACE]

    return [(ns, counts[ns]) for ns in chosen]


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def search(table, vector, namespace, k):
    rows = (table.search(vector)
            .where(f"namespace = {quote(namespace)}", prefilter=True)
            .metric("cosine")
            .limit(k)
            .to_list())
    results = []
    for rank, row in enumerate(rows, 1):
        distance = row.get("_distance")
        results.append({
            "rank": rank,
            "score": None if distance is None else 1.0 - float(distance),
            "namespace": row.get("namespace"),
            "url": row.get("url"),
            "title": row.get("title"),
            "heading": row.get("heading"),
            "chunk_id": row.get("chunk_id"),
        })
    return results


def best_of(results):
    if not results:
        return {"present": 0, "rank": None, "score": None, "url": None,
                "title": None, "heading": None, "count": 0}
    best = min(results, key=lambda r: r["rank"])
    return {
        "present": 1,
        "rank": best["rank"],
        "score": best["score"],
        "url": best["url"],
        "title": best["title"],
        "heading": best["heading"],
        "count": len(results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", default="A")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--prompt-version", default=config("prompts.version", "v1"),
                        help="recorded alongside results for comparability "
                             "(default: prompts.version from config/brand.yaml)")
    parser.add_argument("--draft-only", action="store_true",
                        help="query draft namespaces instead of the site corpus")
    parser.add_argument("--draft", metavar="NAME",
                        help="query one named draft namespace")
    parser.add_argument("--prompt-id", metavar="IDS",
                        help="comma-separated prompt ids; overrides --tier. Use "
                             "this to score a draft against the prompts it "
                             "was written for")
    args = parser.parse_args()

    if args.draft and args.draft_only:
        sys.exit("--draft and --draft-only are mutually exclusive")

    only_ids = [i.strip() for i in args.prompt_id.split(",")] if args.prompt_id else []
    prompts = load_prompts(args.tier, only_ids)
    if not prompts:
        sys.exit(f"no prompts for tier {args.tier}")

    load_dotenv(override=True)
    table = open_table()
    targets = resolve_namespaces(table, args)

    client = OpenAI()
    conn = open_db()
    run_batch = date.today().isoformat()

    response = client.embeddings.create(
        model=EMBED_MODEL, input=[p["text"] for p in prompts])
    vectors = [d.embedding for d in sorted(response.data, key=lambda d: d.index)]

    written = 0
    for namespace, corpus_chunks in targets:
        scope = "draft" if namespace.startswith(DRAFT_PREFIX) else "site"
        draft_name = namespace[len(DRAFT_PREFIX):] if scope == "draft" else None

        print(f"\nnamespace {namespace}  ({corpus_chunks} chunks, "
              f"top_k={args.top_k})")
        if corpus_chunks <= args.top_k:
            print(f"  NOTE: {corpus_chunks} chunks <= top_k {args.top_k}, so every "
                  f"query returns the whole namespace and rank is meaningless "
                  f"here. Score is the only signal. Recorded so routine 13 can "
                  f"suppress rank rather than imply it means something.")

        for prompt, vector in zip(prompts, vectors):
            results = search(table, vector, namespace, args.top_k)
            best = best_of(results)

            conn.execute(
                """INSERT INTO retrievability (
                       run_batch, ts, prompt_id, prompt_text, tier, intent,
                       prompt_version, embed_model, top_k, scope, namespace,
                       draft_name, corpus_chunks, present, best_rank, best_score,
                       best_url, best_title, best_heading, hit_count, top_chunks
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_batch, datetime.now(timezone.utc).isoformat(),
                    prompt["id"], prompt["text"], prompt["tier"], prompt["intent"],
                    args.prompt_version, EMBED_MODEL, args.top_k, scope, namespace,
                    draft_name, corpus_chunks, best["present"], best["rank"],
                    best["score"], best["url"], best["title"], best["heading"],
                    best["count"], json.dumps(results),
                ),
            )
            conn.commit()  # per row, matching the runs-table convention
            written += 1

            score = f"{best['score']:.3f}" if best["score"] is not None else "-"
            where = best["title"] or best["url"] or "-"
            heading = f" / {best['heading']}" if best["heading"] else ""
            print(f"  {prompt['id']:9} score={score:>6}  {where}{heading}")

    conn.close()
    print(f"\nwrote {written} rows to retrievability (run_batch={run_batch})")


if __name__ == "__main__":
    main()
