#!/usr/bin/env python3
"""Append per-prompt batch aggregates from data/visibility.db to a Google Sheet.

One row per prompt per prompt_version per provider per run_batch, sent as a
SINGLE POST containing every row:

    {"headers": [...], "rows": [[...], [...], ...]}

Append-only by construction: this script has no notion of clearing, updating,
or addressing an existing row, so the worst it can do to the sheet is add to
it. Because a re-run would therefore duplicate rather than replace, every sent
row is recorded in the local `exports` table and skipped on later runs unless
--force is given. `run_label` ({run_batch}-{prompt_version}) is the
human-readable key to pivot and filter on in the sheet; with more than one
provider in a batch it identifies the sweep, not the row, so pivot on
run_label + provider together.

Also imported by routines/01_sweep.py, which calls export_batch() after a
sweep so every sweep exports itself.
"""

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "visibility.db"
WEBHOOK_ENV = "VISIBILITY_SHEET_WEBHOOK_URL"
TIMEOUT = 30
TOP_HOSTS = 3

# Fixed column order. Downstream sheet formulas depend on position, so append
# new columns at the end rather than inserting.
HEADERS = [
    "run_label", "run_batch", "prompt_id", "tier", "intent", "prompt_text",
    "prompt_version", "provider", "model", "iterations", "cited", "named",
    "missing", "misattributed", "mean_searches", "mean_unique_sources",
    "competitors_events", "competitors_listings",
    "competitors_topic_authorities", "top_cited_hosts",
]
COMPETITOR_GROUPS = ["events", "listings", "topic_authorities"]

# Local record of what has already been pushed, so a re-run cannot silently
# duplicate sheet rows. Written only after a POST succeeds.
#
# `provider` is part of the key. Without it, a two-provider batch emits two rows
# per prompt and the second is mistaken for a duplicate of the first and dropped.
EXPORTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS exports (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_batch      TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    prompt_id      TEXT NOT NULL,
    provider       TEXT,
    exported_at    TEXT NOT NULL
);
"""

# Created after the migrations, never in EXPORTS_SCHEMA. It names `provider`,
# so on a table predating that column it would fail before the migration that
# adds it had a chance to run.
EXPORTS_INDEX = """
CREATE INDEX IF NOT EXISTS idx_exports_key
    ON exports (run_batch, prompt_version, prompt_id, provider);
"""

# Applied to an exports table created before the provider column existed. Every
# historical export was Anthropic-only, so backfilling that value is accurate
# and keeps the existing dedup records working rather than resurrecting them.
EXPORTS_MIGRATIONS = [
    ("provider", [
        "ALTER TABLE exports ADD COLUMN provider TEXT",
        "UPDATE exports SET provider = 'anthropic' WHERE provider IS NULL",
    ]),
]


def webhook_url():
    load_dotenv(override=True)
    url = os.environ.get(WEBHOOK_ENV, "").strip()
    if not url:
        raise RuntimeError(
            f"{WEBHOOK_ENV} is not set. Add it to .env (a Google Apps Script "
            f"/exec deployment URL). Nothing was sent."
        )
    return url


def connect():
    if not DB_PATH.exists():
        raise RuntimeError(f"no database at {DB_PATH}")
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def open_db_write():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(EXPORTS_SCHEMA)
    existing = {r[1] for r in conn.execute("PRAGMA table_info(exports)")}
    for column, statements in EXPORTS_MIGRATIONS:
        if column not in existing:
            for statement in statements:
                conn.execute(statement)
    conn.executescript(EXPORTS_INDEX)
    conn.commit()
    return conn


def already_exported(conn):
    return {(r[0], r[1], r[2], r[3]) for r in conn.execute(
        "SELECT run_batch, prompt_version, prompt_id, "
        "COALESCE(provider, 'anthropic') FROM exports")}


def record_exported(conn, keys):
    stamp = datetime.now(timezone.utc).isoformat()
    conn.executemany(
        "INSERT INTO exports (run_batch, prompt_version, prompt_id, provider, "
        "exported_at) VALUES (?,?,?,?,?)",
        [(b, v, p, prov, stamp) for b, v, p, prov in keys],
    )
    conn.commit()


def row_key(row):
    idx = {h: i for i, h in enumerate(HEADERS)}
    return (row[idx["run_batch"]], row[idx["prompt_version"]],
            row[idx["prompt_id"]], row[idx["provider"]])


def list_batches(conn):
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT run_batch FROM runs ORDER BY run_batch")]


def latest_batch(conn):
    row = conn.execute(
        "SELECT run_batch FROM runs ORDER BY run_batch DESC LIMIT 1").fetchone()
    return row[0] if row else None


def hosts_of(citations_json):
    """Distinct hostnames in one run's citation list."""
    hosts = set()
    for url in json.loads(citations_json or "[]"):
        try:
            host = (urlparse(url).hostname or "").lower()
        except ValueError:
            continue
        if host:
            hosts.add(host)
    return hosts


def competitor_groups_of(competitors_json):
    """Groups present in one run, tolerating the pre-group list format."""
    value = json.loads(competitors_json or "{}")
    if isinstance(value, list):
        return {"ungrouped"} if value else set()
    return {group for group, names in value.items() if names}


def build_rows(conn, batch):
    runs = conn.execute(
        "SELECT * FROM runs WHERE run_batch = ? ORDER BY id", (batch,)).fetchall()
    if not runs:
        return []

    # Keyed on (prompt_version, prompt_id, provider), not prompt_id alone.
    # run_batch is only a date, so two sweeps on the same day share it; the v1
    # smoke test and the v2 sweep both landed on 2026-08-02. Grouping on
    # prompt_id alone would average two different prompt sets into one row and
    # emit whichever prompt_text happened to come first.
    #
    # provider is in the key for the same reason. A --provider both sweep puts
    # Anthropic and OpenAI runs in one batch, and without it they collapse into
    # a single row: iterations doubles, the ladder counts sum across vendors,
    # the means average two different models together, and the provider cell
    # reads "anthropic, openai". Wrong but plausible-looking, which is the
    # failure mode this file can least afford.
    grouped = defaultdict(list)
    order = []
    for run in runs:
        key = (run["prompt_version"] or "", run["prompt_id"], run["provider"])
        if key not in grouped:
            order.append(key)
        grouped[key].append(run)

    rows = []
    for key in order:
        rs = grouped[key]
        first = rs[0]
        prompt_id = first["prompt_id"]
        ladder = Counter(r["ladder"] for r in rs)

        host_runs = Counter()
        group_runs = Counter()
        for r in rs:
            host_runs.update(hosts_of(r["citations"]))
            group_runs.update(competitor_groups_of(r["competitors"]))

        # Ties broken alphabetically so repeated exports are byte-identical.
        top = sorted(host_runs.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_HOSTS]

        def distinct(field):
            values = sorted({r[field] for r in rs if r[field] is not None})
            return ", ".join(str(v) for v in values)

        version = first["prompt_version"] or ""
        rows.append([
            f"{batch}-{version}" if version else batch,   # run_label
            batch,
            prompt_id,
            first["tier"],
            first["intent"],
            first["prompt_text"],
            distinct("prompt_version"),
            distinct("provider"),
            distinct("model"),
            len(rs),
            ladder["cited"],
            ladder["named"],
            ladder["missing"],
            sum(1 for r in rs if r["misattributed"]),
            round(sum(r["searches"] or 0 for r in rs) / len(rs), 3),
            round(sum(r["unique_sources"] or 0 for r in rs) / len(rs), 3),
            group_runs["events"],
            group_runs["listings"],
            group_runs["topic_authorities"],
            ", ".join(host for host, _ in top),
        ])
    return rows


def post(url, rows):
    payload = {"headers": HEADERS, "rows": rows}
    response = requests.post(url, json=payload, timeout=TIMEOUT)
    if response.status_code != 200:
        raise RuntimeError(
            f"webhook returned HTTP {response.status_code}: {response.text[:300]}")
    return response.text[:300]


def export_batch(batch=None, dry_run=False, verbose=True, force=False):
    """Export one batch. Returns the rows sent (possibly empty). Raises on failure.

    Rows already recorded in `exports` are skipped with a warning unless
    --force is given, so a re-run cannot silently duplicate sheet rows.
    """
    conn = connect()
    try:
        target = batch or latest_batch(conn)
        if not target:
            raise RuntimeError("no rows in the runs table")
        rows = build_rows(conn, target)
    finally:
        conn.close()

    if not rows:
        raise RuntimeError(f"no runs found for batch {target}")

    if dry_run:
        return rows

    writer = open_db_write()
    try:
        seen = already_exported(writer)
        duplicates = [r for r in rows if row_key(r) in seen]

        if duplicates and not force:
            print(f"WARNING: {len(duplicates)} of {len(rows)} rows were already "
                  f"exported and will be skipped:", file=sys.stderr)
            for r in duplicates[:5]:
                print(f"    {row_key(r)}", file=sys.stderr)
            if len(duplicates) > 5:
                print(f"    ... and {len(duplicates) - 5} more", file=sys.stderr)
            print("  Re-send them with --force (the sheet is append-only, so "
                  "this creates duplicate sheet rows).", file=sys.stderr)
            rows = [r for r in rows if row_key(r) not in seen]

        if not rows:
            if verbose:
                print(f"nothing to export for batch {target}: "
                      f"all rows already sent. Use --force to re-send.")
            return []

        body = post(webhook_url(), rows)
        record_exported(writer, [row_key(r) for r in rows])
    finally:
        writer.close()

    if verbose:
        print(f"exported {len(rows)} rows for batch {target} "
              f"in 1 request; webhook said: {body.strip()[:200]}")
    return rows


def preview(batch, rows):
    print(f"\nbatch {batch}: {len(rows)} rows, "
          f"{len(HEADERS)} columns, 1 request\n")
    idx = {h: i for i, h in enumerate(HEADERS)}
    head = (f"{'prompt_id':9} {'provider':9} {'ver':>4} {'tier':>4} "
            f"{'intent':13} {'n':>2} "
            f"{'cit':>3} {'nam':>3} {'mis':>3} {'mattr':>5} "
            f"{'srch':>5} {'uniq':>5} {'ev':>2} {'li':>2} {'ta':>2}  top_cited_hosts")
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r[idx['prompt_id']]:9} {str(r[idx['provider']]):9} "
              f"{str(r[idx['prompt_version']]):>4} "
              f"{str(r[idx['tier']]):>4} "
              f"{str(r[idx['intent']]):13} {r[idx['iterations']]:>2} "
              f"{r[idx['cited']]:>3} {r[idx['named']]:>3} {r[idx['missing']]:>3} "
              f"{r[idx['misattributed']]:>5} "
              f"{r[idx['mean_searches']]:>5} {r[idx['mean_unique_sources']]:>5} "
              f"{r[idx['competitors_events']]:>2} "
              f"{r[idx['competitors_listings']]:>2} "
              f"{r[idx['competitors_topic_authorities']]:>2}  "
              f"{r[idx['top_cited_hosts']]}")
    print("-" * len(head))
    def spread(name):
        values = sorted({str(r[idx[name]]) for r in rows})
        return values[0] if len(values) == 1 else f"{len(values)} distinct: {values}"

    print(f"columns not shown above: model={spread('model')}, "
          f"plus prompt_text (varies by prompt)")
    payload = {"headers": HEADERS, "rows": rows}
    print(f"\npayload size: {len(json.dumps(payload)):,} bytes")
    print("first row exactly as it will be sent:")
    print(json.dumps(rows[0], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", help="YYYY-MM-DD; defaults to the latest batch")
    parser.add_argument("--all", action="store_true",
                        help="export every batch, for backfilling")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the rows and send nothing")
    parser.add_argument("--force", action="store_true",
                        help="re-send rows already recorded in the exports table")
    args = parser.parse_args()

    if args.all and args.batch:
        sys.exit("--all and --batch are mutually exclusive")

    conn = connect()
    try:
        batches = list_batches(conn) if args.all else [args.batch or latest_batch(conn)]
    finally:
        conn.close()
    if not batches or batches == [None]:
        sys.exit("no rows in the runs table")

    if not args.dry_run:
        try:
            webhook_url()  # fail before doing any work if it is unset
        except RuntimeError as exc:
            sys.exit(str(exc))

    total = 0
    for batch in batches:
        try:
            rows = export_batch(batch, dry_run=args.dry_run, force=args.force)
        except RuntimeError as exc:
            sys.exit(f"export failed for batch {batch}: {exc}")
        total += len(rows)
        if args.dry_run:
            preview(batch, rows)

    if args.dry_run:
        print(f"\ndry run: nothing sent. {total} rows across "
              f"{len(batches)} batch(es) would be posted.")


if __name__ == "__main__":
    main()
