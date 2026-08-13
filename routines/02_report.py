#!/usr/bin/env python3
"""Read-only reporting over data/visibility.db.

Hostname reporting is run-level by default: a host counts once per run that
cited it at least once, regardless of how many sentences cite it. Raw citation
counts are still available with --raw, since citation multiplicity says how
much of an answer leaned on one source.
"""

import argparse
import importlib.util
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from _config import config

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "visibility.db"

# Reuse the harness's matching logic so report and sweep can never disagree.
_spec = importlib.util.spec_from_file_location(
    "sweep", Path(__file__).with_name("01_sweep.py")
)
visibility = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(visibility)


def load(conn, prompt_version):
    conn.row_factory = sqlite3.Row
    sql = "SELECT * FROM runs"
    params = ()
    if prompt_version:
        sql += " WHERE prompt_version = ?"
        params = (prompt_version,)
    return conn.execute(sql + " ORDER BY id", params).fetchall()


def per_prompt(rows):
    print("prompt_id  n  cited named missing | mean_searches | mean_unique_sources")
    print("-" * 72)
    seen, low = [], []
    for r in rows:
        if r["prompt_id"] not in seen:
            seen.append(r["prompt_id"])
    for pid in seen:
        rs = [r for r in rows if r["prompt_id"] == pid]
        lad = Counter(r["ladder"] for r in rs)
        ms = sum(r["searches"] or 0 for r in rs) / len(rs)
        mu = sum(r["unique_sources"] or 0 for r in rs) / len(rs)
        if ms < 0.5:
            low.append(pid)
        flag = "  <-- under 0.5" if ms < 0.5 else ""
        print(
            f"{pid:9} {len(rs):2}  {lad['cited']:5} {lad['named']:5} "
            f"{lad['missing']:7} | {ms:13.2f} | {mu:19.2f}{flag}"
        )
    tot = Counter(r["ladder"] for r in rows)
    print("-" * 72)
    print(
        f"{'TOTAL':9} {len(rows):2}  {tot['cited']:5} {tot['named']:5} "
        f"{tot['missing']:7} | "
        f"{sum(r['searches'] or 0 for r in rows) / len(rows):13.2f} | "
        f"{sum(r['unique_sources'] or 0 for r in rows) / len(rows):19.2f}"
    )
    print("prompts averaging under 0.5 searches:", low or "none")


def hostnames(rows, top, raw):
    runs_with_host = Counter()   # run-level presence (default)
    raw_citations = Counter()    # total citation count
    for r in rows:
        cites = json.loads(r["citations"] or "[]")
        runs_with_host.update(visibility.citation_hosts(cites))  # set: once per run
        for url in cites:
            raw_citations.update(visibility.citation_hosts([url]))  # once per citation

    n = len(rows)
    primary, label = (raw_citations, "citations") if raw else (runs_with_host, "runs")
    print(f"\nTop {top} cited hostnames by {label}"
          f"  (distinct hosts: {len(runs_with_host)}, runs: {n})")
    print("-" * 66)
    print(f"  {'runs':>5} {'pct':>6} {'cites':>6}  hostname")
    for host, _ in primary.most_common(top):
        runs = runs_with_host[host]
        print(f"  {runs:5} {runs / n * 100:5.0f}% {raw_citations[host]:6}  {host}")


def competitors(rows, group_filter):
    n = len(rows)
    by_group = defaultdict(Counter)
    group_runs = Counter()
    for r in rows:
        hits = json.loads(r["competitors"] or "{}")
        if isinstance(hits, list):  # pre-group format
            hits = {"ungrouped": hits} if hits else {}
        for group, names in hits.items():
            if group_filter and group != group_filter:
                continue
            group_runs[group] += 1
            by_group[group].update(names)

    print(f"\nCompetitor presence  (runs: {n})")
    print("-" * 66)
    if not by_group:
        print("  no competitor hits")
        return
    for group in sorted(by_group):
        print(f"\n  [{group}]  any member present in {group_runs[group]}/{n} runs "
              f"({group_runs[group] / n * 100:.0f}%)")
        for name, c in by_group[group].most_common():
            print(f"      {c:4} runs  {c / n * 100:5.0f}%  {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # Defaults to whatever config says you are currently running, so a fresh
    # install reports on its own data instead of on a version it never had.
    p.add_argument("--prompt-version", default=config("prompts.version", "v1"),
                   help="filter to a prompt set version "
                        "(default: prompts.version from config/brand.yaml; "
                        "'all' for every row)")
    p.add_argument("--top", type=int, default=15, help="hostnames to show")
    p.add_argument("--raw", action="store_true",
                   help="rank hostnames by raw citation count instead of run presence")
    p.add_argument("--group", help="limit competitor report to one group")
    args = p.parse_args()

    if not DB_PATH.exists():
        sys.exit(f"no database at {DB_PATH}")
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    version = None if args.prompt_version == "all" else args.prompt_version
    rows = load(conn, version)
    if not rows:
        sys.exit(f"no rows for prompt_version={args.prompt_version}")

    print(f"prompt_version={args.prompt_version}  rows={len(rows)}\n")
    per_prompt(rows)
    hostnames(rows, args.top, args.raw)
    competitors(rows, args.group)
    conn.close()


if __name__ == "__main__":
    main()
