#!/usr/bin/env python3
"""Report the retrievability table and classify each prompt.

THRESHOLDS ARE A JUDGEMENT CALL, NOT A STANDARD.

There is no published cut-off for "a good cosine similarity" against
text-embedding-3-small, and nobody can tell you what number means retrievable.

  WEAK      score <  0.35   The passage is not answering the question. Topical
                            drift at best. Treat as a content gap.
  MODERATE  0.35 - 0.55     Related, but not a direct answer. A page that would
                            need reworking rather than one that is missing.
  STRONG    score >= 0.55   A direct answer to the question.

WHERE THE SHIPPED DEFAULTS COME FROM. They were derived from n=30 best-scores
during development: one 15-prompt set scored against two small corpora,
embedded with text-embedding-3-small. That distribution ran min 0.215, p25
0.425, median 0.571, p75 0.611, max 0.688. 0.55 was placed just above the
median so that STRONG means a direct answer rather than same-topic proximity,
and 0.35 above the cluster of genuine non-answers, which sat between 0.215 and
0.32.

That is one prompt set, one embedding model, two corpora, and no result was
labelled correct by a human. It is a starting prior for your first run and
nothing more. Do not quote these bands to anyone as a benchmark, and do not
report a STRONG verdict as evidence of anything until you have calibrated.

CALIBRATE ON YOUR OWN CORPUS. Run this script with `--calibrate` once you have
scored your prompts against your real site. It prints the observed
distribution, from which you set retrievability.weak_floor and
retrievability.strong_floor in config/brand.yaml. The check that the defaults
are wrong for you is simple: if every prompt comes back STRONG, the floors are
too low for your corpus and the report is telling you nothing.

RANK IS SUPPRESSED WHEN A QUERY CANNOT LOSE. See rank_is_meaningful() below.
Routine 12 scopes every query to one namespace, so the best hit is rank 1 by
construction and the column carries no information. Score is unaffected: cosine
similarity is absolute and does not care what it was compared against.
"""

import argparse
import re
import sqlite3
import statistics
import sys
from pathlib import Path

from _config import config

# Priors, not a standard. See the module docstring, then run --calibrate and
# set these in config/brand.yaml from your own corpus.
WEAK_FLOOR = config("retrievability.weak_floor", 0.35)
STRONG_FLOOR = config("retrievability.strong_floor", 0.55)

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "visibility.db"


def classify(score):
    if score is None:
        return "WEAK"
    if score >= STRONG_FLOOR:
        return "STRONG"
    if score >= WEAK_FLOOR:
        return "MODERATE"
    return "WEAK"


def connect():
    if not DB_PATH.exists():
        sys.exit(f"no database at {DB_PATH}")
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("SELECT 1 FROM retrievability LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        sys.exit("table 'retrievability' does not exist; "
                 "run routines/12_retrievability.py first")
    return conn


def latest_batch(conn, scope=None):
    sql = "SELECT run_batch FROM retrievability"
    params = ()
    if scope:
        sql += " WHERE scope = ?"
        params = (scope,)
    sql += " ORDER BY run_batch DESC LIMIT 1"
    row = conn.execute(sql, params).fetchone()
    return row[0] if row else None


def fetch(conn, batch, namespace=None):
    sql = "SELECT * FROM retrievability WHERE run_batch = ?"
    params = [batch]
    if namespace:
        sql += " AND namespace = ?"
        params.append(namespace)
    sql += " ORDER BY id"
    return conn.execute(sql, params).fetchall()


def short(text, width):
    if not text:
        return "-"
    return text if len(text) <= width else text[: width - 1] + "…"


def rank_is_meaningful(rows):
    """True only when a query could have lost to something else.

    The original test here was corpus size against top_k, on the theory that a
    corpus smaller than K makes every prompt trivially present. That was the
    wrong condition. Routine 12 scopes every query to one namespace, so the best
    hit in that namespace is rank 1 by construction: measured against a
    17-chunk corpus, comfortably larger than top_k 10, all fifteen prompts
    still returned best_rank 1.

    Rank only carries information when the retrieved set contains a competing
    corpus that ours can rank below, and competitor crawling was removed
    deliberately. So this returns False in every configuration that exists
    today, and the size test is gone. The namespace check remains so that a
    future mixed-corpus query re-enables the column rather than silently
    inheriting a suppression that no longer applies.
    """
    return len({r["namespace"] for r in rows}) > 1


def report(rows, batch, show_rank):
    first = rows[0]
    namespaces = sorted({r["namespace"] for r in rows})
    print(f"run_batch={batch}   prompts={len(rows)}   "
          f"top_k={first['top_k']}   model={first['embed_model']}")
    print(f"namespace(s): {', '.join(namespaces)}   "
          f"corpus chunks: {first['corpus_chunks']}")
    print(f"thresholds: WEAK <{WEAK_FLOOR}  MODERATE {WEAK_FLOOR}-{STRONG_FLOOR}  "
          f"STRONG >={STRONG_FLOOR}  (judgement calls, not a standard; "
          f"see module docstring)")
    # Printed on every report, not only the degenerate case. Someone reading a
    # table of verdicts needs the warning in front of them before they act on
    # it, and they will be here rather than in docs/.
    print("status and known limits: docs/retrievability.md")

    if not show_rank:
        print()
        print(f"RANK NOT REPORTED. This query was scoped to a single namespace "
              f"({namespaces[0]}), so the best hit is rank 1 by construction and "
              f"there is nothing it could have ranked below. Rank becomes "
              f"meaningful only against a competing corpus, which this project "
              f"deliberately does not maintain. Score is unaffected and is the "
              f"only signal below.")
    print()

    rank_col = f"{'rank':>4} " if show_rank else ""
    header = (f"{'prompt':9} {rank_col}{'score':>6}  {'best page':<26} "
              f"{'heading':<24} verdict")
    print(header)
    print("-" * len(header))

    counts = {}
    for row in rows:
        verdict = classify(row["best_score"])
        counts[verdict] = counts.get(verdict, 0) + 1
        score = f"{row['best_score']:.3f}" if row["best_score"] is not None else "-"
        rank = ""
        if show_rank:
            rank = f"{('#' + str(row['best_rank'])) if row['present'] else '-':>4} "
        page = short(row["best_title"] or row["best_url"], 26)
        heading = short(row["best_heading"], 24)
        print(f"{row['prompt_id']:9} {rank}{score:>6}  {page:<26} "
              f"{heading:<24} {verdict}")

    print("-" * len(header))
    for verdict in ("STRONG", "MODERATE", "WEAK"):
        n = counts.get(verdict, 0)
        print(f"  {verdict:9} {n:3}  ({n / len(rows) * 100:.0f}%)")


def calibrate(rows):
    scores = sorted(r["best_score"] for r in rows if r["best_score"] is not None)
    print("\nobserved score distribution "
          "(for replacing the thresholds with data)")
    if not scores:
        print("  no scores recorded")
        return
    print(f"  n={len(scores):3}  min={scores[0]:.3f}  "
          f"p25={scores[len(scores) // 4]:.3f}  "
          f"median={statistics.median(scores):.3f}  "
          f"p75={scores[3 * len(scores) // 4]:.3f}  max={scores[-1]:.3f}")
    print(f"  current WEAK_FLOOR={WEAK_FLOOR}  STRONG_FLOOR={STRONG_FLOOR}  "
          f"(judgement calls, not a standard)")


BATCH_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def resolve_side(conn, selector, default_batch):
    """A --compare side is either a run_batch or a namespace.

    Comparing two dates answers "did the site improve between sweeps".
    Comparing two namespaces answers "does this draft beat what is published",
    which is the part (b) question and which almost always happens inside a
    single run_batch, since a draft is indexed and scored the same day. A
    batch-only comparison cannot express it.
    """
    if BATCH_RE.match(selector):
        return fetch(conn, selector), f"batch {selector}"
    if not default_batch:
        sys.exit("no rows in retrievability to compare")
    return (fetch(conn, default_batch, selector),
            f"{selector} @ {default_batch}")


def compare(conn, selector_a, selector_b, namespace, default_batch):
    rows_a, label_a = resolve_side(conn, selector_a, default_batch)
    rows_b, label_b = resolve_side(conn, selector_b, default_batch)
    if namespace:
        rows_a = [r for r in rows_a if r["namespace"] == namespace]
        rows_b = [r for r in rows_b if r["namespace"] == namespace]
    if not rows_a:
        sys.exit(f"no rows for {label_a}")
    if not rows_b:
        sys.exit(f"no rows for {label_b}")
    batch_a, batch_b = label_a, label_b

    def index(rows):
        out = {}
        for r in rows:
            # Last write wins per prompt, so a namespace queried twice in one
            # batch reports its most recent result rather than an arbitrary one.
            out[r["prompt_id"]] = r
        return out

    a, b = index(rows_a), index(rows_b)
    shared = [p for p in b if p in a]
    only_a = sorted(p for p in a if p not in b)
    only_b = sorted(p for p in b if p not in a)

    if not shared:
        sys.exit(f"{batch_a} and {batch_b} share no prompt ids; nothing to compare")

    print(f"comparing {batch_a} -> {batch_b}"
          + (f"   namespace={namespace}" if namespace else ""))
    print(f"thresholds: WEAK <{WEAK_FLOOR}  MODERATE {WEAK_FLOOR}-{STRONG_FLOOR}  "
          f"STRONG >={STRONG_FLOOR}  (judgement calls, not a standard)\n")

    header = (f"{'prompt':9} {'before':>7} {'after':>7} {'delta':>7}  "
              f"{'verdict':<22} best page after")
    print(header)
    print("-" * len(header))

    improved = regressed = unchanged = 0
    for pid in sorted(shared, key=lambda p: -( (b[p]["best_score"] or 0)
                                               - (a[p]["best_score"] or 0))):
        before = a[pid]["best_score"]
        after = b[pid]["best_score"]
        vb, va = classify(before), classify(after)
        delta = (after or 0) - (before or 0)
        if delta > 0.001:
            improved += 1
        elif delta < -0.001:
            regressed += 1
        else:
            unchanged += 1
        move = f"{vb} -> {va}" if vb != va else va
        print(f"{pid:9} {(f'{before:.3f}' if before is not None else '-'):>7} "
              f"{(f'{after:.3f}' if after is not None else '-'):>7} "
              f"{delta:+7.3f}  {move:<22} "
              f"{short(b[pid]['best_title'] or b[pid]['best_url'], 28)}")

    print("-" * len(header))
    print(f"  improved {improved}   regressed {regressed}   unchanged {unchanged}"
          f"   (of {len(shared)} shared prompts)")
    if only_a:
        print(f"  only in {batch_a}: {', '.join(only_a)}")
    if only_b:
        print(f"  only in {batch_b}: {', '.join(only_b)}")

    # A draft-vs-site comparison is the part (b) question, so name it plainly.
    scopes = {r["scope"] for r in rows_a} | {r["scope"] for r in rows_b}
    if scopes == {"site", "draft"}:
        print("\nThis diffs a draft against the live site. A positive delta "
              "means the draft answers that prompt better than anything "
              "currently published.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-batch", help="default: most recent batch")
    parser.add_argument("--namespace",
                        help="restrict to one namespace, e.g. site or draft:my-post")
    parser.add_argument("--scope", choices=["site", "draft"],
                        help="restrict to site or draft rows")
    parser.add_argument("--calibrate", action="store_true",
                        help="also print the observed score distribution")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"),
                        help="diff two sides for the prompts they share. Each side is either a run_batch (YYYY-MM-DD) or a namespace (site, draft:my-post) within --run-batch")
    args = parser.parse_args()

    conn = connect()

    if args.compare:
        compare(conn, args.compare[0], args.compare[1], args.namespace,
                args.run_batch or latest_batch(conn))
        conn.close()
        return

    batch = args.run_batch or latest_batch(conn, args.scope)
    if not batch:
        sys.exit("no rows in retrievability; "
                 "run routines/12_retrievability.py first")

    rows = fetch(conn, batch, args.namespace)
    if args.scope:
        rows = [r for r in rows if r["scope"] == args.scope]
    if not rows:
        sys.exit(f"no rows for run_batch {batch}"
                 + (f" namespace {args.namespace}" if args.namespace else "")
                 + (f" scope {args.scope}" if args.scope else "")
                 + "; refusing to classify on no data")

    # Mixed namespaces in one report would average corpora of different sizes
    # and print one corpus_chunks value as though it covered all of them.
    namespaces = sorted({r["namespace"] for r in rows})
    if len(namespaces) > 1:
        sys.exit(f"batch {batch} spans {len(namespaces)} namespaces "
                 f"({', '.join(namespaces)}). Pass --namespace to pick one, "
                 f"or --scope site|draft.")

    report(rows, batch, show_rank=rank_is_meaningful(rows))
    if args.calibrate:
        calibrate(rows)
    conn.close()


if __name__ == "__main__":
    main()
