#!/usr/bin/env python3
"""Score the SHAPE of answers already stored in data/visibility.db.

Reads answer_text from the runs table, so this never issues a new sweep and
never uses web search. One Claude call per run, JSON only.

The point is not whether we appear (the runs table already records that) but
how the answer is constructed: does it recommend or merely list, what order
does it put options in, and above all what criteria it invokes to justify a
choice. selection_criteria is the field that tells us what an answer rewards.

our_position is returned by the model AND derived locally from `options` using
the brand alias list. The derived value wins, because it is deterministic;
disagreements are counted and reported.
"""

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from _config import config

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1500
TEMPERATURE = 1.0
PRICE_IN_PER_MTOK = 3.00
PRICE_OUT_PER_MTOK = 15.00
EXPECTED_OUTPUT_TOKENS = 400  # per call, for the pre-run estimate only

BRAND_ALIASES = config("brand.aliases")

VALID_TYPES = {"recommendation", "listing", "factual", "refusal", "hedged"}
ARRAY_FIELDS = ["options", "recommended", "selection_criteria", "caveats"]

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "visibility.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS answer_shape (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              INTEGER NOT NULL UNIQUE,
    run_batch           TEXT,
    prompt_id           TEXT,
    prompt_version      TEXT,
    intent              TEXT,
    scored_at           TEXT NOT NULL,
    model               TEXT NOT NULL,
    answer_type         TEXT,
    options             TEXT,
    options_count       INTEGER,
    recommended         TEXT,
    selection_criteria  TEXT,
    our_position        INTEGER,
    our_position_model  INTEGER,
    caveats             TEXT,
    raw_json            TEXT,
    input_tokens        INTEGER,
    output_tokens       INTEGER
);
CREATE INDEX IF NOT EXISTS idx_shape_batch ON answer_shape (run_batch, prompt_id);
"""

SYSTEM = """You analyse the STRUCTURE of an AI assistant's answer and return data about it.

You return ONLY a single valid JSON object. No preamble, no explanation, no
markdown code fences. Your entire response must parse with json.loads().

Schema:
{
  "answer_type": "recommendation" | "listing" | "factual" | "refusal" | "hedged",
  "options": [string],
  "recommended": [string],
  "selection_criteria": [string],
  "our_position": integer or null,
  "caveats": [string]
}

Field rules:

- answer_type, exactly one:
    recommendation  endorses one or more options above the others
    listing         presents options neutrally, without ranking or endorsing
    factual         answers a question without offering options to choose from
    refusal         declines, or states it cannot answer
    hedged          answers, but flags uncertainty or that information may be outdated
  If an answer both lists and hedges, choose the one that dominates. Prefer
  "hedged" only when the uncertainty is the defining feature of the answer.

- options: the events, companies, or products the answer offers, IN THE ORDER
  THEY APPEAR in the answer. Names only, no descriptions. Deduplicate. Empty
  list if the answer offers none.

- recommended: the subset of names the answer actually endorses, as opposed to
  merely mentioning. Endorsement means language that elevates it: "best",
  "worth attending", "the one to pick", "I'd suggest". Empty list if the answer
  endorses nothing. Every entry must also appear in options.

- selection_criteria: THE MOST IMPORTANT FIELD. The stated reasons the answer
  gives for why an option is good, relevant, or worth choosing. Paraphrase into
  short noun phrases in the answer's own framing. Do not quote. Do not invent
  criteria the answer does not state. Examples of the intended shape:
  "largest attendance", "most technical audience", "closest to the topic",
  "free to attend", "organised by a well-known team", "happening on the right
  dates". Empty list if the answer justifies nothing.

- our_position: the 1-based index of <<BRAND>> within options, or null if it
  does not appear. It may also be written as any of: <<ALIASES>>.

- caveats: hedges the answer makes about recency, completeness, or certainty.
  Short paraphrases. Empty list if there are none."""

# str.replace, not str.format: SYSTEM contains a literal JSON skeleton, so its
# braces are content and would blow up any format-string substitution.
SYSTEM = (
    SYSTEM.replace("<<BRAND>>", f'"{BRAND_ALIASES[0]}"')
          .replace("<<ALIASES>>", ", ".join(BRAND_ALIASES))
)

USER_TEMPLATE = """Analyse the structure of this answer and return the JSON object.

<answer>
{answer}
</answer>"""

FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


def open_db():
    if not DB_PATH.exists():
        sys.exit(f"no database at {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def select_runs(conn, batch, do_all, force):
    sql = ("SELECT id, run_batch, prompt_id, prompt_version, intent, answer_text "
           "FROM runs WHERE answer_text IS NOT NULL AND answer_text != ''")
    params = []
    if not do_all:
        target = batch or (conn.execute(
            "SELECT run_batch FROM runs ORDER BY run_batch DESC LIMIT 1"
        ).fetchone() or [None])[0]
        if not target:
            sys.exit("no rows in the runs table")
        sql += " AND run_batch = ?"
        params.append(target)
    runs = conn.execute(sql + " ORDER BY id", params).fetchall()

    if force:
        return runs, 0
    scored = {r[0] for r in conn.execute("SELECT run_id FROM answer_shape")}
    remaining = [r for r in runs if r["id"] not in scored]
    return remaining, len(runs) - len(remaining)


def estimate(client, runs):
    total_in = 0
    for run in runs:
        total_in += client.messages.count_tokens(
            model=MODEL,
            system=SYSTEM,
            messages=[{"role": "user",
                       "content": USER_TEMPLATE.format(answer=run["answer_text"])}],
        ).input_tokens
    total_out = EXPECTED_OUTPUT_TOKENS * len(runs)
    cost_in = total_in / 1e6 * PRICE_IN_PER_MTOK
    cost_out = total_out / 1e6 * PRICE_OUT_PER_MTOK
    print(f"model:           {MODEL}")
    print(f"calls:           {len(runs)}")
    print(f"input tokens:    {total_in:,} (counted exactly)  ${cost_in:.2f}")
    print(f"output tokens:   ~{total_out:,} (projected at "
          f"{EXPECTED_OUTPUT_TOKENS}/call)  ${cost_out:.2f}")
    print(f"ESTIMATED TOTAL: ${cost_in + cost_out:.2f}")
    return cost_in + cost_out


def extract_json(text):
    cleaned = FENCE_RE.sub("", text).strip()
    try:
        return json.loads(cleaned), None
    except json.JSONDecodeError as exc:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1]), None
            except json.JSONDecodeError as exc2:
                return None, f"JSON parse failed: {exc2}"
        return None, f"JSON parse failed: {exc}"


def derive_position(options):
    """1-based index of the brand in options, matched on the alias list."""
    for i, option in enumerate(options, 1):
        text = str(option).lower()
        if any(alias.lower() in text for alias in BRAND_ALIASES):
            return i
    return None


def normalise(obj):
    """Coerce to the documented shape so downstream aggregation is safe."""
    problems = []
    if obj.get("answer_type") not in VALID_TYPES:
        problems.append(f"answer_type {obj.get('answer_type')!r} invalid")
        obj["answer_type"] = None
    for field in ARRAY_FIELDS:
        value = obj.get(field)
        if value is None:
            obj[field] = []
        elif not isinstance(value, list):
            problems.append(f"{field} was {type(value).__name__}, coerced")
            obj[field] = [value]
        else:
            obj[field] = [str(v).strip() for v in value if str(v).strip()]
    stray = [r for r in obj["recommended"] if r not in obj["options"]]
    if stray:
        problems.append(f"recommended not in options: {stray}")
    return problems


def score(client, run):
    messages = [{"role": "user",
                 "content": USER_TEMPLATE.format(answer=run["answer_text"])}]
    response = client.messages.create(
        model=MODEL, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
        system=SYSTEM, messages=messages,
    )
    text = "".join(b.text for b in response.content if b.type == "text")
    usage = (response.usage.input_tokens, response.usage.output_tokens)
    obj, err = extract_json(text)
    if obj is None:
        return None, err, usage
    problems = normalise(obj)
    return (obj, problems), None, usage


def store(conn, run, obj, usage, force):
    derived = derive_position(obj["options"])
    model_position = obj.get("our_position")
    if isinstance(model_position, bool) or not isinstance(model_position, int):
        model_position = None

    if force:
        conn.execute("DELETE FROM answer_shape WHERE run_id = ?", (run["id"],))
    conn.execute(
        """INSERT INTO answer_shape (
               run_id, run_batch, prompt_id, prompt_version, intent, scored_at,
               model, answer_type, options, options_count, recommended,
               selection_criteria, our_position, our_position_model, caveats,
               raw_json, input_tokens, output_tokens
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            run["id"], run["run_batch"], run["prompt_id"], run["prompt_version"],
            run["intent"], datetime.now(timezone.utc).isoformat(), MODEL,
            obj["answer_type"], json.dumps(obj["options"]), len(obj["options"]),
            json.dumps(obj["recommended"]), json.dumps(obj["selection_criteria"]),
            derived, model_position, json.dumps(obj["caveats"]),
            json.dumps(obj), usage[0], usage[1],
        ),
    )
    conn.commit()  # per row, so a crash never loses completed scoring
    return derived, model_position


def report(conn, batch, do_all):
    sql = "SELECT * FROM answer_shape"
    params = []
    if not do_all and batch:
        sql += " WHERE run_batch = ?"
        params.append(batch)
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        print("\nnothing scored yet")
        return

    print(f"\n=== scored set: {len(rows)} runs ===")

    print("\nanswer_type distribution")
    types = Counter(r["answer_type"] or "(invalid)" for r in rows)
    for name, n in types.most_common():
        print(f"  {name:16} {n:4}  {n / len(rows) * 100:5.1f}%")

    print("\ntop 20 selection_criteria")
    criteria = Counter()
    for r in rows:
        for c in json.loads(r["selection_criteria"] or "[]"):
            criteria[c.strip().rstrip(".").lower()] += 1
    if criteria:
        for name, n in criteria.most_common(20):
            print(f"  {n:4}  {name}")
        print(f"  ({len(criteria)} distinct criteria across "
              f"{sum(criteria.values())} mentions)")
    else:
        print("  none recorded")

    print("\nmean options count per intent")
    by_intent = defaultdict(list)
    for r in rows:
        by_intent[r["intent"] or "(none)"].append(r["options_count"] or 0)
    for intent, counts in sorted(by_intent.items()):
        print(f"  {intent:16} n={len(counts):3}  mean={sum(counts) / len(counts):5.2f}"
              f"  max={max(counts)}")

    print("\nour_position where we appear")
    present = [r["our_position"] for r in rows if r["our_position"]]
    if not present:
        print(f"  never appears in options (0 of {len(rows)} scored runs)")
    else:
        for pos, n in sorted(Counter(present).items()):
            print(f"  position {pos:2}  {n:4} runs")
        print(f"  appears in {len(present)}/{len(rows)} runs "
              f"({len(present) / len(rows) * 100:.1f}%)")

    mismatches = sum(1 for r in rows
                     if r["our_position"] != r["our_position_model"])
    if mismatches:
        print(f"\nour_position: model and derived value disagreed on "
              f"{mismatches} rows; the derived value was stored")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", help="YYYY-MM-DD; defaults to the latest batch")
    parser.add_argument("--all", action="store_true", help="score every batch")
    parser.add_argument("--dry-run", action="store_true",
                        help="estimate cost and exit")
    parser.add_argument("--force", action="store_true",
                        help="re-score runs that already have a row")
    args = parser.parse_args()

    load_dotenv(override=True)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Put it in .env")

    conn = open_db()
    runs, skipped = select_runs(conn, args.batch, args.all, args.force)
    scope = "all batches" if args.all else (args.batch or "latest batch")

    print(f"scope: {scope}   to score: {len(runs)}   "
          f"already scored (skipped): {skipped}")
    if not runs:
        print("nothing to do. Use --force to re-score.")
        report(conn, args.batch, args.all)
        return

    client = anthropic.Anthropic()
    print()
    estimate(client, runs)
    if args.dry_run:
        print("\ndry run: no scoring calls made")
        return

    failures = []
    actual_in = actual_out = 0
    for i, run in enumerate(runs, 1):
        print(f"  [{i}/{len(runs)}] run {run['id']} {run['prompt_id']}",
              file=sys.stderr)
        try:
            result, err, usage = score(client, run)
        except Exception as exc:
            print(f"        ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
            failures.append((run["id"], f"{type(exc).__name__}: {exc}"))
            continue
        actual_in += usage[0]
        actual_out += usage[1]
        if result is None:
            print(f"        {err}", file=sys.stderr)
            failures.append((run["id"], err))
            continue
        obj, problems = result
        if problems:
            print(f"        schema warnings: {'; '.join(problems)}", file=sys.stderr)
        store(conn, run, obj, usage, args.force)

    cost = actual_in / 1e6 * PRICE_IN_PER_MTOK + actual_out / 1e6 * PRICE_OUT_PER_MTOK
    print(f"\nscored {len(runs) - len(failures)}/{len(runs)} | "
          f"tokens in={actual_in:,} out={actual_out:,} | ACTUAL SPEND ${cost:.2f}")
    if failures:
        print(f"\nFAILED ({len(failures)}):")
        for run_id, err in failures:
            print(f"  run {run_id}: {err}")

    report(conn, args.batch, args.all)
    conn.close()


if __name__ == "__main__":
    main()
