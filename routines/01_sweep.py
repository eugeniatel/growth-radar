#!/usr/bin/env python3
"""LLM visibility harness: does your brand show up in AI answers?

For each prompt in prompts/priority_prompts.yaml, ask a provider the question
with web search enabled, N times, and record whether your domain shows up.
Every run is written to data/visibility.db.

The brand under measurement is defined entirely by config/brand.yaml. Nothing
in this file names a company.

Two providers are supported, Anthropic and OpenAI. They differ only in how the
call is made: a provider returns answer text, citations, a search count and
token counts, and everything after that point (ladder classification,
misattribution, competitors, unique sources) is shared code that runs
identically regardless of which provider produced the answer.

Temperature stays at 1.0 on purpose where the provider accepts it. The variance
across runs is the measurement, not noise to be suppressed.
"""

import argparse
import importlib.util
import json
import os
import re
import sqlite3
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import anthropic
import yaml
from dotenv import load_dotenv
from openai import OpenAI

from _config import config

# --- config -----------------------------------------------------------------

BRAND_DOMAIN = config("brand.domain")
MISATTRIBUTION_DOMAINS = config("brand.lookalike_domains", [])
BRAND_ALIASES = config("brand.aliases")
# {group: {competitor name: [aliases]}}. An alias matches if it appears in the
# answer text OR matches a citation hostname, so brand names and bare domains
# can sit side by side in the same list.
COMPETITOR_ALIASES = config("competitors", {})

ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
ANTHROPIC_WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search"}

# OpenAI's web_search tool carries no dated version, unlike Anthropic's
# web_search_20250305. The OpenAI side of the instrument is therefore pinned at
# the model only, and the tool can change under us without the pin noticing.
OPENAI_MODEL = "gpt-5-mini-2025-08-07"
OPENAI_WEB_SEARCH_TOOL = {"type": "web_search"}

# Bump whenever any prompt text in priority_prompts.yaml changes. Comparisons
# across versions must filter on this column, or they mix different questions.
# Read from config so that editing your prompt set does not mean editing code.
PROMPT_VERSION = config("prompts.version", "v1")

TEMPERATURE = 1.0
MAX_TOKENS = 1024
# gpt-5-mini is a reasoning model and reasoning tokens are drawn from the same
# output budget as the answer. At 1024 a long reasoning pass can consume the
# whole allowance and return an empty answer, which would score as `missing` and
# silently corrupt the measurement. max_output_tokens is a ceiling, not a spend
# commitment, so it is set well clear of that rather than kept at parity.
OPENAI_MAX_TOKENS = 4096

# These three drive --dry-run only. They are deliberately set above what a
# typical run consumes, because the failure mode that matters is quoting
# someone a number lower than their bill. Measured means on one 45-run sweep
# were 1.38 searches and about 12,000 input tokens per call; the search figure
# is left at 3 as a ceiling rather than tuned down to one brand's observation.
# Compare --dry-run against your own first real invoice and adjust locally.
SEARCHES_PER_CALL_ESTIMATE = 3
INPUT_TOKENS_PER_CALL_ESTIMATE = 12_000
OUTPUT_TOKENS_PER_CALL_ESTIMATE = 512

MAX_PAUSE_TURN_RESUMES = 5

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_PATH = ROOT / "prompts" / "priority_prompts.yaml"
DB_PATH = ROOT / "data" / "visibility.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_batch     TEXT NOT NULL,
    ts            TEXT NOT NULL,
    prompt_id     TEXT NOT NULL,
    prompt_text   TEXT NOT NULL,
    tier          TEXT,
    intent        TEXT,
    provider      TEXT NOT NULL,
    model         TEXT NOT NULL,
    iteration     INTEGER NOT NULL,
    ladder        TEXT NOT NULL,
    misattributed INTEGER NOT NULL,
    answer_text   TEXT,
    citations     TEXT,
    competitors   TEXT,
    searches      INTEGER,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    unique_sources  INTEGER,
    prompt_version  TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_prompt_batch ON runs (prompt_id, run_batch);
"""

# Columns added after the first runs shipped. Applied to pre-existing tables so
# an older data/visibility.db keeps working instead of failing on INSERT.
MIGRATIONS = [
    ("unique_sources", "ALTER TABLE runs ADD COLUMN unique_sources INTEGER"),
    ("prompt_version", "ALTER TABLE runs ADD COLUMN prompt_version TEXT"),
]


# --- helpers ----------------------------------------------------------------


def field(obj, name, default=None):
    """Read a field off an SDK object or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def host_matches(url, domain):
    """True if url's host is domain or a subdomain of it."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    domain = domain.lower()
    return host == domain or host.endswith("." + domain)


def load_prompts(tier):
    if not PROMPTS_PATH.exists():
        sys.exit(f"prompts file not found: {PROMPTS_PATH}")
    data = yaml.safe_load(PROMPTS_PATH.read_text()) or {}
    prompts = data.get("prompts") or []
    selected, empty = [], []
    for p in prompts:
        text = p.get("text") or p.get("prompt")
        if not text:
            empty.append(p.get("id"))
            continue
        if str(p.get("tier", "A")) != str(tier):
            continue
        selected.append(
            {
                "id": p.get("id") or text[:40],
                "text": text,
                "tier": p.get("tier", "A"),
                "intent": p.get("intent"),
            }
        )

    # A half-filled prompt set is a real problem and gets named slot by slot:
    # a sweep silently running 9 of 15 prompts is a corrupted comparison. An
    # entirely empty one is just the shipped template, and listing all fifteen
    # ids buries the message that actually helps. The caller handles that case.
    if empty and selected:
        print(f"skipping {len(empty)} prompt(s) with no text: "
              f"{', '.join(str(e) for e in empty)}", file=sys.stderr)
    return selected


def open_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    existing = {r[1] for r in conn.execute("PRAGMA table_info(runs)")}
    for column, statement in MIGRATIONS:
        if column not in existing:
            conn.execute(statement)
    conn.commit()
    return conn


def count_unique_sources(citations):
    """Distinct hostnames across a citation list. The list itself stays raw."""
    return len(citation_hosts(citations))


# --- shared classification --------------------------------------------------
# Everything below runs on a provider's returned dict and never branches on
# which provider produced it. This is the whole point of the provider split:
# the measurement logic exists once.


def classify(answer_text, citations):
    """Presence ladder, in priority order: cited > named > missing."""
    cited = any(host_matches(u, BRAND_DOMAIN) for u in citations)
    if cited:
        ladder = "cited"
    elif any(alias.lower() in answer_text.lower() for alias in BRAND_ALIASES):
        ladder = "named"
    else:
        ladder = "missing"

    misattributed = any(
        host_matches(u, d) for u in citations for d in MISATTRIBUTION_DOMAINS
    )
    return ladder, misattributed


def citation_hosts(citations):
    """Distinct lowercased hostnames from a citation list."""
    hosts = set()
    for url in citations:
        try:
            host = (urlparse(url).hostname or "").lower()
        except ValueError:
            continue
        if host:
            hosts.add(host)
    return hosts


def find_competitors(answer_text, citations):
    """Competitor hits grouped by label: {group: [names]}.

    An alias matches on answer text (substring, case-insensitive) or on a
    citation hostname (exact or subdomain). Domain aliases would never match
    prose, so both surfaces have to be checked.
    """
    text = answer_text.lower()
    hosts = citation_hosts(citations)

    def matches(alias):
        a = alias.lower()
        # Word-boundary match on prose so a short alias like "Kado" cannot fire
        # inside "Kadoma". Hostname matching stays exact-or-subdomain.
        if re.search(rf"\b{re.escape(a)}\b", text):
            return True
        return any(h == a or h.endswith("." + a) for h in hosts)

    hits = {}
    for group, members in COMPETITOR_ALIASES.items():
        found = sorted(n for n, aliases in members.items() if any(map(matches, aliases)))
        if found:
            hits[group] = found
    return hits


# --- providers --------------------------------------------------------------
# A provider owns one thing: turning a prompt string into a measured result. It
# returns exactly:
#
#     {answer_text: str, citations: list[str], searches: int,
#      input_tokens: int, output_tokens: int}
#
# `citations` is the raw ordered url list including duplicates, because the
# repeat count is itself signal (see spec section 5). No provider may add keys,
# and no provider-specific value ever reaches the runs table beyond the
# `provider` and `model` columns.


class Provider:
    """Base contract. Subclasses implement ask() and set the class attributes."""

    name = None            # -> runs.provider
    model = None           # -> runs.model
    env_key = None         # required credential, checked before any call
    cost_per_search = 0.0  # USD per web search, for --dry-run
    cost_per_input_token = 0.0
    cost_per_output_token = 0.0

    def ask(self, prompt_text):
        raise NotImplementedError

    @classmethod
    def check_credentials(cls):
        if not os.environ.get(cls.env_key):
            sys.exit(f"{cls.env_key} is not set. Put it in .env")


class AnthropicProvider(Provider):
    """Unchanged behaviour from the single-provider harness.

    Model and tool version are exactly as they were. Do not retune either
    without treating it as a new instrument (spec section 4).
    """

    name = "anthropic"
    model = ANTHROPIC_MODEL
    env_key = "ANTHROPIC_API_KEY"
    cost_per_search = 0.01          # $10 / 1k searches
    cost_per_input_token = 1.00 / 1_000_000
    cost_per_output_token = 5.00 / 1_000_000

    def __init__(self):
        self.client = anthropic.Anthropic()

    @staticmethod
    def parse(blocks):
        """Pull answer text, citation urls, and search count out of blocks."""
        text_parts = []
        citations = []
        searches = 0

        for block in blocks:
            btype = field(block, "type")

            if btype == "text":
                text_parts.append(field(block, "text") or "")
                for cite in field(block, "citations") or []:
                    url = field(cite, "url")
                    if url:
                        citations.append(url)

            elif btype == "server_tool_use":
                if field(block, "name") == "web_search":
                    searches += 1

        return "".join(text_parts), citations, searches

    def ask(self, prompt_text):
        """One measured call. Resumes on pause_turn so a paused search isn't lost."""
        messages = [{"role": "user", "content": prompt_text}]
        blocks = []
        searches = 0
        input_tokens = 0
        output_tokens = 0

        for _ in range(MAX_PAUSE_TURN_RESUMES + 1):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                tools=[ANTHROPIC_WEB_SEARCH_TOOL],
                messages=messages,
            )
            blocks.extend(response.content)
            _, _, turn_searches = self.parse(response.content)
            searches += turn_searches
            input_tokens += response.usage.input_tokens
            output_tokens += response.usage.output_tokens

            if response.stop_reason != "pause_turn":
                break
            messages = messages + [{"role": "assistant", "content": response.content}]

        answer_text, citations, _ = self.parse(blocks)
        return {
            "answer_text": answer_text,
            "citations": citations,
            "searches": searches,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }


class OpenAIProvider(Provider):
    """Responses API with the built-in web_search tool.

    gpt-5-mini is the smallest OpenAI model that both supports web search and
    publishes a dated snapshot to pin to. gpt-5.6-luna is cheaper but ships no
    dated snapshot, so it cannot be held constant across a longitudinal study.

    It is a reasoning model, so reasoning tokens bill as output tokens. The
    output_tokens column is therefore comparable within this provider but not
    against Anthropic's.

    No temperature is sent, and that is deliberate. Probed 2026-08-05: the API
    rejects temperature=0.5 with "Unsupported parameter: 'temperature' is not
    supported with this model", and accepts 1.0 only because it happens to equal
    the default. Passing it would imply we control sampling here when we do not,
    and would start failing if the default ever moved. Default sampling is
    already stochastic, so the run-to-run variance the sweep measures survives.

    There is no pause_turn equivalent: the Responses API completes the search
    loop server-side and returns once.
    """

    name = "openai"
    model = OPENAI_MODEL
    env_key = "OPENAI_API_KEY"
    cost_per_search = 0.01          # $10 / 1k calls, the reasoning-model rate
    cost_per_input_token = 0.25 / 1_000_000
    cost_per_output_token = 2.00 / 1_000_000

    def __init__(self):
        self.client = OpenAI()

    @staticmethod
    def parse(output):
        """Pull answer text, citation urls, and search count out of output items."""
        text_parts = []
        citations = []
        searches = 0

        for item in output or []:
            itype = field(item, "type")

            if itype == "web_search_call":
                searches += 1

            elif itype == "message":
                for content in field(item, "content") or []:
                    if field(content, "type") != "output_text":
                        continue
                    text_parts.append(field(content, "text") or "")
                    for ann in field(content, "annotations") or []:
                        if field(ann, "type") == "url_citation":
                            url = field(ann, "url")
                            if url:
                                citations.append(url)

        return "".join(text_parts), citations, searches

    def ask(self, prompt_text):
        response = self.client.responses.create(
            model=self.model,
            input=prompt_text,
            tools=[OPENAI_WEB_SEARCH_TOOL],
            max_output_tokens=OPENAI_MAX_TOKENS,
        )

        answer_text, citations, searches = self.parse(response.output)

        # A truncated response yields an empty or partial answer, which would
        # score as `missing` and look like a real result. Surface it instead.
        if field(response, "status") == "incomplete":
            reason = field(field(response, "incomplete_details"), "reason")
            print(f"    WARNING: response incomplete ({reason})", file=sys.stderr)

        usage = field(response, "usage")
        return {
            "answer_text": answer_text,
            "citations": citations,
            "searches": searches,
            "input_tokens": field(usage, "input_tokens", 0) or 0,
            "output_tokens": field(usage, "output_tokens", 0) or 0,
        }


PROVIDERS = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
}


def selected_providers(choice):
    return list(PROVIDERS) if choice == "both" else [choice]


# --- sweep ------------------------------------------------------------------


def record(conn, row):
    conn.execute(
        """
        INSERT INTO runs (
            run_batch, ts, prompt_id, prompt_text, tier, intent, provider, model,
            iteration, ladder, misattributed, answer_text, citations, competitors,
            searches, input_tokens, output_tokens, unique_sources, prompt_version
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            row["run_batch"],
            row["ts"],
            row["prompt_id"],
            row["prompt_text"],
            row["tier"],
            row["intent"],
            row["provider"],
            row["model"],
            row["iteration"],
            row["ladder"],
            int(row["misattributed"]),
            row["answer_text"],
            json.dumps(row["citations"]),
            json.dumps(row["competitors"]),
            row["searches"],
            row["input_tokens"],
            row["output_tokens"],
            count_unique_sources(row["citations"]),
            PROMPT_VERSION,
        ),
    )
    conn.commit()  # commit per row so a crash never loses completed work


def run_sweep(prompts, n, provider_names):
    # override=True: .env is this project's source of truth. Without it a stale
    # API key exported in the shell silently wins and every call 401s.
    load_dotenv(override=True)
    for pname in provider_names:
        PROVIDERS[pname].check_credentials()

    providers = [PROVIDERS[pname]() for pname in provider_names]
    conn = open_db()
    run_batch = date.today().isoformat()

    # Prompt outer, provider inner: both providers see the same prompt within a
    # short window, so a moving search index affects them as equally as it can.
    for prompt in prompts:
        for provider in providers:
            for i in range(1, n + 1):
                try:
                    result = provider.ask(prompt["text"])
                except Exception as exc:  # keep the sweep going
                    print(
                        f"{prompt['id']} [{provider.name}] iter {i}: "
                        f"ERROR {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    continue

                ladder, misattributed = classify(
                    result["answer_text"], result["citations"])
                competitors = find_competitors(
                    result["answer_text"], result["citations"])

                record(
                    conn,
                    {
                        "run_batch": run_batch,
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "prompt_id": prompt["id"],
                        "prompt_text": prompt["text"],
                        "tier": prompt["tier"],
                        "intent": prompt["intent"],
                        "provider": provider.name,
                        "model": provider.model,
                        "iteration": i,
                        "ladder": ladder,
                        "misattributed": misattributed,
                        "competitors": competitors,
                        **result,
                    },
                )

                flag = " misattributed" if misattributed else ""
                print(
                    f"{prompt['id']}  [{provider.name}]  iter {i}  {ladder}  "
                    f"searches={result['searches']}{flag}"
                )

    conn.close()
    export_to_sheet(run_batch)


def export_to_sheet(run_batch):
    """Push this batch to the Google Sheet.

    A failed export is never a failed sweep: the rows are already committed to
    sqlite, so recovery is `python routines/03_export_sheet.py --batch <date>`.
    """
    try:
        spec = importlib.util.spec_from_file_location(
            "export_sheet", Path(__file__).with_name("03_export_sheet.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.export_batch(run_batch)
    except Exception as exc:
        print(
            f"\nsheet export failed ({type(exc).__name__}: {exc})\n"
            f"  The sweep itself succeeded and the data is in "
            f"data/visibility.db.\n"
            f"  Re-export with: python routines/03_export_sheet.py "
            f"--batch {run_batch}",
            file=sys.stderr,
        )


def dry_run(prompts, n, provider_names):
    """Estimate per provider, because token rates and search fees differ."""
    calls_each = len(prompts) * n
    searches_each = calls_each * SEARCHES_PER_CALL_ESTIMATE

    print(f"prompts:            {len(prompts)}")
    print(f"iterations each:    {n}")
    print(f"providers:          {', '.join(provider_names)}")
    print(f"api calls/provider: {calls_each}")
    print(f"est searches/provider: {searches_each} "
          f"(assuming {SEARCHES_PER_CALL_ESTIMATE}/call)")
    print()

    total = 0.0
    for pname in provider_names:
        p = PROVIDERS[pname]
        search_cost = searches_each * p.cost_per_search
        input_cost = calls_each * INPUT_TOKENS_PER_CALL_ESTIMATE * p.cost_per_input_token
        output_cost = (calls_each * OUTPUT_TOKENS_PER_CALL_ESTIMATE
                       * p.cost_per_output_token)
        subtotal = search_cost + input_cost + output_cost
        total += subtotal

        print(f"{pname}  ({p.model})")
        print(f"    search:  ${search_cost:6.2f}  "
              f"({searches_each} x ${p.cost_per_search:.3f})")
        print(f"    input:   ${input_cost:6.2f}  "
              f"({calls_each * INPUT_TOKENS_PER_CALL_ESTIMATE:,} tok @ "
              f"${p.cost_per_input_token * 1_000_000:.2f}/M)")
        print(f"    output:  ${output_cost:6.2f}  "
              f"({calls_each * OUTPUT_TOKENS_PER_CALL_ESTIMATE:,} tok @ "
              f"${p.cost_per_output_token * 1_000_000:.2f}/M)")
        print(f"    subtotal ${subtotal:6.2f}")
        print()

    print(f"estimated total:    ${total:.2f}")
    print()
    print("Token and search estimates are deliberate over-estimates taken from "
          "one Anthropic sweep during development (12,000 in / 512 out per "
          "call, 3 searches). Compare against your own first invoice.")
    print("OpenAI output will run higher: gpt-5-mini bills reasoning tokens as "
          "output. Search-content tokens are billed at model rates on both "
          "providers and are already inside the input estimate.")
    print("dry run: no API calls made")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", default="A", help="which tier to run (default: A)")
    parser.add_argument("--n", type=int, default=10, help="iterations per prompt")
    parser.add_argument("--provider", default="both",
                        choices=["anthropic", "openai", "both"],
                        help="which provider(s) to sweep (default: both)")
    parser.add_argument("--dry-run", action="store_true", help="estimate only")
    args = parser.parse_args()

    prompts = load_prompts(args.tier)
    if not prompts:
        # The overwhelmingly likely cause on a first run is the shipped
        # template, whose 15 slots are all empty on purpose. Say so, rather
        # than reporting a tier mismatch nobody has configured yet.
        sys.exit(
            f"\nno usable prompts at tier {args.tier} in "
            f"{PROMPTS_PATH.relative_to(ROOT)}\n\n"
            f"  If you have not filled it in yet, that file is the whole point:\n"
            f"  15 questions your audience would actually ask an assistant.\n"
            f"  The comments in it explain what each intent is for.\n"
        )

    provider_names = selected_providers(args.provider)

    if args.dry_run:
        dry_run(prompts, args.n, provider_names)
        return

    run_sweep(prompts, args.n, provider_names)


if __name__ == "__main__":
    main()
