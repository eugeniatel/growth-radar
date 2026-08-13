#!/usr/bin/env python3
"""Interactive first-run setup for LLM Visibility.

Writes config/brand.yaml and .env, then proves both API keys actually work
before you spend anything on a sweep. A wrong key should fail here, in two
seconds and for free, not forty paid calls into a run.

Stdlib only, so this works before `pip install -r requirements.txt` has been
run. The key check is the one exception: it is skipped with a clear message if
the SDKs are not installed yet.

Idempotent. Refuses to overwrite an existing config/brand.yaml without --force.
"""

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config" / "brand.yaml"
ENV_PATH = ROOT / ".env"
ENV_EXAMPLE = ROOT / "env.example"
PROMPTS_PATH = ROOT / "prompts" / "priority_prompts.yaml"

DOMAIN_RE = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)(\.(?!-)[a-z0-9-]{1,63}(?<!-))+$")


# --- terminal helpers -------------------------------------------------------

def say(text=""):
    print(text)


def head(text):
    say()
    say(text)
    say("-" * len(text))


def ask(question, default=None, allow_empty=False):
    suffix = f" [{default}]" if default else ""
    while True:
        try:
            answer = input(f"  {question}{suffix}\n  > ").strip()
        except (EOFError, KeyboardInterrupt):
            say("\n\nsetup cancelled. Nothing was written.")
            sys.exit(1)
        if not answer and default is not None:
            return default
        if not answer and allow_empty:
            return ""
        if answer:
            return answer
        say("  (required)")


def ask_list(question, default=None):
    """Comma-separated input into a list. Empty means an empty list."""
    raw = ask(question, default=default, allow_empty=True)
    return [item.strip() for item in raw.split(",") if item.strip()]


def ask_yes_no(question, default=True):
    hint = "Y/n" if default else "y/N"
    answer = ask(f"{question} ({hint})", default="", allow_empty=True).lower()
    if not answer:
        return default
    return answer.startswith("y")


# --- derivations ------------------------------------------------------------

def normalise_domain(raw):
    """Strip anything that is not the hostname, so paste-a-URL still works."""
    value = raw.strip().lower()
    value = re.sub(r"^[a-z][a-z0-9+.-]*://", "", value)
    value = value.split("/")[0].split("?")[0].split("#")[0]
    value = value.removeprefix("www.")
    return value


def default_aliases(domain):
    """Turn acme-corp.com into ['Acme Corp', 'AcmeCorp', 'Acme-Corp'].

    A guess, offered as a default the user can overtype. Getting this list
    right matters: it is the only thing standing between `named` and `missing`.
    """
    stem = domain.split(".")[0]
    words = [w for w in re.split(r"[-_]+", stem) if w]
    spaced = " ".join(w.capitalize() for w in words)
    out = [spaced]
    if len(words) > 1:
        out.append("".join(w.capitalize() for w in words))
        out.append("-".join(w.capitalize() for w in words))
    return out


def yaml_list(items, indent):
    if not items:
        return " []"
    pad = " " * indent
    return "\n" + "\n".join(f"{pad}- {quote(item)}" for item in items)


def quote(value):
    """Quote only when YAML would otherwise misread the value."""
    if re.search(r"[:#\[\]{},&*?|<>=!%@`\"']", value) or value != value.strip():
        return '"' + value.replace('"', '\\"') + '"'
    return value


# --- writers ----------------------------------------------------------------

def write_config(answers):
    body = f"""# Written by setup.py. Safe to edit by hand afterwards.
# See config/brand.example.yaml for what every field means.

brand:
  domain: {quote(answers['domain'])}
  aliases:{yaml_list(answers['aliases'], 4)}
  lookalike_domains:{yaml_list(answers['lookalikes'], 4)}

site:
  sitemap_url: {quote(answers['sitemap_url'])}

prompts:
  # Bump whenever you edit any prompt text in prompts/priority_prompts.yaml.
  version: v1
"""

    if answers["competitors"]:
        body += "\n# {group: {name: [aliases]}}. Aliases match answer text or citation hosts.\ncompetitors:\n  direct:\n"
        for name in answers["competitors"]:
            body += f"    {quote(name)}: [{quote(name)}]\n"
        body += (
            "  # Add citation hostnames to each list as you learn which ones\n"
            "  # models actually cite, e.g. Globex: [Globex, globex.com]\n"
        )

    body += """
retrievability:
  # A prior from development, not a benchmark. Run
  # `python routines/13_retrievability_report.py --calibrate` against your own
  # corpus and replace these with numbers from your own distribution.
  weak_floor: 0.35
  strong_floor: 0.55
"""

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(body, encoding="utf-8")


def ensure_env():
    """Create .env from the template if it is missing. Never overwrite it."""
    if ENV_PATH.exists():
        return "kept"
    if ENV_EXAMPLE.exists():
        ENV_PATH.write_text(ENV_EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        ENV_PATH.write_text(
            "ANTHROPIC_API_KEY=\nOPENAI_API_KEY=\n"
            "VISIBILITY_SHEET_WEBHOOK_URL=\n",
            encoding="utf-8",
        )
    return "created"


# --- key checks -------------------------------------------------------------

def load_env_file():
    """Minimal .env reader, so this stays stdlib-only."""
    if not ENV_PATH.exists():
        return {}
    values = {}
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def check_anthropic(key):
    import anthropic

    client = anthropic.Anthropic(api_key=key)
    client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1,
        messages=[{"role": "user", "content": "hi"}],
    )


def check_openai(key):
    from openai import OpenAI

    OpenAI(api_key=key).models.list()


def check_keys():
    """One cheap authenticated call per provider. Returns True if all pass."""
    env = {**load_env_file(), **{k: v for k, v in os.environ.items() if v}}
    checks = [
        ("ANTHROPIC_API_KEY", check_anthropic,
         "the sweep (--provider anthropic) and 04_score_answers.py"),
        ("OPENAI_API_KEY", check_openai,
         "the sweep (--provider openai) and the whole retrievability index"),
    ]

    all_ok = True
    for name, check, used_for in checks:
        key = env.get(name, "")
        if not key:
            say(f"  {name:22} not set        needed for {used_for}")
            all_ok = False
            continue
        try:
            check(key)
            say(f"  {name:22} ok")
        except ImportError:
            say(f"  {name:22} set, unverified (run pip install -r requirements.txt)")
        except Exception as exc:
            reason = type(exc).__name__
            if "authentication" in reason.lower() or "401" in str(exc):
                reason = "rejected by the provider"
            say(f"  {name:22} FAILED         {reason}")
            all_ok = False
    return all_ok


# --- main -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="First-run setup for LLM Visibility.")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing config/brand.yaml")
    args = parser.parse_args()

    say()
    say("LLM Visibility setup")
    say("Measures whether AI assistants surface your brand, and diagnoses why not.")

    if CONFIG_PATH.exists() and not args.force:
        say()
        say(f"  {CONFIG_PATH.relative_to(ROOT)} already exists.")
        say("  Edit it directly, or re-run with --force to start over.")
        return 0

    head("1. What are we measuring?")
    domain = normalise_domain(ask("What domain are you measuring?"))
    if not DOMAIN_RE.match(domain):
        say(f"\n  {domain!r} does not look like a hostname. Expected acme.com.")
        return 1

    guessed = default_aliases(domain)
    say()
    say("  How might a model write your name in prose? Comma-separated.")
    say("  This is the difference between recording `named` and `missing`,")
    say("  so include every form people genuinely use.")
    aliases = ask_list("Brand aliases", default=", ".join(guessed))
    if not aliases:
        say("\n  At least one alias is required.")
        return 1

    say()
    say("  Domains that get mistaken for yours: the .com when you own the .io,")
    say("  a domain you migrated off, a similarly-named company. Blank to skip.")
    lookalikes = ask_list("Look-alike domains")

    head("2. Your site")
    say("  Used to crawl your own pages and test whether they answer the")
    say("  prompts. Blank to skip; the sweep still works without it.")
    sitemap = ask("Sitemap URL", default=f"https://{domain}/sitemap.xml",
                  allow_empty=True)

    head("3. Competitors (optional)")
    say("  Who shows up when you do not. Comma-separated names, blank to skip.")
    competitors = ask_list("Competitors")

    head("4. API keys")
    state = ensure_env()
    say(f"  .env {state}.")
    if state == "created":
        say("  Add your keys to .env now, then press enter to check them.")
        ask("(enter to continue)", default="", allow_empty=True)
    keys_ok = check_keys()

    write_config({
        "domain": domain,
        "aliases": aliases,
        "lookalikes": lookalikes,
        "sitemap_url": sitemap or f"https://{domain}/sitemap.xml",
        "competitors": competitors,
    })

    head("Done")
    say(f"  Wrote {CONFIG_PATH.relative_to(ROOT)}")
    if not keys_ok:
        say()
        say("  One or more keys are missing or invalid. Fix .env, then re-check")
        say("  with: python setup.py --force")
    say()
    say("  Next, and this is the part that decides whether any of this is")
    say("  worth measuring:")
    say()
    say(f"    1. Fill in {PROMPTS_PATH.relative_to(ROOT)}")
    say("       15 questions your audience would actually type into an")
    say("       assistant. Not questions about you. Questions you want to be")
    say("       the answer to.")
    say()
    say("    2. python routines/01_sweep.py --dry-run")
    say("       Prints the cost. Spends nothing.")
    say()
    say("    3. python routines/01_sweep.py --tier A --n 3")
    say()
    return 0


if __name__ == "__main__":
    sys.exit(main())
