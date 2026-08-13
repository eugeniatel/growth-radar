"""Load config/brand.yaml once and hand out values by dotted key.

This is the only importable module in routines/. Everything else is prefixed
with a stage number, which is not a legal identifier, so the stages reach each
other through importlib instead.

The point of routing every brand-specific value through one file is that the
instrument stays comparable. A run is only meaningful against other runs that
measured the same brand with the same prompts, so the values that define "the
same brand" belong in one versionable place rather than scattered across eight
scripts as edited constants.
"""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "brand.yaml"
EXAMPLE_PATH = ROOT / "config" / "brand.example.yaml"

_MISSING = object()
_cache = None


def _die(message):
    """Config errors are not exceptions to be caught, they are dead ends."""
    print(f"\nconfig error: {message}\n", file=sys.stderr)
    sys.exit(1)


def _load():
    global _cache
    if _cache is not None:
        return _cache

    if not CONFIG_PATH.exists():
        _die(
            f"{CONFIG_PATH.relative_to(ROOT)} does not exist.\n"
            "  Run `python setup.py` to create it, or copy "
            f"{EXAMPLE_PATH.relative_to(ROOT)} and edit it by hand."
        )

    try:
        data = yaml.safe_load(CONFIG_PATH.read_text())
    except yaml.YAMLError as exc:
        _die(f"{CONFIG_PATH.relative_to(ROOT)} is not valid YAML.\n  {exc}")

    if not isinstance(data, dict):
        _die(f"{CONFIG_PATH.relative_to(ROOT)} must be a YAML mapping.")

    _validate(data)
    _cache = data
    return _cache


def _validate(data):
    domain = (data.get("brand") or {}).get("domain")
    if not domain:
        _die("brand.domain is required. It is the domain you are measuring.")
    if "://" in domain or "/" in domain:
        _die(
            f"brand.domain must be a bare hostname, not a URL. "
            f"Got {domain!r}, want something like 'acme.com'."
        )

    aliases = (data.get("brand") or {}).get("aliases")
    if not aliases:
        _die(
            "brand.aliases is required and must list at least one name.\n"
            "  Without it the sweep can never record `named`, only `cited` or "
            "`missing`, because there is nothing to match in the answer text."
        )

    weak = (data.get("retrievability") or {}).get("weak_floor")
    strong = (data.get("retrievability") or {}).get("strong_floor")
    if weak is not None and strong is not None and weak >= strong:
        _die(
            f"retrievability.weak_floor ({weak}) must be below "
            f"strong_floor ({strong}), or the MODERATE band is empty."
        )


def config(dotted_key, default=_MISSING):
    """Fetch a value by dotted path, e.g. config("brand.domain")."""
    node = _load()
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is _MISSING:
                _die(f"{dotted_key} is missing from {CONFIG_PATH.relative_to(ROOT)}.")
            return default
        node = node[part]
    return node
