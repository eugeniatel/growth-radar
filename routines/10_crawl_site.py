#!/usr/bin/env python3
"""Crawl your own site from its sitemap into markdown, one file per page.

sitemap.xml -> every URL -> content/site/{slug}.md, with a YAML header carrying
url, title and fetched_at. The sitemap comes from site.sitemap_url in
config/brand.yaml.

Crawl your own site, not anyone else's. Competitor crawling is deliberately not
supported: an in-house competitor corpus measures your own crawl choices as
much as it measures the world, and the `runs` table in data/visibility.db
already records what models actually cited, which is better evidence for the
same question. If you want a comparison corpus anyway, add it as a separate
namespace rather than as a second crawl target.

Politeness: robots.txt is honoured, and every request goes through a single
1 request/second throttle.
"""

import argparse
import re
import sys
import time
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup, NavigableString

from _config import config

SITEMAP_URL = config("site.sitemap_url")

REQUEST_DELAY = 1.0  # seconds between any two requests
TIMEOUT = 20
USER_AGENT = ("llm-visibility/1.0 (local research crawler; "
              "+https://github.com/eugeniatel/llm-visibility)")

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "content" / "site"

# Structural chrome that carries no page-specific meaning.
#
# <header> is deliberately NOT in this list. It is site chrome on some sites and
# the hero section carrying the page's main claim on others. On one site tested
# during development it was the latter, and stripping it took a real page from
# 78 words to 0. Site-level navigation is removed by <nav> anyway, which is the
# tag that actually means navigation, so dropping <header> too costs real copy
# on those sites and buys nothing on the rest.
STRIP_TAGS = ["script", "style", "nav", "footer", "aside",
              "noscript", "svg", "form", "iframe", "template"]

# A <main> or <article> is only trusted as the content container when it holds
# at least this share of the page's words. Teaser cards are commonly marked up
# as <article>: one homepage tested during development had a 6-word <article>
# teaser sitting alongside 585 words of body copy, so picking the first
# <article> unconditionally discarded 98% of the page.
CONTAINER_MIN_SHARE = 0.5
SKIP_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp",
                 ".zip", ".mp4", ".mp3", ".css", ".js", ".xml", ".json")

# A page yielding fewer words than this is reported as suspicious. It usually
# means the page renders client-side and we fetched an empty shell, which is a
# corpus problem masquerading as a thin page.
THIN_PAGE_WORDS = 50

_last_request = 0.0
_robots_cache = {}


def throttle():
    global _last_request
    wait = REQUEST_DELAY - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()


def robots_allows(url):
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in _robots_cache:
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(urljoin(origin, "/robots.txt"))
        try:
            throttle()
            parser.read()
        except Exception as exc:
            # A missing or unreadable robots.txt is treated as permissive,
            # which is the documented default behaviour.
            print(f"    robots.txt unreadable for {origin} ({exc}); assuming allowed",
                  file=sys.stderr)
            parser = None
        _robots_cache[origin] = parser
    parser = _robots_cache[origin]
    return True if parser is None else parser.can_fetch(USER_AGENT, url)


def fetch(url):
    """Return (text, content_type, error). Accepts HTML and plain text.

    Plain text is accepted on purpose: llms.txt is served as text/plain and is
    one of the richest pages in this corpus, so an HTML-only filter would drop
    it silently.
    """
    if not robots_allows(url):
        return None, None, "blocked by robots.txt"
    throttle()
    try:
        response = requests.get(url, timeout=TIMEOUT,
                                headers={"User-Agent": USER_AGENT})
    except requests.RequestException as exc:
        return None, None, f"{type(exc).__name__}: {exc}"
    if response.status_code != 200:
        return None, None, f"HTTP {response.status_code}"

    ctype = response.headers.get("content-type", "").split(";")[0].strip()
    # html for pages, text/* for llms.txt and friends, xml for the sitemap
    # itself (commonly served as application/xml, not text/xml).
    if not ("html" in ctype or ctype.startswith("text/") or "xml" in ctype):
        return None, ctype, f"unsupported content-type {ctype!r}"
    return response.text, ctype, None


def pick_container(soup):
    """The element holding the page's copy.

    Prefers <main> or <article>, but only when one of them actually holds most
    of the text. A small <article> sitting beside the real content is a teaser
    card, not the page, and trusting it silently throws the page away.
    """
    body = soup.body or soup
    total = len(body.get_text(" ").split())
    if not total:
        return body
    for name in ("main", "article"):
        el = soup.find(name)
        if el and len(el.get_text(" ").split()) >= CONTAINER_MIN_SHARE * total:
            return el
    return body


def extract_html(html):
    """HTML -> (title, markdown-ish body). Headings survive as # prefixes.

    Text is taken by walking the whole container once, not by collecting a
    whitelist of semantic tags. Whitelisting h1-h6/p/li reads well on
    hand-written HTML and fails badly on a component-rendered site, where copy
    sits in nested divs. On one site tested during development the homepage
    served 585 words and a tag whitelist recovered 7 of them. Expect that on
    any React, Vue or Svelte marketing site. A single traversal also avoids the
    duplication that naive nested-element collection produces, because each
    text node is visited exactly once.
    """
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""

    for tag in soup(STRIP_TAGS):
        tag.decompose()

    body = pick_container(soup)

    # Convert headings to markdown in place, so one traversal picks up both the
    # heading markers and the surrounding prose in document order.
    for level in range(1, 7):
        for el in body.find_all(f"h{level}"):
            text = " ".join(el.get_text(" ", strip=True).split())
            el.replace_with(NavigableString(f"\n\n{'#' * level} {text}\n"))

    lines, previous = [], None
    for raw in body.get_text("\n").splitlines():
        line = " ".join(raw.split())
        if not line or line == previous:
            continue
        lines.append(line)
        previous = line

    # Blank line before each heading, so chunking sees section boundaries.
    out = "\n".join(lines)
    return title, re.sub(r"\n(#{1,6} )", r"\n\n\1", out).strip()


def extract_text(raw, url):
    """Plain text passes through. A leading markdown H1 becomes the title."""
    text = raw.strip()
    title = ""
    for line in text.splitlines():
        if line.strip().startswith("# "):
            title = line.strip()[2:].strip()
            break
    return title or Path(urlparse(url).path).name or "", text


def slugify(url):
    path = urlparse(url).path.strip("/")
    slug = re.sub(r"[^a-z0-9]+", "-", path.lower()).strip("-") or "index"
    return slug[:80]


def write_doc(name, url, title, text):
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    escaped = title.replace('"', "'")
    front = (
        "---\n"
        f'url: "{url}"\n'
        f'title: "{escaped}"\n'
        f'fetched_at: "{datetime.now(timezone.utc).isoformat()}"\n'
        "---\n\n"
    )
    path = SITE_DIR / f"{name}.md"
    path.write_text(front + text + "\n", encoding="utf-8")
    return path


def sitemap_urls(url, depth=0):
    """Return every <loc>, recursing once into a <sitemapindex>."""
    xml, _, err = fetch(url)
    if xml is None:
        print(f"  sitemap fetch failed ({err}): {url}", file=sys.stderr)
        return []
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        print(f"  sitemap parse failed: {exc}", file=sys.stderr)
        return []

    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    if root.tag.endswith("sitemapindex") and depth < 2:
        nested = [loc.text.strip() for loc in root.findall(".//sm:loc", ns) if loc.text]
        urls = []
        for child in nested:
            urls.extend(sitemap_urls(child, depth + 1))
        return urls
    return [loc.text.strip() for loc in root.findall(".//sm:loc", ns) if loc.text]


def crawl():
    print(f"reading sitemap {SITEMAP_URL}", file=sys.stderr)
    urls = sitemap_urls(SITEMAP_URL)
    seen, ordered = set(), []
    for u in urls:
        u = urldefrag(u)[0]
        # .xml is in SKIP_SUFFIXES for linked assets, but llms.txt and friends
        # are wanted, so only strip the binary/asset suffixes here.
        if u not in seen and not u.lower().endswith(SKIP_SUFFIXES):
            seen.add(u)
            ordered.append(u)
    if not ordered:
        sys.exit("sitemap yielded no usable URLs; nothing to crawl")
    print(f"  {len(ordered)} unique URLs in sitemap\n", file=sys.stderr)

    written, failed = [], []
    for i, url in enumerate(ordered, 1):
        print(f"  [{i}/{len(ordered)}] {url}", file=sys.stderr)
        raw, ctype, err = fetch(url)
        if raw is None:
            failed.append((url, err))
            continue

        if "html" in (ctype or ""):
            title, text = extract_html(raw)
        else:
            title, text = extract_text(raw, url)

        if not text.strip():
            failed.append((url, "no body text after stripping chrome"))
            continue

        path = write_doc(slugify(url), url, title, text)
        written.append({
            "url": url, "title": title, "path": path,
            "words": len(text.split()), "content_type": ctype,
        })
    return written, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    written, failed = crawl()

    if not written:
        sys.exit("\nno pages written; the corpus is empty and nothing "
                 "downstream can run")

    width = max(len(w["url"]) for w in written)
    print(f"\n{'url':{width}}  {'words':>6}  {'type':<10} file")
    print("-" * (width + 40))
    for w in sorted(written, key=lambda w: -w["words"]):
        flag = "  <- THIN" if w["words"] < THIN_PAGE_WORDS else ""
        print(f"{w['url']:{width}}  {w['words']:6,}  {w['content_type'] or '-':<10} "
              f"{w['path'].name}{flag}")
    print("-" * (width + 40))
    total = sum(w["words"] for w in written)
    print(f"{'TOTAL':{width}}  {total:6,}")
    print(f"\n{len(written)} pages -> {SITE_DIR.relative_to(ROOT)}/")

    thin = [w for w in written if w["words"] < THIN_PAGE_WORDS]
    if thin:
        print(f"\n{len(thin)} page(s) under {THIN_PAGE_WORDS} words. That usually "
              f"means the page renders client-side and this crawler received an "
              f"empty shell rather than that the page is genuinely short:",
              file=sys.stderr)
        for w in thin:
            print(f"  {w['url']}  ({w['words']} words)", file=sys.stderr)

    if failed:
        print(f"\nFAILED ({len(failed)}):", file=sys.stderr)
        for url, err in failed:
            print(f"  {url}\n      {err}", file=sys.stderr)


if __name__ == "__main__":
    main()
