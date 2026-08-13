# LLM Visibility

Measure whether AI assistants surface your brand when your buyers ask them
questions, and diagnose why not.

A growing share of discovery ends inside an assistant's answer instead of on a
results page. Someone asks "what tools help a small agency track billable
hours", gets a confident list of five, and acts on that list. If you are not in
it you were never considered, and no amount of downstream conversion work
recovers that. Ranking in a search index is no longer sufficient evidence of
being findable, because the assistant decides what to retrieve, what to cite,
and what to leave out.

This runs entirely on your machine. Nothing is deployed, nothing is hosted, and
no data leaves except the API calls you pay for.

## What it actually measures

Two questions, kept separate on purpose, because the remedies differ completely
and conflating them wastes effort on the wrong one.

Do we appear? For each of your 15 prompts, ask a model the question with web
search on, N times, and record where you landed on a three-rung ladder:

| Rung | Meaning |
|---|---|
| `cited` | The answer linked your domain. |
| `named` | The answer mentioned you in prose but linked someone else. |
| `missing` | You were not in the answer at all. |

Misattribution is recorded separately: a citation to a look-alike domain is a
different and more urgent problem than absence.

If not, why? Crawl your own site, chunk and embed it, then score your pages
against the same 15 prompts. A prompt the sweep recorded as `missing` that your
own corpus answers strongly is a retrieval or authority problem. One your
corpus answers weakly is a content gap, and you now know which page to write.

## Setup

    git clone https://github.com/eugeniatel/llm-visibility
    cd llm-visibility
    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    python setup.py

`setup.py` asks what you are measuring, writes `config/brand.yaml`, and makes
one cheap authenticated call per provider so a bad API key fails in two seconds
rather than forty paid calls into a sweep.

Then fill in `prompts/priority_prompts.yaml`. This is the part that decides
whether any of the rest is worth reading, and it is the one thing no tool can
do for you. The file ships as 15 commented slots grouped by intent, each with a
worked example and a rule. Budget twenty minutes on it.

You need an Anthropic key, an OpenAI key, or both. The retrievability index
needs the OpenAI key specifically, for embeddings.

## Running it

    # what it will cost, spends nothing
    python routines/01_sweep.py --dry-run

    # the measurement
    python routines/01_sweep.py --tier A --n 3
    python routines/02_report.py

    # optional: what the answers reward, not just whether you are in them
    python routines/04_score_answers.py

    # the diagnosis
    python routines/10_crawl_site.py
    python routines/11_build_index.py --confirm
    python routines/12_retrievability.py
    python routines/13_retrievability_report.py

Every run lands in `data/visibility.db`, stamped with a prompt version, so the
series is the point rather than any single number. `routines/03_export_sheet.py`
appends batch aggregates to a Google Sheet if you set a webhook URL; it is
optional and append-only by construction.

## Cost

A sweep is 15 prompts multiplied by your `--n` multiplied by your providers.
At `--n 3` on both providers that is 90 calls with web search, which has come
in around $2 to $4 depending on how much searching the models chose to do.
`--dry-run` prints an estimate before you spend anything, deliberately set
above typical consumption. Check it against your first real invoice.

Embedding a small site is a rounding error, well under a cent.

## Cadence

Fortnightly, and manually. There is no scheduler in this repo on purpose: a
cron job that silently spends money and writes rows is the wrong default for an
instrument whose configuration has to stay frozen to remain comparable. A human
deciding to run it is also a human confirming nothing about the setup drifted.

Keep a change log of what you shipped between sweeps, including the periods
where you shipped nothing. Movement during a quiet period is evidence about the
index or the competitive field rather than about you, and you can only conclude
that if the absence of change was written down.

### Automating it anyway

Manual is the default, not a prohibition. Once your prompt set is frozen and
you have two or three sweeps behind you, a scheduled run is reasonable and the
scripts need nothing added to support it.

The shape that works is a cheap weekly tripwire plus a manual heavier run. Put
`python routines/01_sweep.py --n 1` on cron, launchd, or whatever agent runner
you already have, pipe the result into a chat channel, and treat it as a smoke
alarm rather than a measurement. At `--n 1` it is one call per prompt per
provider and costs about a dollar.

Three alert conditions are worth wiring up, and they are all you need:

- Any non-brand prompt returns `cited` or `named`. Something moved. Follow up
  the same day with `--n 3` to confirm the signal and estimate a rate.
- A brand prompt returns anything other than `cited`. That is an indexing
  problem and it is urgent.
- The script errors. Send the full command, exit code, stderr and stdout to the
  channel. Silence on a failed run is worse than a noisy alert, because a cron
  job that quietly stopped working reads as "nothing changed" for weeks.

Two rules to keep the automation from corrupting the instrument. Run the
scheduled sweep at a fixed `--n` and never let it vary, because sample size is
part of the measurement. And never let an automated job edit prompts, bump
`prompts.version`, or change a model, since the whole point of the frozen
config is that a human made every change to it deliberately.

Log what the scheduled run did somewhere durable. A tripwire whose history
lives only in a chat scrollback cannot tell you when something started.

## The thing most first-timers get wrong

You will run the retrievability report on a small site, see everything come
back STRONG, and think you are in great shape.

You are not. On a corpus where every page produces a single chunk, each
embedding is an average of everything that page discusses, so the score cannot
separate "answers this question" from "is on the same topic". During
development a prompt asking how to sponsor matched an unrelated speaker
biography at 0.547 and was labelled STRONG, on a site with no sponsorship page
at all.

The fix is more distinct pages, not lower thresholds. Retuning until a
degenerate corpus produces a mixed-looking table hides the defect behind a
plausible report. And `--calibrate` exists so you set the floors from your own
distribution rather than trusting the shipped prior.

If every prompt comes back STRONG, the report is not discriminating and is
telling you nothing. Read `docs/retrievability.md` before you act on it.

## What this will not tell you

The thresholds in the retrievability report are a prior taken from one small
corpus, not a benchmark. Calibrate them on your own data before you quote a
verdict to anyone. `--calibrate` prints the distribution to do it from.

A single sweep is one observation at temperature 1.0. Run it three times before
you believe a number, and read the series rather than the point.

And the sweep measures your 15 prompts. Not your category, not your market, not
"AI visibility". Fifteen specific questions you chose. Every claim you make
from this data inherits that scope.

## Layout

    setup.py                    first-run wizard
    config/brand.example.yaml   every brand-specific value, documented
    prompts/                    the 15 prompts under measurement
    routines/01-04              the visibility sweep
    routines/10-13              the retrievability index
    fixtures/                   fake corpus for a first run with no real site
    docs/methodology.md         why the sweep is built this way
    docs/retrievability.md      what the index can and cannot tell you

Nothing in `routines/` names a company. If you find something that does, it is
a bug.

## Politeness

The crawler reads your sitemap, honours `robots.txt`, and throttles to one
request per second. It crawls your own site. Crawling competitors is not
supported, and that is a design decision rather than a missing feature: see the
note at the top of `routines/10_crawl_site.py`.

## License

MIT.
