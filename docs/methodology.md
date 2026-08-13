# Methodology: the visibility sweep

This is a workflow document, not code documentation. It should be possible to
rebuild the sweep from this file alone. Every choice below states why it was
made and what breaks if it changes.

## 1. What the sweep answers

One question: when someone asks an AI assistant the kinds of questions your
audience actually asks, do you appear in the answer, and if so, in what form?

Its output is a baseline, not a diagnosis. It establishes whether you appear,
not why. Keeping those two questions apart is deliberate, because the remedies
differ completely and conflating them wastes effort on the wrong one. The
retrievability index in `docs/retrievability.md` is the other half.

## 2. Trigger and cadence

Run it manually. Fortnightly is a reasonable default.

There is no scheduler in this repo on purpose. A cron job that silently spends
money and writes rows is the wrong default for an instrument whose
configuration has to stay frozen to remain comparable, and a human deciding to
run it is also a human confirming that nothing about the setup has drifted.

Three things argue against running it more often than fortnightly. The
underlying search index moves slowly, so a page published on Monday is unlikely
to change an answer by Wednesday. Every run costs money, and the budget is
better spent on iterations within a run than on more runs. And a series
sampled too finely invites reading noise as trend, which is the specific error
temperature 1.0 exists to make visible rather than to hide.

### Scheduling a tripwire

That reasoning argues against a scheduled measurement. It does not argue
against a scheduled tripwire, which is a different thing and worth having once
your prompt set is frozen.

A tripwire is sized to notice that something moved and to hand off to a heavier
run when it does. `python routines/01_sweep.py --n 1` weekly, on cron, launchd
or any agent runner, delivered to a chat channel. One call per prompt per
provider, roughly a dollar. It is not a measurement and must never be read as
one: at `--n 1` there is no distribution, so a prompt flipping is a single
observation.

Alert on three conditions and nothing else:

- any non-brand prompt returns `cited` or `named`
- a brand prompt returns anything other than `cited`
- the script errors, in which case send the command, exit code, stderr and
  stdout rather than staying silent

When the tripwire fires, run `--n 3` the same day to confirm the signal and
estimate a rate, and write the result into your change log.

Two constraints keep the automation from corrupting the instrument. Hold `--n`
fixed across scheduled runs, because sample size is part of the measurement and
a varying one makes the series incomparable. And never let an automated job
edit prompt text, bump `prompts.version`, or change a model. Every change to
the instrument is a human decision, recorded, or the frozen-config discipline
that makes the series meaningful is gone.

## 3. Inputs

Fifteen prompts in `prompts/priority_prompts.yaml`, each with an id, a tier, an
intent, and the text.

Fifteen is a compromise. Small enough that a full run at `--n 3` costs a few
dollars and finishes in minutes, which means the sweep actually gets run rather
than perpetually deferred. Large enough to cover five intents with at least two
prompts each, so no result rests on a single phrasing. Not large enough for
statistical claims about subpopulations, which is a real limitation.

The five intents each test a different way a user arrives at the question.

- Discovery (5) tests open-ended "what exists" questions where the user has no
  candidate in mind. This is where a new entrant is most likely to be omitted
  entirely.
- Comparison (3) tests questions where the user knows several options exist and
  wants them ranked. This is where being present but unranked shows up.
- Transactional (3) tests intent to act: buy, book, apply, get a quote. These
  sit closest to revenue and tend to surface a different set of pages than
  discovery does.
- Entity (2) tests whether you are associated with things you were actually
  part of, which measures whether your participation in your ecosystem is
  legible to a model.
- Brand (2) names you directly and functions as a control. If a brand prompt
  fails, the problem is indexing, not positioning, and the other thirteen
  results are not worth interpreting yet.

### The rule that matters most

Prompt strings must stay byte-identical between runs.

Retrieval is sensitive to wording at a level that is not intuitive. Changing
"conferences" to "events" can change which pages are retrieved and therefore
which answer is produced. If the string moves, the two measurements are of
different questions and the comparison is void, even though the prompt id is
the same and the numbers still line up neatly in a table. The failure is
silent, which is what makes it dangerous.

Because strings do sometimes need to change, `prompts.version` in
`config/brand.yaml` stamps every row with the set that produced it. Bump it
whenever any text changes, record which ids changed, and filter on it in any
analysis that spans the boundary. Single-word edits are exactly the case the
version field exists for, because those are the ones nobody notices.

## 4. Configuration, and why each setting is what it is

Two providers. On Anthropic the model is `claude-haiku-4-5-20251001` with the
`web_search_20250305` tool; on OpenAI it is `gpt-5-mini-2025-08-07` with
`web_search`. Both write to the same `runs` table, distinguished only by the
`provider` and `model` columns.

Everything downstream of the API call, the ladder, misattribution, competitor
grouping, unique source counting, is shared code that runs identically on
either provider's output. The moment classification logic forks per provider, a
difference in the numbers stops being a difference in the world and becomes a
possible difference in your own code.

### Why a cheap model

This looks wrong at first glance and is deliberate. High-volume assistant
surfaces are where most of this traffic actually lands, and those surfaces are
not running the most expensive model available. Measuring the frontier model
tells you what is possible, not what users encounter. Cost per run also
determines how many iterations you can afford, and iteration count is what
turns an anecdote into a distribution. A model ten times the price buys a tenth
of the sample.

The search tool is pinned to the basic variant because the dynamic-filtering
variant is gated to more capable models. That is a coupling worth remembering:
changing the model may force a change to the tool version, and changing the
tool version changes what gets retrieved, which changes the measurement.

### Why temperature 1.0

The instinct is to set it to 0 for reproducibility. That would measure the
wrong thing.

Users do not receive a single deterministic answer. They receive one sample
from a distribution, and different users asking the same question get different
answers. The variance across iterations is not noise to be suppressed, it is
part of what you are measuring. A prompt that returns you in one run out of
three is in a materially different position from one that never returns you,
and temperature 0 would hide that distinction entirely while producing falsely
stable week-over-week numbers that invite over-reading.

Temperature is not sent to OpenAI at all, because `gpt-5-mini` rejects it. Send
it anyway and you imply you control sampling on that provider when you do not,
and the call starts failing the day the default moves. Default sampling is
already stochastic, so the variance survives. What does not survive is the
claim that both providers are held at the same temperature. They are not, and a
cross-provider difference in variance may be a difference in sampling policy
rather than in retrieval.

### Two asymmetries that silently invalidate comparisons

OpenAI's `web_search` carries no dated version, unlike Anthropic's
`web_search_20250305`. The OpenAI side is pinned at the model only, so the tool
can change underneath you without the pin registering it and without anything
in the recorded data showing that it did. An unexplained shift in OpenAI
numbers is one degree less attributable than the same shift on Anthropic: it
could be you, the index, or a tool revision you cannot see. Re-run before
interpreting.

`gpt-5-mini` is a reasoning model and its reasoning tokens bill as output
tokens. The `output_tokens` column therefore measures answer length on Haiku
and answer length plus hidden reasoning on `gpt-5-mini`. It is comparable
within a provider over time and is not comparable across providers, and any
cost or verbosity analysis that sums or contrasts the two is wrong in a way
that looks arithmetically fine. This is also why the OpenAI output ceiling is
4096 against Haiku's 1024: at 1024 a reasoning pass can consume the entire
budget and return an empty answer, which would score as `missing` and be
indistinguishable from genuine absence.

None of these settings may change mid-study. Model, tool version, temperature
and prompt text together define the instrument. Change any of them and you get
numbers that look comparable to the previous run and are not.

## 5. What gets recorded

One row per iteration. The central field is the ladder, evaluated in priority
order:

- `cited`, a URL on your domain appears in the answer's citations.
- `named`, a brand alias appears in the answer text but no citation to your
  domain does.
- `missing`, neither occurs.

The distinction between cited and named is the point of the ladder, not a
technicality. A text mention means the model produced your name, which it can
do from training data alone, without your site having been retrieved at all. A
citation means the search layer actually found and surfaced a page you control.
Only the second sends you a user, and only the second is evidence that your
content is reachable. Collapsing them makes a passing mention look identical to
a linked source, and those imply completely different remedies.

### What the ladder cannot see

It records that a citation appeared, not whether you were the answer or one of
several candidates the model offered while asking the user which they meant.
Both record as `cited`.

This bites hardest when your name collides with something else, which is common:
a product named after a general technical term, a company sharing a name with an
open-source project. A brand prompt can score respectably on the ladder while
most of the answers are about something else entirely, resolving your name to
the collision and never reaching you. On any prompt where the question itself is
ambiguous, the ladder overstates your position, and reading it alone makes a
contested result look like a clean win.

The complement is the `answer_shape` table written by `routines/04_score_answers.py`.
Its `our_position` field gives your 1-based index within `options`, the list of
things the answer actually offered; `options_count` gives how many you were
competing with inside a single answer; `answer_type` separates a `factual`
answer from a `listing`. Position 1 of 1 and position 1 of 3 are different
outcomes that the ladder collapses and these fields separate.

Read the ladder and `answer_shape.our_position` together. Where they disagree,
the shape data is the more honest of the pair, because it can tell the
difference between being found and being one option among several. And if a
brand prompt is ambiguous, that is a gap in your prompt, not in your visibility:
fix the prompt, bump the version.

### Misattribution

A boolean flag records whether a URL on one of your `lookalike_domains`
appeared in the citations. A model citing a domain you do not own is sending
your traffic somewhere you do not control, which is worse than being absent and
would be invisible if you only tracked your own domain.

A look-alike citation never counts as `cited`. It is recorded as harm, not as
presence.

### Two citation fields, not one

`citations` keeps the raw ordered list including duplicates, because how many
times an answer cites a source indicates how much of the answer leaned on it.
`unique_sources` counts distinct hostnames, because that measures how broadly
the answer drew. An answer citing one page four times and an answer citing four
pages once are very different and one number cannot express both.

### Competitors, by group

Competitor presence is recorded by group rather than as a flat list, because
groups represent different problems with different fixes. Direct substitutes
competing for the same customer are a positioning problem. Aggregators and
marketplaces are a distribution channel rather than a rivalry, and appearing
alongside them is not a loss at all. Topic authorities that own the subject
matter and get cited as explanatory sources mean the answer never framed the
question as being about products in the first place, which is the hardest
failure to fix and the easiest to misread as ordinary competition.

A flat competitor count averages these into a meaningless number. Define your
own groups in `config/brand.yaml`.

## 6. Reading the results

### Movement versus variance

At `--n 3`, a prompt moving from 0/3 to 1/3 is one observation, not a trend.
Treat a change as real when it holds across a full sweep and preferably across
two. The reason to run three iterations rather than one is precisely so that a
single lucky retrieval cannot be read as progress.

### What each outcome implies

- `missing` across all iterations of a discovery prompt: you were never
  considered. Check the retrievability index. If your corpus answers the prompt
  strongly, this is a retrieval or authority problem and more content will not
  fix it. If your corpus answers it weakly, you have a content gap and you now
  know which page to write.
- `named` but not `cited`: the model knows you exist and did not link you.
  Usually an indexing or authority problem rather than a content one.
- `missing` on a transactional prompt: almost always a missing page. Cheapest
  thing in this whole document to fix.
- `missing` on a brand prompt: an indexing problem. Stop reading the other
  results until it is resolved.
- A look-alike domain cited: fix this before anything else on the list.

### Record what you shipped

Keep a change log alongside the sweeps: what shipped, which pages it affected,
and when, in UTC. Include the periods where nothing shipped.

Without it, any movement in the numbers gets attributed to whatever you did
most recently, which is usually wrong and always unfalsifiable. The no-change
entries matter as much as the others: movement during a period when you shipped
nothing is evidence about the index or the competitive field rather than about
you, and that can only be concluded if the absence of change was written down.

Write the entry before running the sweep, not afterwards from memory.

## 7. Known limitations

Fifteen prompts is not a sample of your category. It is fifteen questions you
chose. Every claim from this data inherits that scope, and the honest phrasing
is always "on these fifteen prompts", never "in AI search".

Two providers is not the assistant market. There is no Gemini, no Perplexity,
no Copilot, and no ChatGPT consumer surface, which behaves differently from the
API.

Web search results are geolocated and personalised in ways an API call is not.
What the sweep measures is closer to a cold, location-neutral query than to
what any specific user sees.

And nothing here measures traffic. A `cited` result means a link appeared, not
that anyone clicked it.
