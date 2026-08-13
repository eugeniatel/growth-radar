# The retrievability index, and what it cannot tell you

Read this before believing any output of
`routines/13_retrievability_report.py`.

The sweep tells you whether models surface you. This tells you whether your own
pages could answer the question at all. Together they separate "never
retrievable" from "retrievable but outranked", which are different problems
with completely different fixes.

## How it works

`10_crawl_site.py` crawls your sitemap into `content/site/`. `11_build_index.py`
chunks each page on a 500-token window with 15% overlap, embeds with
`text-embedding-3-small`, and stores namespaced chunks in a local LanceDB.
`12_retrievability.py` embeds each of your 15 prompts, retrieves the top K
chunks from one namespace, and records the best score, page and heading.
`13_retrievability_report.py` classifies and diffs.

Everything is local. Drafts get their own namespace, so you can score a page
before you publish it and find out whether it actually answers the prompt it
was written for.

## The failure mode you will hit first

A small site produces a report where every prompt reads STRONG. That report is
an artefact, not a finding.

This happened during development and is worth describing precisely, because the
shape of it is easy to mistake for good news. Fifteen prompts were scored
against a four-page corpus that produced six chunks. All fifteen came back
STRONG, scores from 0.522 to 0.674. The site had no pricing page, no
application page, and no page answering any of the transactional prompts. A
prompt asking how to sponsor matched a speaker's biography at 0.547 and was
labelled STRONG.

The decisive test was a draft. A throwaway page was written to answer three
transactional prompts explicitly, indexed into a draft namespace, and scored
against them. It beat the unrelated speaker bio on one prompt by 0.007, and
lost on the other two. A page written specifically to answer a question should
not be indistinguishable from a bio that has nothing to do with it. The score
was not separating "answers this question" from "is on the same topic".

### Two causes, and only one of them is a setting

The first is corpus size and chunk granularity, and it is the real one. When
every document is short enough to produce a single chunk, each embedding is an
average of everything its page discusses rather than a vector about one
subject. A page covering pricing, plans, discounts and billing collapses into
one blurred vector that sits mildly close to all four questions and precisely
on none. And when the corpus holds fewer chunks than `top_k`, every query
returns the entire corpus, so presence and rank carry no information at all.
The report suppresses rank for exactly this reason and says so in its output.

The second is threshold calibration, and it is the lesser one. Topical
relatedness alone typically lands around 0.5 with `text-embedding-3-small`, so
a STRONG floor below that cannot fail anything by construction. Fixing the
floors does not fix the first cause.

### Why the fix is content, not tuning

Retuning until a degenerate corpus produces a mixed-looking table hides the
defect behind a plausible report. The thresholds shipped in this repo were
deliberately left alone until there was a real distribution to set them from,
and they should stay untouched until you have one too.

The condition for the index becoming usable is enough pages that a chunk covers
one subject rather than a whole page. That is a content threshold, not a code
threshold. Concretely: a pricing page that is only about pricing, an
application page that is only about applying, a docs page per concept. At that
point chunks stop being page averages, the corpus exceeds `top_k` so rank
becomes meaningful, and `--calibrate` has a real distribution to read.

## Evidence that it discriminates when the corpus is real

The same fifteen prompts were scored against two corpora during development,
changing nothing else: same model, same chunker, same prompts, same thresholds.

|  | 4 pages, 6 chunks | 16 pages, 17 chunks |
|---|---|---|
| min | 0.522 | 0.215 |
| median | 0.603 | 0.425 |
| max | 0.674 | 0.688 |
| spread | 0.152 | 0.473 |
| verdicts | 15 STRONG, 0 MODERATE, 0 WEAK | 5 STRONG, 7 MODERATE, 3 WEAK |

The spread roughly tripled and the verdicts separated three ways with no
threshold change. The corpus was the problem.

The evidence that the instrument works is in its failures rather than its
successes. On the larger corpus a transactional prompt about tickets and
pricing scored 0.215 against a page about something unrelated, correctly WEAK,
where the same prompt had scored 0.522 STRONG against the small corpus. The
system was selecting the least-bad of sixteen irrelevant pages and scoring it
as such, which is what a working retrieval measurement looks like.

## Calibrate before you quote anything

The shipped floors of 0.35 and 0.55 came from n=30 best-scores across those two
corpora: min 0.215, p25 0.425, median 0.571, p75 0.611, max 0.688. 0.55 sits
just above the median so that STRONG means a direct answer rather than
same-topic proximity, and 0.35 sits above the cluster of genuine non-answers.

That is one prompt set, one embedding model, two small corpora, and nothing was
labelled correct by a human. It is a prior for your first run and nothing more.

    python routines/13_retrievability_report.py --calibrate

prints your observed distribution. Set `retrievability.weak_floor` and
`retrievability.strong_floor` in `config/brand.yaml` from it. There is no
published cut-off for "a good cosine similarity" and nobody can tell you what
number means retrievable, so this stays a judgement call you make and document,
not a standard you inherit.

## Do not cross-reference the two tools too early

The temptation, once both are running, is to read a `missing` sweep against a
STRONG retrievability report and conclude that your pages answer everything and
the models ignore you, which points at authority and off-site work.

That conclusion is not supported unless your corpus is large enough for the
index to discriminate. Until then the index is instrumentation that runs, not
evidence about your site, and the diagnosis has to wait.

## What the prompt set can and cannot cover

A prompt set aimed at your product cannot tell you whether your subject-matter
pages are retrievable, and vice versa.

In the development corpus, 10 of 16 pages won no prompt at all. That was not a
fault in those pages. The prompts asked about the event, its tickets and its
location, while the pages were about the topics discussed at it. Two different
questions need two different prompt sets, and a page scoring nothing against
the wrong set is not evidence of anything.

If you have distinct content clusters, score each against prompts written for
it. `--prompt-id` scopes a run to specific prompts so you can do that without
burying the result in the full set.
