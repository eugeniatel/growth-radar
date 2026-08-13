# Fixture corpus

Three fake pages for a fictional company, so you can exercise the
retrievability index before you point it at your own site.

They are deliberately uneven. `pricing.md` answers cost and how-to-buy
questions directly, `index.md` answers what-is-this and who-is-it-for, and
`about.md` answers almost nothing a buyer would ask. A working index gives
those three visibly different scores. If everything comes back STRONG, your
thresholds are too low, which is the exact failure mode described at the top of
`routines/13_retrievability_report.py`.

Index them into their own namespace so they never mix with your real corpus:

    # without --confirm this prints the cost and embeds nothing
    python routines/11_build_index.py --draft fixtures/site/*.md --draft-name fixture --confirm
    python routines/12_retrievability.py --draft fixture
    python routines/13_retrievability_report.py

A real run on this fixture returns 6 STRONG and 9 MODERATE across the fifteen
example prompts, with `about.md` never winning a single one. That is the shape
you want: the index is picking between pages rather than rating them all the
same.

This costs a fraction of a cent: three short documents through
`text-embedding-3-small`, priced at $0.02 per million tokens.
