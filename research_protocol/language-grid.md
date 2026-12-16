# Cross language-specific procedures on released whole documents

Exploratory analysis after seeing individual releases. The question is whether one
fixed procedure per language would allow smaller values of all three primary
outcomes together. No generation, no selection per document and no segments.
Freeze all whole-document arms with verified measurements under the common
current signature in the four existing intake groups. Keep distinct repeats and
both V2 controls. Preserve earlier releases without per-document data in the
history only. Never reconstruct KL from marginal scores.

Use all official eligible matched parents within each intake. Check identities,
input hashes, human values, strata and measurement signatures. Retain the
standard fixed balance by language. Repeat the analysis as a coverage
sensitivity excluding arms that released fewer than 90% of assigned pairs,
including losses to language balancing. This descriptive threshold is specified
after seeing coverage and before computing the new grid. Both views are shown.
No donor is chosen per original. Each column and row is a whole language arm.

All ordered pairs of intakes are included. When intakes differ, standard
balancing fixes the same roster for every cell in that rectangle. These
rectangles are probes only. The intake distribution is then confounded with
language, and values on different rosters cannot be ranked as equivalent
evidence. The primary evidence comes from square, same-intake comparisons.
The short assignment in each intake is the reference because its messages
recur across all four intakes. In squares also compare to both corresponding
single-procedure controls on the same roster. A mixed cell can be preferable
on one outcome while losing another. Show the entire non-dominated set,
minimizing KL_TTS, absolute signed shift and indexed KL_shuffle. No weighted
sum or choice of the best replicate. Require all three strict decreases
within the same draw to count a joint win. Historical printed thresholds
are secondary descriptive comparisons only.

Use 12 common fixed TTS bins per rectangle, repeat with common re-estimated
cuts and separate ranges. Alpha 0.5. Compute the pooled log ratio from both
language sums, not the mean of log ratios. Use the same 128 alignment IDs and
pool contributions from both languages within each alignment before taking
the median. Check every point independently and replay sampled rows against
the primary implementation. Resample whole parents with replacement 5,000
times within original language and length quintile with the standard seed,
sharing multiplicities across all cells. Show marginal empirical intervals,
joint wins and non-dominance frequencies. This quantifies roster instability
conditional on frozen outputs. Selection across many cells is exploratory,
without correction or independent confirmation. Leave the confirmation set
closed.

Run from the research checkout with restricted output permissions.

```sh
"$PY" -B -m unittest discover -s tests -p test_language_grid.py
"$PY" -B -u -m research_protocol.language_grid "$ROOT" research_protocol/language_grid.json --workers 3
```

All inputs, parent identities, hashes and draw arrays stay private on the
research server in assessment/whole-language-grid-16-v1. Only the aggregate
language-grid-16.json is needed for the closed reader report.
