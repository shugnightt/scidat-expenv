# Is a separate human example identifiable in the new article?

Prespecified before generating V58 and before computing the negative control. This is a diagnostic of [the reference intervention](workshop.md), not an additional acceptance criterion, a classifier or a filter. Do not select or replace examples or outcomes. Keep all 240 assignments. The reference texts are disjoint from their targets, but a large overlap can also arise from a common expression, terminology or minor formatting conventions.

## Paired negative control

For each target identify the single registered example and **every other** possible example from its original language, length quintile and split role. Use the actual authors' normalized output, not the prompts. Compare the same set of references with the V51 article produced without an example. This gives a background specific to that target. Check the original assignment with two independent implementations. Recheck source headers, every frozen output and the archived receipt. Match the primary article-to-example counts to the first implementation.

For a response and a reference, let coverage be the fraction of response words that belong to any exact run of at least ten NFKC casefolded words in the reference. Count overlapping positions once. For each response subtract the mean coverage of all other references within the block from the coverage of the assigned example. The main diagnostic is this excess for V58 minus the same excess for the paired V51 result, averaged over all assignments. Also report raw positional counts, exposed and unexposed rates, 5/8/20/50-word thresholds, indicators for 10 and 50 words and the number of distinct digit strings of length two or more shared with a reference after excluding numbers in the original H or task. Numbers are reported per article and per thousand words. These are indications to examine in context, not evidence that a claim has been fabricated.

For failed responses record the reason. They have zero contribution to both members of the paired difference, not a fictional successful response. Retain the 240, 120 and 120 assigned denominators as well as successful counts. If there are losses, also give the available-only mean as the reported paired difference times assigned divided by available, identifying it as conditional. Do not infer the result for a missing article. Report V51 on all assignments separately.

Compare the observed excess with 5,000 reassignments of complete reference sets within the same 30 blocks. Use seed 2026121558 and reuse the exact same assignments across both output versions and all diagnostics. Each draw uses every reference once. Strata of two allow both permutations. Report central quantiles and exceedance counts, not a substitution for the main bootstrap. The original matching used a fixed digest, not a documented randomized trial. These diagnostics describe sensitivity to assigning comparable references to fixed responses and do not simulate regenerating them. Coincidence, length, selection and source heterogeneity remain possible explanations.

```sh
"$PY" -B -m unittest discover -s tests -p test_reference_attribution.py
"$PY" -B -u -m research_protocol.reference_attribution "$ROOT" baseline
# After the V58 final archive audit
"$PY" -B -u -m research_protocol.reference_attribution "$ROOT" final
```

Private, evidence-only files in assessment/reference-attribution-58-v1. No contact with the generation endpoint and no new training. Reproduce the baseline and check its seal before producing the paired comparison.
