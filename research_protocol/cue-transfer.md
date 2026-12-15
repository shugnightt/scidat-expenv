# Which simple signals distinguish new groups of sources?

The question is availability of a class cue on a single text or segment. This does not establish that a neural detector uses it or that changing the cue improves transfer. Correlation with a particular corpus metric would be another question. An empirical motivation for stance markers comes from [the EACL feature-shift study](https://aclanthology.org/2026.eacl-long.307/). Its language and model results cannot be assumed to hold in this domain.

## Design, registered before computing the diagnostics

Use `cue-transfer-v1/replication`. Train on the balanced intersection of the V2 and V37b 60-panel official parents. Use both sets of fits separately. Estimate discrimination on V2 and V38 on the balanced intersection of their different 260-panel. Verify hash, source ID and duplicate group isolation, including the hashes of all supplied segments. Report a detected overlap without replacing the panel. Keep quadrants separated by language and by format. Preserve all released segments from eligible parents, and keep unmeasurable or absent pairs in the parent accounting.

A regularized binary logistic regression learns one fixed mapping per training arm, language, format and cue group. Standardize on the training data with equal total weight per class, weight each observation equally within its class and scale the weights to the training row count. The objective adds half the squared coefficient norm and does not penalize the intercept. No validation tuning. AUROC uses G as positive, counting ties at half. The primary summaries are the seven groups and their union. Report single-feature diagnostics using the direction of the V37b training mean gap. Equal training means give 0.5. Keep the unflipped AUROC and both class means and medians as well.

* Extent counts characters and runs of letters or digits.
* Type uses word length, subword token load, long strings, mixed digit-letter strings and capitals.
* Numbers includes digit fraction and densities of numeric strings, year-like patterns, decimal-like punctuation and percent signs.
* Reference includes square brackets and numeric pointers, initials followed by names, parentheses and a small attribution lexicon.
* Punctuation includes dashes, quotation marks, other delimiters and special spaces.
* Stance uses closed lexicons of personal and demonstrative forms, advice, past auxiliaries and conditionals. These are surface proxies. No syntactic inference is made.
* Continuity uses vocabulary overlap of adjacent and more distant 100-word blocks, within-block diversity and repeated bigrams. Retain the full document for all other features. For block-specific summaries use complete blocks only, with one shorter block for a short text.

Compute descriptive 95% intervals with 2,000 source draws stratified by language and input quintile, seed 71203, holding the fitted diagnostic fixed. Each parent's H and G and all segments travel together. Report an alternative segment AUROC with equal total weight per represented parent on each side under the same fit. Primary changes are relative to the first evaluation method. No claim of family-wise significance across these diagnostics. Never drop a document based on its score.

```sh
"$PY" -B -m unittest discover -s tests -p test_cue_transfer.py
"$PY" -B -u -m research_protocol.cue_transfer "$ROOT" replication
```

Later exploratory contrasts use separate study IDs and named arms from one distinct common panel. The same training assignment, code and model specification must be used. Keep all features and predictions on the server.
