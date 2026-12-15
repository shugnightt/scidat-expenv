# Additional checks on the measured 314-pair transfer

Preserve the complete archived predictions, checkpoints, five-epoch selection rule, 255/30/29 split, seed pairing and the primary zero threshold. Do not select a model, cutpoint or test by its external score. All diagnostics are retrospective. Build first from the verified `outcomes-final.json`.

## Operating points

Use `cutpoint-audit-314-v1`. Recompute the zero and archived validation-cut confusion matrices and review how the archived prefix cut applies to the actual whole-document inference protocol. The prefix scores recorded in a full-pass batch may differ slightly from the original prefix-only batch. Preserve any discrepancies. Fit a separate supplementary whole-document cut using only the 60 validation texts (30 independent source groups) of each training trial. Use exact rational Macro-F1 with ties resolved by proximity to zero, then smaller threshold. Check against scikit-learn at every candidate. Candidates are zero, each distinct validation score and the next representable number above the maximum. A positive prediction includes equality.

Seal validation decisions before applying thresholds. Evaluate all three operating points on the same saved whole-document scores. Report AUROC unchanged, Macro-F1, FPR (humans classified as generated), FNR (generated texts classified as human), confusion counts, changes and each seed. Use paired source redraws internally and LLMTrace topic redraws as in the main report. Keep the remaining eleven external panels descriptive because the necessary source groups are unavailable or uncertain. The intervals condition on trained weights and on fixed cuts.

```sh
"$PY" -B -m unittest discover -s tests -p test_cutpoints.py
"$PY" -B -m research_protocol.cutpoints "$ROOT"
```

## Typography sensitivity, fixed before running the four checkpoints

`typography-314-v1` is a within-document intervention. The surface cue analysis makes dash marks a plausible feature, with uncertain use by an actual detector. Use the complete held-out V2 and V38 panels and both LLMTrace tracks. Recompute the validation-prefix ranking and threshold from the four selected checkpoints, then replay every original score in FP32, checking ownership of each block, full coverage, and the token-length weighted margin by independent summation. Require maximum absolute error below 0.0005 and zero flips at threshold zero. Record any mismatch instead of changing the old estimates. Use only deployed local files.

Change both human and generated documents by the same deterministic rule in memory. The primary condition maps U+2013 and U+2014 to the ASCII hyphen. The supplementary condition adds normalization of five curly or angle quotation marks to an ASCII double quote and of three thin or nonbreaking spaces to space. Preserve character counts, digits, mathematical minus, citations and word order. Typography can carry meaning. This is a sensitivity test, not a proposal to replace the original data. It includes any retokenization and changed chunk boundaries. It does not isolate a marginal effect of one token or training mechanism.

Evaluate every changed token sequence. Reuse identical token inputs exactly. Repeat the original forward pass on the same regrouped subset to measure batch effects before attributing changes. Report the fractions of all decisions that change sign and the changes in AUROC, Macro-F1, FPR, FNR and margins by class at zero. A zero change includes all unchanged texts. Use the same topic or source bootstrap and both initializations. The direction is modified minus original. No intervention selection on test data.

```sh
export USE_TF=0 USE_FLAX=0
"$PY" -B -m unittest discover -s tests -p test_typography_effect.py
"$PY" -B -u -m research_protocol.typography_effect "$ROOT"
"$PY" -B -m research_protocol.typography_effect "$ROOT" --report-only
```
