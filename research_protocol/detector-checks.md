# Additional checks on the measured 314-pair transfer

Preserve the complete archived predictions, checkpoints, five-epoch selection rule, 255/30/29 split, seed pairing and the primary zero threshold. Do not select a model, cutpoint or test by its external score. All diagnostics are retrospective. Build first from the verified `outcomes-final.json`.

## Operating points

Use `cutpoint-audit-314-v1`. Recompute the zero and archived validation-cut confusion matrices and review how the archived prefix cut applies to the actual whole-document inference protocol. The prefix scores recorded in a full-pass batch may differ slightly from the original prefix-only batch. Preserve any discrepancies. Fit a separate supplementary whole-document cut using only the 60 validation texts (30 independent source groups) of each training trial. Use exact rational Macro-F1 with ties resolved by proximity to zero, then smaller threshold. Check against scikit-learn at every candidate. Candidates are zero, each distinct validation score and the next representable number above the maximum. A positive prediction includes equality.

Seal validation decisions before applying thresholds. Evaluate all three operating points on the same saved whole-document scores. Report AUROC unchanged, Macro-F1, FPR (humans classified as generated), FNR (generated texts classified as human), confusion counts, changes and each seed. Use paired source redraws internally and LLMTrace topic redraws as in the main report. Keep the remaining eleven external panels descriptive because the necessary source groups are unavailable or uncertain. The intervals condition on trained weights and on fixed cuts.

```sh
"$PY" -B -m unittest discover -s tests -p test_cutpoints.py
"$PY" -B -m research_protocol.cutpoints "$ROOT"
```
