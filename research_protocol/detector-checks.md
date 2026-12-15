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

## Retrain with the same two dash substitutions

Study `dash-fit-314-v1`, fixed before fitting. Exploratory, motivated by the sensitivity of existing classifiers on previously observed tests. No independent external confirmation is claimed. The training arm changes only the deterministic input representation in both classes in training and validation. Map U+2013 and U+2014 to U+002D. No spacing change. Leave the original data, generation, official scores and existing fits untouched. Verify the [cross-source audit](cross-source.md) first. Use the measured 314 split, both original generation conditions, sample order and both paired seeds. Use the same pretrained state, tokenizer, first 510 tokens for training, five epochs (640 successful updates), settings, prefix validation AUROC and earliest tie rule. Retain the validation threshold as a diagnostic only. Register raw and derived SHA-256 separately and detect collisions.

After all four fits, compare four cells on LLMTrace RU and EN and both 29-pair internal tests. Index each cell by training representation and inference representation in that order. Use 0 for original, 1 for mapped. The 00 and 01 predictions come from the verified original trials and fixed-weight sensitivity study. Score the same complete texts again with the newly trained models for 10 and 11. Reuse an identical token sequence under the same weights only after a regrouping check. The primary comparison is 11 minus 00, the joint effect of applying the same rule throughout the pipeline. Report 11 minus 01 and 10 minus 00 to separate fitting from inference effects. Report flips at zero in 11 vs 10 and 01 vs 00 for sensitivity. AUROC and Macro-F1 at zero are the paired primary outcomes on both LLMTrace languages. Use equal means across the two seeds and the same 5000 topic resamples as before, with central 95% descriptive intervals and 99.375% Bonferroni intervals for eight differences (2 languages × 2 measures × 2 training corpora). Also report FPR and FNR, raw seed results and internal checks. No threshold, character set or model selection on test scores. Additional 11 registered tests for 11 versus 00 are descriptive. No tuning on this comparison. Consistently lower susceptibility with no important transfer loss supports further testing of symmetric preprocessing. Lower susceptibility alone is insufficient. Neither result identifies the contribution of the original text extractor.

```sh
export USE_TF=0 USE_FLAX=0
"$PY" -B -m unittest discover -s tests -p test_dash_fit.py
for seed in 20261212087 20261212088; do
    for arm in v2 v38; do
        "$PY" -B -u -m research_protocol.dash_fit "$ROOT" "$arm" "$seed"
    done
done
```

The optional flag `--check` seals the fit design without starting training. Completed trials are verified on re-entry. Keep unfinished weight or learning-curve files for separate investigation.

After all four verified fits, use these commands in the same environment.

```sh
"$PY" -B -m unittest discover -s tests -p test_dash_outcomes.py
"$PY" -B -u -m research_protocol.dash_outcomes "$ROOT" paired
"$PY" -B -u -m research_protocol.dash_outcomes "$ROOT" extra
```

The two parts have separate score receipts in dash-test-314-v1. Use `--report-only` to reconstruct the analysis. Recheck fits and checkpoints, transformed input identities, original scores and every paired draw. In the two new cells run full inference including unchanged inputs. Check the original condition mapping hashes against the earlier intervention. Only the matched pipeline is evaluated for the additional tests. All new predictions retain the original ID, raw SHA-256 and input SHA-256 after mapping where applicable. Equal-weight means across seeds apply to outcomes, not to the underlying model scores.
