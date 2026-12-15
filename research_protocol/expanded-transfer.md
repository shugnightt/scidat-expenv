# Does acquisition diversity help at a fixed training budget?

Exploratory paired transfer, expanded panel 59. Predeclare before registration, assignment to mixture, training or assessment of any new model. The two earlier seeds and external tests have previously been evaluated on smaller corpora. They are established comparators and are no longer untouched tests of the research process. No change of prompt, threshold or checkpoint in response to any external result. Keep the 480 group confirmation sample sealed.

## Rationale

The two-stage brief previously improved ranking in both LLMTrace languages relative to a detailed synopsis, while thresholds, reliance on punctuation, false alarms and other tests did not move together. In corpus-level comparisons a mixture cannot necessarily erase the signed perturbation gap. Training is a different question. A model exposed to both processes might be less able to rely on one process's incidental signals. Alternatively mixture could perpetuate both biases or dilute the more transferable data. The interventions are complete production families. They include historical differences in model budgets and sampling dates. No isolation of a single prompt effect is claimed.

## Population and assignment

* Retain the certified paired-transfer-measured-260-v1 split of 314 groups. Append only the common, officially measured V51 and V53 whole-document subset selected by grid53-v1 with all preregistered roles intact. All 240 assignments enter the exclusion accounting. V53 had known losses at registration, especially on short inputs. No regeneration, outcome-dependent replacements or thresholding on text features. Report both the old and new composition. Do not equate this comparison with an isolated sample size effect.
* Use the full H plus exactly one complete G per original in each arm. **outline** uses V2 for the old groups and V53 for the newer groups. **brief** uses V37b/V38 and V51. **mixed** assigns one of the two prior G variants per group without reference to its words, cost, measures or scores. Sort by fixed digest of source ID within intake × language × role × length quintile. Alternate the two arms from a digest-determined orientation, including odd blocks. One fixed randomization, not an expectation over all possible mixtures. Keep the same human examples, group roles, input order, number of G examples, updates and model initializations across arms. No articles or segments cross roles.
* Extend cross-source-5gram-v1 to all newly assigned H and all successful V51/V53 G, including those omitted after measurement. Check the entire new block internally and against every old training, validation and internal-test text plus every external test. Require matching prior split and implementation. Stop on any cross-role evidence of exact normalized equality or five-word Jaccard ≥0.8. Retain all findings for investigation.

## Estimation

Use the identical local mDeBERTa-v3-base checkpoint, original two seeds, width 510, batch 4, five epochs, FP32, 5e-5, 50 warmup steps, AdamW with decay 0.01. Train on the initial block. Choose the first best validation prefix AUROC independently per training panel and seed. For each trained model evaluate all three held-out domains on the same groups. Evaluate the original two primary LLMTrace tests first, then eleven supplementary fixed tests. Use all nonoverlapping blocks at inference and length-weighted logits. The first-block evaluation and validation-only macro threshold are diagnostics. No threshold tuning on test. Report AUROC and macro-F1 at logit zero with raw confusion counts and FPR/FNR separately. Test uncertainty uses 5,000 shared topic draws stratified by class counts per topic on LLMTrace. Other datasets without reliable group identifiers have descriptive observation-level uncertainty. They can overlap or share sources.

Primary contrast is mixed minus brief. Report mixed minus outline and brief minus outline too. Require both primary endpoints to improve on each language with corresponding signs for both seeds before describing a consistent improvement. Show marginal intervals and simultaneous Bonferroni-adjusted intervals for these four endpoint-language contrasts. Inspect both directions of error even when averaged metrics improve. Intervals condition on training data, mixture assignment, two actual fits per arm and evaluation release. They do not measure population variation of model fitting.

```sh
"$PY" -B -m unittest discover -s tests -p test_expanded_panel.py
"$PY" -B -u -m research_protocol.expanded_panel "$ROOT" overlap
# After both verified releases, audits and grid53-v1 whole outcomes
"$PY" -B -u -m research_protocol.expanded_panel "$ROOT" register
```

All fits and derived evidence have a separate private folder named paired-transfer-expanded-59-v1. No previous fit is replaced.

## Train and verify

Run all three arms for both registered seeds before adding supplementary tests. Use the same checkout including the registration code throughout. Inputs and outputs are local to the research server.

```sh
"$PY" -B -m unittest discover -s tests -p 'test_expanded*.py'
seeds=$("$PY" -B -c 'import json,sys; print(*json.load(open(sys.argv[1]))["seeds"])' "$ROOT/paired-transfer-expanded-59-v1/split.json")
for pass in fit extra; do
    for seed in $seeds; do
        for arm in outline brief mixed; do
            "$PY" -B -u -m research_protocol.expanded_transfer "$ROOT" "$pass" "$arm" "$seed" || exit 1
        done
    done
    if [ "$pass" = fit ]; then phase=primary; else phase=final; fi
    "$PY" -B -u -m research_protocol.expanded_outcomes "$ROOT" "$phase" || exit 1
done
```

All fits share the detector lock. A completed step is validated by its receipt before reuse. Stop and inspect any partial fit. A failing quality assertion, insufficient space, prolonged insufficient GPU memory or failed provenance prevents continuation. No access to the generation endpoint is needed.
