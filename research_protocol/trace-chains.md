# Does a second model improve an already machine-written text in LLMTrace?

This is a new observational study of the public [classification release](https://huggingface.co/datasets/iitolstykh/LLMTrace_classification) motivated by [Figure 9 and Appendix D](https://aclanthology.org/2026.findings-emnlp.1951.pdf#page=17) and the [composition study](trace-composition.md). The latter found opposing indications in two languages after conditioning on output length, with wide intervals and sparse cells. A direct, verified provenance link is a stronger comparison than a shared topic ID. We already inspected approximate available counts, model identity changes, eligibility by length, and the published scores for the larger data. No measurements on these chains were inspected in choosing the sampling rule.

## Predeclared design

Use the pinned test.jsonl, never for fitting a detector, choosing its threshold or selecting prompts based on individual records. This analysis consumes additional test topics for exploratory design. LLMTrace transfer remains a test for a fixed fitted detector, with the caveat that the benchmark motivated our procedures. It is not a completely untouched publication test. Retain the protected SciDat confirmation sources.

Target the native categories article (RU, EN) and paper_abstract (EN only). These are the nearest identified genres for a study of long scientific writing. Native article may contain other material. There is no assumption of length equivalence. Use all triples satisfying these conditions.

* The same language and topic have exactly one human record. Require at least 100 whitespace words in the human record for relevance to extended writing. Apply no minimum to either output. All three native categories must match.
* The Update prompt includes the **complete** string of exactly one earlier non-Update AI record of that topic. That draft's prompt includes the complete human text verbatim. This excludes many title-only Create examples by design. Neither task identity nor earlier generation time can be independently verified by the substring test. Count human material still visible in the editing request.
* Omit topics or exact documents shared with either registered selection for that language. Choose one linked chain per topic by fixed SHA-256 priority. In fixed panel order take up to 192 topics by digest rank, skipping any cross-topic duplicate by normalized text. Keep in-chain literal reuse, short outputs and bad texts. Report availability and actual sample sizes. The cap allows 576 independent topics and 1728 full measurements at most. Under independent draws an individual panel of 192 estimates a mean difference to a standard error of roughly 0.072 times the source-level standard deviation. Nonlinear divergences can be much less stable.

The estimand is the change associated with an Update **as actually carried out**, including any new generator, changes of task and selection from the published set. No randomized inference about editing or about a particular generator. A large share of observed updates switch model. Do not equate this with same-model self-revision. This is supplementary to the full on-server SciDat protocol, with no change to admissions, rankings or coverage of any official comparison.

## Outcomes and exclusions

Use all complete documents and the same three primary whole-text metrics, with the identical full-window and embedding stage signatures as the validated V2/V38 measurements. For the primary contrast retain topics with TTS, lexical response and sentence shuffle measured on **all three** documents. Report every exclusion by role and reason. Contrast H versus draft to the same H versus Update on these topics. Keep both directed divergences, W1, signed Δ, the absolute value, indexed shuffle and a separate paired shuffle. Include each autonomous range plus a shared TTS range across all three texts. Repeat the common grid with its range recomputed in every bootstrap. Use 5000 whole-topic resamples shared across roles within each panel. Use a single draw multiplicity per topic for all operations. Retain missing draws in all denominators. Show the strict joint improvement rate, individual gaps with intervals, and W1 alongside. Report the two shift values on all comparable lexical observations as a separate coverage check. Document word lengths, generator changes, passages shared with H, and overlap between the drafts and revisions.

A consistent, same-direction whole-text improvement across genres and measures would support testing the mechanism on SciDat. A change in one measure with worse distributional separation or losses of subject matter is insufficient. A reversal on comparable topics vs aggregate data warrants investigating composition. Failure here cannot rule out a different editorial workflow on long full-length texts. Do not use best-of-N answers, select by the result or tune the mixture of scenarios.

```sh
"$PY" -B -m unittest discover -s tests -p test_trace_chains.py
for stage in plan shifts windows
do
  "$PY" -B -c 'from research_protocol.trace_measure import main; main()' "$ROOT" "$stage"
done
```

The optional `--panel` argument measures one declared panel at a time. Store rosters, source IDs, per-stage checkpoints and receipts under `assessment/trace-chains-v1` on the research server only. A partial batch is resumed by the same command. Computation checks the prior paired measurement fingerprints before each pass. No request goes to a generator.

## Reporting

```sh
"$PY" -B -m unittest discover -s tests -p test_trace_outcomes.py
"$PY" -B -m research_protocol.trace_outcomes "$ROOT" lexical
"$PY" -B -m research_protocol.trace_outcomes "$ROOT" full
```

The same optional panel flag is available. The first call can run as soon as the shift receipts exist. It summarizes responses on topics with all three lexical outcomes measured. It includes a breakdown by original scenario and passage coverage on **all** assigned topics. For matches count distinct covered target words in normalized exact runs of ten or more words. The intermediate path requires the very same ten-word sequence in all three texts. The complete comparison checks that the intermediate report is unchanged, uses only jointly complete topics, and stores the draws in the panel's comparison-v1 directory. Use the original measurement keys for the indexed comparison, common topics for paired KL. The native adaptive range is per method, the adaptive contrast uses a single range across H, D and U. Positive gains denote a decrease from draft to revision. Do not equate signed changes in Δ with decreases in its magnitude.
