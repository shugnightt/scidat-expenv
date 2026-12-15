# New-source studies

Use the [reserved panel and split](fresh-input.md) unchanged. All experiments in this series receive newly generated first stages and articles. The only model input at the second step is the task, the complete intermediate response, the original language and approximate word count. There is no selection among completions. A usable response with undesired content still counts. Report the full sequence from assignment to first-stage screening, second-stage transport and text availability, language and measurement checks, then official selection and segment coverage.

## Baseline fixed before deployment

`discovery-base` → `iter042-plain120-v1` on all of `fresh120-discovery-v1`. Reproduce the V38 study protocol and wire templates on new groups, without inherited text or measurements. This establishes a concurrent baseline for exploratory comparisons. An absolute change from V38 combines document sampling, time and model variation. It does not isolate a treatment effect. All ten language-by-length strata have 12 assigned subjects. The roster is stored by stratum. To avoid dispatching short English sources first and long Russian sources last, sort the initial requests by the SHA-256 digest of the canonical JSON list containing `fresh600-v1` and the source ID. This order applies to all discovery arms. Keep source order in cohort records. Completions, retries and author requests are asynchronous. Generation batches do not identify effects separately from server drift.

Keep the data of `fresh480-confirmation-v1` out of exploratory selection. Do not rank methods by the validation or test performance of a downstream detector on that panel. Register a confirmation separately after choosing the method.

Use the unmodified final measurement protocol and [common-support comparisons](paired-grid.md) on whole documents and all released segments. Register each additional contrast before its generation. For external comparisons report strict improvement on all three values against each measured benchmark, using the [joint observation control](joint-support.md) in addition to the original coverage. Preserve native grids, both directed KLs, W1, signed shifts, paired and indexed shuffle, and all assigned sources. Evaluate task and independent writing separately. The baseline is not an optimized candidate.

## Execution

ROOT is the private verified host workspace, SRC the fixed checkout with its model runtime, PY the Python executable from the accepted deployment. Use the existing live account limit of 20 across all writers and readers. Verify the input admission checksum from the new-source protocol, the source commit, the new run ID and the absence of an existing run. Preserve interrupted runs for resumption. Never use a fresh ID as an unreported reroll.

```sh
cd "$SRC"
MODE=discovery-base
RUN=iter042-plain120-v1
PANEL=fresh120-discovery-v1
"$PY" -B -m unittest discover -s tests -p test_prospective.py
"$PY" -B -m research_protocol.materialize "$ROOT" "$MODE" --indexed
cd "$ROOT/code/$RUN"
"$PY" -B -u run.py start --dataset "$ROOT/datasets/$PANEL" --workspace "$ROOT/lab" --run "$RUN" --config profiles/final.json --foreground
cd "$SRC"
"$PY" -B -m research_protocol.prospective "$ROOT" "$MODE" --archives
"$PY" -B -u -m research_protocol.assessment "$ROOT" "$RUN"
```

The preflight validates the stored registration, the archived V38 prompt and configuration, rendering on every input, a synthetic 2+2 trial, a no-change replay and resistance to checksum corruption. The postflight independently reconstructs the messages from each source and the actual normalized brief, validates every attempt chain, the submitted text and the archive. It may also be run without `--archives` on the completed cohort during measurement for a separate provisional receipt. The historical screen is shared with the production code except for the explicit label and cap exceptions. Program checks do not certify factual correctness or realism.
