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

## Three discovery arms on the same roster

Fixed without consulting any production text, judgment or measure from these 120 documents. V42 production may already be in progress. Deploy the two additions independently. No change to V42. In each language the initial system message, situation, request format, profile paragraph, full source insertion, generation settings and complete second-stage templates stay identical. Only the instruction on preparing the content of the assignment changes. Both stages are sampled afresh. Digest-based initial scheduling is unchanged.

| Mode | Run | First-stage messages | Comparison |
|---|---|---|---|
| discovery-base | iter042-plain120-v1 | original commission | V38 procedure |
| discovery-materials | iter043-materials120-v1 | materials.json | V43 versus V42 |
| discovery-task | iter044-task120-v1 | task_only.json | V44 versus V42 |

The V43 treatment appends one specification to the original content clause. Give the writer usable observations, linked conditions and provenance, grounded terms and notation as appropriate for the actual task. Ask for no finished prose, list of mandatory tokens, new measurements, prescribed conclusions, or fixed paper form. Working from concrete relationships may preserve the original type of work, encourage consistent reference to objects and support a less generic discussion. A loss of independent authorship, an increase in unsupported assertions or demand for missing sources, or departure from the communicative purpose would weaken the case for this addition. More extensive notes may also fail the historical cap.

The V44 comparator replaces the content clause with a request for the specific task alone within the subject and setting, without transmitting evidence from the source. It may preserve independence but fail at narrow empirical tasks. A loss of task fidelity, especially when a text presents original work, argues against applying a task-only method across the board. The actual task can change with the first-stage model output. This comparison tests the effect of the procedure, not the deletion of one fixed field from an identical realized assignment. Check the realized contrast. A writer may use general knowledge in any condition.

Report the following for all arms, without excluding unusual outcomes.

1. Account for all 120 assignments in each arm, length, request failures, compactness screen, refusal, copy and repeat spans, generated status, measurement and segment coverage. Retain the original linguistic and scientific checks. Diagnose content length, repeated reference to domain terms and transfer of source-supported numerical and attribution cues. Do not equate exact matching with factuality.
2. Use one balanced intersection with V42 first for the primary exploratory comparison, study `grid-discovery44-v1`. Record every arm's autonomous result plus the common-grid and adaptive-grid procedures. Pairwise intersections are secondary checks for losses. Always include signed shift, both directions of KL, W1, indexed shuffle and paired shuffle when defined. Use all SaT segments and the parent resampling of the same observational units. No segment-only ranking to override a whole-text loss.
3. On whole documents, compare the number of strict three-way wins against the archived external sets. Repeat the matched-language joint-support diagnostic with both selections, study `discovery-44-v1`. Count all improved and deteriorated rows. Conditions are compared jointly on their respective empirical samples. Use the same frozen diagnostic fits for the [cue comparison](cue-transfer.md) with ID `discovery-44`.
4. Read paired documents in both orientations under the same rubric. Separate strict evidence and available categorical votes. Distinguish purpose from topic, flags from verified factual error, and loss of sensitive assessments from improvement. Check any refusal, large copy or deceptive assertion directly before recommending a method. A reader from the writer family has common failure modes.
5. The discovery panel can eliminate weak proposals and motivate an independent experiment. A direction worth a direct confirmation should improve strict wins consistently across both external selections or show a simultaneous improvement of all three over V42 without serious deterioration in coverage, scope-specific distances, purpose or independence. Gains that depend on the bins or a small number of cases require investigation, not a declaration of success. Keep alternative explanations, including the calendar time of each batch. A joint loss will prompt a change in mechanism. Freeze any confirmation rule and alternatives separately before using the 480.

Repeat the baseline execution block with each MODE and RUN. For the common analysis set A, B and C to V42, V43 and V44 run names respectively and retain the same order.

```sh
"$PY" -B -m research_protocol.independence "$ROOT" independence-discovery44-v1 "$A" "$B" "$C" --archives
"$PY" -B -m research_protocol.paired_grid "$ROOT" grid-discovery44-v1 "$A" "$B" "$C"
"$PY" -B -m research_protocol.joint_support "$ROOT" discovery-44-v1 "$A" "$B" "$C"
"$PY" -B -m research_protocol.cue_transfer "$ROOT" discovery-44 "$A" "$B" "$C"
```

## Reading design for V42–44

Study `discovery-reading-44-v1` is separate from the generation and metric outputs. After all three cohorts are closed, use the unchanged bilingual rubric in purpose.json, the original reader configuration and both text orders for **every** accepted article before measurement attrition. Reconstruct the actual payloads and bind the plan to every attempted parent, first-stage check and both texts via `prospective.audit`. In each of ten assigned strata, six start with each order, determined before handling missing articles by sorting the digest of the study ID, "order" and the source ID. The same choice applies across arms. Interleave both orientations and conditions by an independent digest of study ID, run, source and orientation. The reader sees just the full anonymous pair. At most 720 readings with the shared concurrency limit of 20, no retries based on output content. Hold the original transport records. A final audit requires the verified parent archives.

On the shared six readings, count 0, 1 or 2 positive judgments per method for the narrow subject, subject and compatible purpose together, possible gaps in reported observations on each side, and unknown gap. Use exact source quotations of 5–18 whitespace tokens for the strict outcome. Also retain valid quotations regardless of length, schema-conformant answers and standalone categorical votes as separate sensitivity analyses. For each arm report the 2×2 orientation table ordered as (H first, G first) = 00, 01, 10, 11. For each pair of methods also report all four available readings and worst-case bounds for missing decisions on all assigned sources. Votes are correlated within sources. Sign tests use differences of the two totals per source and are exploratory. This is a same-family automated reader. Neither an unverified vote nor a quoted substring authenticates a factual claim.

```sh
"$PY" -B -m unittest discover -s tests -p test_discovery_reading.py
"$PY" -B -m research_protocol.discovery_reading "$ROOT" check --mode discovery-base
"$PY" -B -m research_protocol.discovery_reading "$ROOT" prepare
"$PY" -B -u -m research_protocol.discovery_reading "$ROOT" read
"$PY" -B -m research_protocol.discovery_reading "$ROOT" final
```

Only `read` may contact the configured model. `report` reconstructs and seals the reading analysis from existing responses. Run `final` after the three prospective archive checks. It repeats that reconstruction offline and links the archive evidence.

## Recovery during discovery

The V43 client waited for name resolution with 119 of 120 jobs complete. Preserve both generation sessions, including the first session's last recorded counters. A new process with the very same source tree, configuration and working directory used the standard resume path. Exactly one journal entry remained at `started`. The client cannot infer billing or remote execution solely from that state. Never issue an extra request while the original worker might still be running. Reusing the request on an interrupted stage is a transport recovery. Treating an unwanted response as interrupted is forbidden.

Audit v2 writes to `assessment/prospective-v2` and does not change generation or measurement. For this one run only, it requires the private pre-interruption proof `day15/interrupt43.json` and its independently recorded SHA-256 in `day15/interrupt43.sha256`. Compare the snapshot and every original request and attempt, check that the only pending item was the first attempt for one article, and require exactly one new attempt on that stage in a later process. Reject changes and ambiguous overlaps. Preserve prior checks under v1. Use v2 consistently to verify all three archives and their readings. The first launch guard expected one session, so it stopped without issuing the next batch. Use the v2 audit before starting V44.

For stalled generation first identify the live process, lock, open responses, last progress and pending checkpoints. A long active response may be valid. A socket timeout does not cover every part of name resolution. Use the documented retry queue for failed requests and retain failed attempts. If a single client is verifiably stuck before sending, keep a separate receipt, stop that client only after rechecking identity and active work, verify release of the lock and resume with the unchanged launch command. Never count an inactive process's last counters as live work.
