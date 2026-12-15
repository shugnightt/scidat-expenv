# A specialist instruction on identical working notes

## Question and design

Can a writer develop a subject in its actual communicative setting while retaining the distinction between observations and interpretation? A self-contained brief can repair an impossible assignment but could induce a generic discussion of the supplied evidence. A system instruction giving the writer responsibility for a situated document could preserve purpose and subject-specific language. It could also produce more elaborate prose, invented work or more copying. This is a new exploratory contrast on the reused bilingual development panel. It is not a confirmation on new sources.

Two contrasts are registered before generation. Both involve the entire 60-source panel. The original source documents are hidden from the writer. Compare `specialist-request` against the original plain low writer, and `specialist-evidence` against the corresponding self-contained brief writer. Recover the exact first-stage requests and responses from the producing archives, including the first-stage exclusion in the latter. The writer user message, model, 65,536 token cap, low reasoning, deadline, seed and all transport parameters are unchanged. Only the system string is replaced. Do not retry semantic failures. Record every attempt, refusal, technical failure, exclusion, language, official member and length. Keep one global 20-request ceiling across studies.

The main outcome is the vector of three decreases on common official parents for complete texts. Report signed shift and compare absolute magnitude, KL_TTS on the same 12-bin grid with alpha 0.5 and median indexed KL_shuffle. Also retain autonomous grids, both directions, W1, paired shuffle, scope-specific coverage, and the complete SaT segment release. Use the paired-grid procedure with 5,000 stratified parent draws for each contrast, both languages together and separately. In a separate four-way analysis use a single balanced intersection. Record differences across all four conditions, without attributing differences in generation dates to the new instruction. Historical repeats give context only.

An effect in only one brief family is exploratory evidence of dependence on the brief. If the point estimate improves all three in both, examine independent replication and compare on the measured external registry. A loss of topic, task, coverage or independent authorship argues against adoption even with lower scores. Check overlap of at least 10 and 50 consecutive words and within-output repetition, suspicious formatting and task suitability separately. Keep the trial available as a negative result if warranted. Sampling uncertainty is conditional on the actual model responses.

## Execution

Run on the research server in a clean checkout after the 2+2 deployment acceptance. ROOT is the private study workspace, SRC the clean checkout, PY the absolute interpreter path. Only materialize an unused study ID. Source and target snapshots, settings, control ZIPs and synthetic replay are checked before any production call. The private implementation commits inherit the source owner. Do not use any of the retired queue markers.

```sh
cd "$SRC"
"$PY" -B -m unittest discover -s tests -p test_writer_trial.py
export SCIDAT_PARENT_WORKSPACE="$ROOT/lab"
for MODE in specialist-request specialist-evidence; do
  "$PY" -B -m research_protocol.materialize "$ROOT" "$MODE" --indexed || exit 1
done
```

Per row, start once, use the standard resume path only for interrupted production and verify all stages before the contrast.

| MODE | RUN | CONTROL | GRID |
|---|---|---|---|
| specialist-request | iter040-specialist-request60-v2 | iter037b-plain-low60-v1 | grid40-v1 |
| specialist-evidence | iter041-specialist-evidence60-v1 | iter039-evidence60-v1 | grid41-v1 |

```sh
cd "$ROOT/code/$RUN"
"$PY" -B -u run.py start --dataset "$ROOT/datasets/study60-continuation-v1" --workspace "$ROOT/lab" --run "$RUN" --config profiles/final.json --foreground
cd "$SRC"
"$PY" -B -m research_protocol.writer_trial "$ROOT" "$MODE" --archives
"$PY" -B -m research_protocol.independence "$ROOT" "independence-$GRID" "$CONTROL" "$RUN" --archives
"$PY" -B -m research_protocol.assessment "$ROOT" "$RUN"
"$PY" -B -m research_protocol.paired_grid "$ROOT" "$GRID" "$CONTROL" "$RUN"
```

Use `assessment --whole-only` and `paired_grid --formats whole` for early checked whole results. Finish the segment step under the same plan. In all four arms use the same parent IDs for the joint analysis with study name `grid-four41-v1` and arm order V37b, V40, V39, V41. Store the frozen results on the server.

The initial V40 checkout (suffix v1) failed to import during preflight before production. It is reserved. The v2 checkout delays importing the verification module until the first actual lookup. The scientific condition and assigned roster remain unchanged.

## Additional appraisal fixed before requesting reader judgements

Use `writer-review-40-41-v1` after both whole releases and the writer audits. The control evidence comes from `cross-order-37b-39-v1` and `vote-sensitivity-v1`, including all structurally incomplete decisions and all original attempts. Rate every submitted new G with its H in both orientations using the original bilingual reader. The 119 available pairs require 238 readings. No rerolls for a short response, lost quotation, disagreement or negative decision. Retain all 60 assigned sources in the bounds on the effect. Each parent has two binary votes, not two independent observations.

Report the two within-brief changes in the numbers of parents with 0, 1 or 2 supporting votes. Check the same topic, combined topic and task, and a one-sided or bilateral flag for new observations in G. The last is a warning, not a proof of fabrication. Keep strict evidence with both contiguous 5–18 word quotations as the primary rubric. Also report literal anchors without length checks, parsed records, and a separate sensitivity based on the three categorical judgements alone. Preserve missing data at each level. The same model family wrote the documents. This appraisal cannot substitute for independent human assessment.

```sh
"$PY" -B -m unittest discover -s tests -p test_writer_review.py
"$PY" -B -m research_protocol.writer_review "$ROOT" verify
"$PY" -B -u -m research_protocol.writer_review "$ROOT" read
"$PY" -B -m research_protocol.writer_review "$ROOT" report
```

## Joint contrast on the common four-arm support

After the four-way grids are complete, run `"$PY" -B -m research_protocol.factorial "$ROOT" whole` and the same command with `segments`. Use the same signed control minus intervention convention and the same draws across all cells. Also report the change in writer gain from request to evidence, and the number of draws that improve all three metrics in both brief families. For this interaction positive means a greater reduction under evidence. The mean is the average of two changes in scores. It does not evaluate a corpus assembled by mixing methods. The signed shift is additional. Reproduce the first within-family comparison in the common grid as a cross-check. Do not equate this nonrandomized interaction with a causal estimate across different time periods.
