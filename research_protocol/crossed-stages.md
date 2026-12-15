# Which stage accounts for the V2 and V38 trade-off?

Development protocol for the second 240-source panel. Designed after the whole results of V42–44 and the first V45 segment counts. There is a large difference in the response to lexical changes between the two historical methods, alongside better similarity in window dimension under V2. V2 and V38 used different model settings, user messages, system roles, writer length units and inputs. A small asymmetry of the two TTS divergences can conceal a large gap between H and G. The V44 task without working material worsened that gap on English. A new small adjustment to delivery or sampling alone is unlikely to explain this pattern.

## Treatment and controls

Use exactly the 240 assigned groups of [refresh240-development-v1](replenishment.md) in all four cells. Review earlier failures, including the rejected V51 v1 preflight. The 480 confirmation groups stay out. Hold settings at the V51 values including low reasoning in both stages, seed 42, writer cap 65536, the same writer deadline, the common account limit and transport rules. Use the same admission procedure and digest order as V51. Use the original **messages** of V2 and V38 in each corresponding stage, with full original placeholders, labels, language of instruction, roles and delivery. V2 was historically run with max reasoning and 32768. V53 is a controlled comparison of templates, not a replication of all V2 conditions. No rewriting the intermediate note to help the other writer interpret it. The V38 author may receive a synopsis instead of a commission. The V2 author may receive a request rather than the synopsis described by its prompt. Treatment effects include this possible mismatch.

| New ID | Stage 1 | Stage 2 | Mode |
|---|---|---|---|
| iter051-plain240-v2 | Fresh V38 task | V38 | refresh-base |
| iter053-outline240-v1 | Fresh V2 notes | V2 | notes-detailed |
| iter054-notes-task240-v1 | Exact V53 notes | V38 | notes-plain |
| iter055-task-detailed240-v1 | Exact V51 task | V2 | task-detailed |

V52 remains a separate treatment outside this factorial comparison. V51 and V53 generate both stages, V54 and V55 inherit only the complete first-stage histories with their parent ZIPs and checksums. Missing or excluded briefs cannot be replaced. Retain all reasons, including failed attempts. Use all registered replies and only the permitted automatic transport retries. Conditional writer generation for V54 and V55 can start as soon as the relevant parent is certified and the common account is available. The final contrast is on all four cells. Time-dependent effects and variability of the first-stage model are limitations.

## Interpretation

The strongest result would be lower KL_TTS, absolute signed shift and indexed shuffle simultaneously for one crossed procedure relative to *each* of the two diagonal cells, on the very same whole-document parents. Compute this conjunction jointly for the point and the 5000 stratified paired parent draws, with both shared fixed and redrawn range and the usual autonomous reports. Also give individual gaps, directions, paired shuffle, signed shifts and W1 within each language and overall. Repeat for the complete SaT outputs without choosing a subset of segments or mixing formats. For all four use the registered external comparisons and both selections, on the same supported groups. Evaluate lost groups, length, words in common, repeats, non-delivery, evidence of purpose and nuisance cues. Do not select by the most favorable replications, test detector results or agreement with one external corpus.

Mechanistic secondary question: on common documents, does the first-stage synopsis move W1 and both directed TTS divergences down at both writers, or is the change tied to the detailed writer? Does the task or the plain writer separately reduce absolute shift? Compare each simple effect, the mean of the two simple effects and their difference. Same-direction effects across writers, languages and units would motivate targeting one stage. If the diagonal trade-off fails to recur under matched settings, focus on effort, length or cohort rather than assigning the historical gain to one template. If the mismatch between stages dominates, assess the compatibility of the information with the requested action before further generation. A low observed KL_TTS by itself is insufficient.

## Run

In separate clean checkouts use the [V51 preparation and release procedure](replenishment.md) with the modes and IDs above. For V53–55, substitute `research_protocol.stage_trial` for `research_protocol.replenishment` in the archive and generation-only audit commands. Preserve all original receipts, raw responses and evidence only inside the server.

```sh
"$PY" -B -m unittest discover -s tests -p test_stage_design.py
"$PY" -B -m research_protocol.materialize "$ROOT" "$MODE" --indexed
cd "$ROOT/code/$RUN"
"$PY" -B -u run.py start --dataset "$ROOT/datasets/refresh240-development-v1" --workspace "$ROOT/lab" --run "$RUN" --config profiles/final.json --foreground
cd "$SRC"
"$PY" -B -m research_protocol.stage_trial "$ROOT" "$MODE" --archives
"$PY" -B -u -m research_protocol.assessment "$ROOT" "$RUN"

set -- iter051-plain240-v2 iter053-outline240-v1 iter054-notes-task240-v1 iter055-task-detailed240-v1
"$PY" -B -m research_protocol.paired_grid "$ROOT" grid-stages55-v1 "$@"
"$PY" -B -m research_protocol.independence "$ROOT" independence55-v1 "$@" --archives
"$PY" -B -m research_protocol.participation "$ROOT" stages55-v1 "$@"
"$PY" -B -m research_protocol.joint_support "$ROOT" stages55-v1 "$@"
"$PY" -B -m research_protocol.cue_transfer "$ROOT" stages55 "$@"
```

### Registered contrasts

After each paired grid run, use `"$PY" -B -m research_protocol.stage_effects "$ROOT" whole` or replace whole with segments. Retain the same parent indices, draw weights, numeric arrays and scored outcomes. Reconstruct only the missing directed TTS divergences and check their absolute difference for every arm and draw. Positive effects indicate a reduction from the plain assignment to the synopsis, or from the plain to the detailed writer. Interaction is the additional reduction from using notes when the writer is detailed. The column for signed shift is a signed difference, with no preferred direction. The two diagonal controls must be beaten in the very same draw and for all three primary measures. A change in the human or generated assignment or mixed metric signature invalidates the contrast. Output is stored in `assessment/stage-effects-55-v1` on the server. Original grid summaries retain native estimates and the whole-text paired shuffle.
