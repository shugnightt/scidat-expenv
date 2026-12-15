# Two ways to supply the missing context (V58, V59)

## Question and evidence at registration

Can we improve the *joint* performance of a complete corpus by changing who sees which information? Individual prompt refinements had little consistent advantage over the two realizations on the same V42 tasks. Giving a writer verbatim extracts from its own human counterpart increased the risk of long matches. In a separate observational study of LLMTrace, a machine revision of a machine draft was associated with lower indexed shuffle in three language/genre groups, yet both directed TTS divergences could increase. Very few of these texts were long. The parent of the present study, V51, had 240 complete deliveries when these interventions were designed. Its three-metric results were still being measured. None of the 480 confirmation originals is available for selection.

[LLMTrace](https://arxiv.org/html/2509.21269v2#S4) motivates studying the writing process as well as model choice. [RARR](https://aclanthology.org/2023.acl-long.910/) revises content with newly retrieved evidence. Here the reference is an existing related document, which cannot verify every claim. [Experiments on style imitation](https://arxiv.org/abs/2509.24930) and [cross-genre results](https://arxiv.org/abs/2509.14543) motivate testing what a separate example conveys. We do not infer that either procedure reduces the three metrics, preserves factual support or helps training. No request imitates a named individual.

## Registered population and interventions

Use every V51 assignment on refresh240-development-v1. Pair by original ID, full document hash, language, length quintile and group. Start from the exact V51 prompts and replies. The archived V51 output is the control for both. V52 and V53 are other experiments, not extra controls to choose among. No extra sampling of this panel, replacements, choosing drafts or selecting a winner by document. These are exploratory intervention tests on the same 240 subjects. The reference material in V58 is new. It does not make the target sample independent.

* V58, reference-work. Reuse the exact V51 assignment. Introduce one entire independently sampled, same-language work between the original request with its word hint and its unchanged delivery requirement. Keep the system message. The example is illustrative only. Never provide the writer the original counterpart or the V51 response. Allocate the [disjoint screened examples](fresh-input.md) by fixed random rank within language, length quintile and train/validation/internal test role. Each example is used once across the 240, never as a target. Match on length groups and language only, not subject or measured quality. A second implementation recomputes each partner by counting predecessors. This may convey conventions of argument or style, but can distract, introduce irrelevant facts, transfer formal defects, or directly copy prose.
* V59, refereed. Give a separate referee H, the actual V51 task and complete V51 machine draft to check specific factual assertions, unsupported attributions of work and lost qualifications. Return notes in the referee's own words. Retain the original admissibility check on the intermediate message. Provide the publishing writer the comments, prior task, word hint, complete machine draft and ordinary delivery requirement. The writer has no direct access to H. This is a new revision of a machine-authored work. The quantity of carried-over machine text is a separate outcome. The same model in both roles may preserve its own unsupported assumptions, repeat material or incorrectly treat H as an exhaustive source. This trial includes both the extra computation and a different form of instruction. It cannot identify either in isolation.

Every protocol retains the registered 20-request global limit, slot-retaining retries with deadlines for missing output, low effort, seed 42, budget of 65,536 tokens for a final author, complete histories and the native full-document and SaT segment release. Route-specific evidence, replies, archives and checksums remain private. All real requests must exactly match their independently reconstructed payloads, with all eligible responses preserved. A preflight preview can use the completed V51 generation while the archive is being calculated. It cannot certify or start production. Both production preflights require the verified control archive and audit.

## Outcomes and decision rule

1. For each intervention vs V51, independently intersect available authors and all officially eligible balanced originals. Also use a three-way grid to isolate changes in membership. Report all assigned, complete, lost, eligible and split-specific counts. No observations removed on the basis of text statistics or overlap. Report full texts as primary and all emitted segments separately, clustered by the original. Never equate segments with independent articles.
2. On each matched panel, require strict simultaneous reductions of KL_TTS on the common grid, absolute signed shift magnitude and the ordinary indexed shuffle score on the same draw. Keep the signed shift, forward and reverse KL, paired shuffle, W1, native and recomputed cuts. Use both languages separately and together. Use 5,000 paired parent resamples stratified by language and input-length quintile. A leading candidate needs point improvements and at least 90% joint wins on the full pooled comparison for both fixed and re-estimated common cuts, no increase of W1 in either language, and evidence in both external draws. This is a prospective escalation criterion for these two exploratory arms, not a significance threshold or a redefinition of the overall research objective. Show marginal and partial gains even when it fails. No promotion on a lucky grid or accidental loss of data. Include segment sensitivity to the human measurement for the paired grids.
3. Compare directly with both external selections using joint_support at the actual shared sample size and show the separate long scientific controls using domain_support. Do not select or refit on their ranks. Require a larger mean number of strict joint victories against eligible benchmarks than V51 in each selection to describe a gain across those sets. Name individual wins and losses and report coverage.
4. For every delivered work count exact matches to H, to the brief, to the draft and to the relevant auxiliary input at 8, 10, 20 and 50 words. Report absolute matches and coverage in G. Compare V58 matches to the assigned exemplar against V51 matches to that same work. Record exact paths H→review→G. Inspect long and factually specific cases before substantive conclusions. Numbers absent from task and H are clues, not proven fabrication. Check repetitions, median length, task continuity, delivery artifacts and downstream transfer separately. A gain explained by source copying, dilution, availability or artifact amplification cannot justify a corpus claim.

## Commands

```sh
"$PY" -B -m unittest discover -s tests -p test_workshop.py
for arm in reference-work refereed; do
    "$PY" -B -m research_protocol.workshop_audit "$ROOT" "$arm" --preview
    "$PY" -B -m research_protocol.materialize "$ROOT" "$arm" --indexed
done
# For each arm use its own materialized code directory and RUN from workshop.ARMS.
cd "$ROOT/code/$RUN"
"$PY" -B -u run.py start --dataset "$ROOT/datasets/refresh240-development-v1" --workspace "$ROOT/lab" --run "$RUN" --config profiles/final.json --foreground
cd "$SRC"
"$PY" -B -u -m research_protocol.workshop_audit "$ROOT" "$arm" --archives
"$PY" -B -u -m research_protocol.assessment "$ROOT" "$RUN"
# Append the specific new RUN to the control below. Use distinct study IDs.
set -- iter051-plain240-v2 "$RUN"
"$PY" -B -m research_protocol.paired_grid "$ROOT" "$grid" "$@"
"$PY" -B -m research_protocol.joint_support "$ROOT" "$study" "$@"
"$PY" -B -m research_protocol.domain_support "$ROOT" "$study"
"$PY" -B -m research_protocol.participation "$ROOT" "$study" "$@"
"$PY" -B -m research_protocol.segment_remeasurement "$ROOT" "$grid"
```
