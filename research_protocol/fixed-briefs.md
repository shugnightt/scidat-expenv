# Conditional writer study, V45–48

## Motivation and limits

Earlier pilots changed several components together. In a separate sample of 128 RU and 128 EN pairs, the V38 method showed less reuse of word forms in short spans, higher windowed intrinsic dimension and greater sensitivity to synonym perturbations in G than in H. This does not establish that the same property explains both gaps. Changing the system role alone had weak and inconsistent effects in the smaller pilot. Giving more detail to the first model also lost short EN commissions at the compactness screen in V43. This study was chosen after learning of those losses and before evaluating V42–44 metric or reading outcomes. Use the complete V42 working materials. No further first-stage claims, no custom subset.

One hypothesis is that an explicit word count encourages the author to expand the request beyond the available evidence. Removing it may reduce generic exposition, or may lead to thin answers and a larger change under perturbation. A different hypothesis is that reasoning in terms of particular entities, comparisons and changes supports coherent explanations, naturally brings back terms across sentences and reduces generic assertions. It could also lead to repetitive prose or distort the purpose of requests that call for other kinds of writing. Test both separately and together. Reusing the same working materials isolates changes in authorship conditional on the realized briefs. Each author receives exactly one invitation per assigned source and condition, subject only to infrastructure retries.

## Registered design

Use all 120 V42 assignments including every article before any measurement or segment loss. Freeze the original first-stage wire payload and **actual** response. Require the V42 archive and prospective-v2 final audit. Copy only verified first-stage evidence as provenance. No additional author access to H. Keep the original API options and client-side cap of 20 across all active generations and readings. Keep the delivery message, output handling, work assignment and order of source dispatch. Leave text unedited. Only two possible changes are specified.

* Remove the complete original approximate-length sentence and its separator. This changes neither the brief nor any length suggestion already present in the brief.
* Append exactly one [instruction](continuity.json) to the system message. It asks for consistent use of the objects of reasoning. No lexical frequency, count of sections or format target.

| Version | Mode | Approximate word count | Extra instruction | Study ID |
|---|---|---|---|---|
| V42 | discovery-base | yes | no | iter042-plain120-v1 |
| V45 | hint-absent | no | no | iter045-open120-v2 |
| V46 | continuity | yes | yes | iter046-linked120-v1 |
| V47 | open-continuity | no | yes | iter047-open-linked120-v1 |
| V48 | writer-repeat | yes | no | iter048-author-repeat120-v1 |

V48 is one new writer sample on the exact V42 article requests, including the same requested seed. Report the fraction of identical completions. No second choice among repetitions. It is not a new sample of documents or an estimate of all sources of variability. To distribute the baseline in time, issue the four new batches in the order V45, V46, V48, V47. The asynchronous service and batch order leave calendar drift as a competing explanation. After a technical stop retain every attempt, diagnose and resume the same case when possible. A material change requires a new run.

## Analysis

In `grid-fixed48-v1` use the order V42, V45, V46, V47, V48. Compute the full procedure on whole documents, then all released segments retaining parent-level resampling. Use the single balanced intersection, all autonomous runs and the common and varying grids in [paired-grid](paired-grid.md). Show ALL, RU and EN. Primary family of exploratory contrasts: V45, V46 and V47 each against V42, and all three against V48 on exactly the same data. The main effect of omitting the hint is the mean of the V42 to V45 and V46 to V47 reductions. The main effect of the additional instruction averages V42 to V46 and V45 to V47. Calculate the difference of these last two reductions and repeat the main effects with V48 as the control. Never combine multiple author samples into a preferred condition or treat them as independent sources.

For each alternative require separate strict three-way improvements over **both** controls before interpreting a gain over the original writer, and report how often that occurs in the same 5000 stratified parent draws. Show sign, variation in signed shifts, both KL directions, W1, paired shuffle, absolute values and external wins under both selections. Check changes of segment mix separately. Compare the language-specific trained simple features using the frozen V2 and V37b fits, in particular local diversity and between-block overlap. The original [discovery criteria](prospective.md) govern any move to an independent confirmation. An improvement against external corpora is considered even when the internal contrast has low power. Check missingness, repeated passages, source overlap, empty or inappropriate replies and preservation of purpose separately. No length-based exclusions. These are exploratory comparisons. Text quality and detector utility are separate from the metric contrasts.

## Replay

Use the verified model runtime in a clean checkout. Set SCIDAT_PARENT_WORKSPACE to ROOT/lab. Repeat for the registered MODE and RUN pairs. Materialization validates the archived parent, all 120 writer requests, an offline two-per-language fixture, resumption and checksum failure. Never overwrite an existing checkout to retry a preflight.

```sh
"$PY" -B -m unittest discover -s tests -p test_fixed_briefs.py
"$PY" -B -m research_protocol.materialize "$ROOT" "$MODE" --indexed
cd "$ROOT/code/$RUN"
"$PY" -B -u run.py start --dataset "$ROOT/datasets/fresh120-discovery-v1" --workspace "$ROOT/lab" --run "$RUN" --config profiles/final.json --foreground
cd "$SRC"
"$PY" -B -m research_protocol.fixed_briefs "$ROOT" "$MODE" --archives
"$PY" -B -u -m research_protocol.assessment "$ROOT" "$RUN"
```

A preliminary receipt may be generated without `--archives` after the cohort closes. It cannot certify the release. The full audit checks equality with that receipt if present. Verified measurement reuse from V42 is permitted only through the standard checkpoint dependency checks. Compare whole H by all text and metric fields and segment H by text and position as prescribed by the grid study.

```sh
set -- iter042-plain120-v1 iter045-open120-v2 iter046-linked120-v1 iter047-open-linked120-v1 iter048-author-repeat120-v1
"$PY" -B -m research_protocol.independence "$ROOT" independence-fixed48-v1 "$@" --archives
"$PY" -B -m research_protocol.paired_grid "$ROOT" grid-fixed48-v1 "$@"
"$PY" -B -m research_protocol.joint_support "$ROOT" fixed48-v1 "$@"
"$PY" -B -m research_protocol.cue_transfer "$ROOT" fixed48 "$@"
```

## Operational amendment before any new writer call

All four new arms use [idle60-v1](transport-limits.md), the user-requested execution bound. The original passive preparation job was withdrawn before creating any of their checkouts. Preserve the V42 provider request exactly in V48. The earlier baseline used the original transport. Report the two baselines separately as planned. No writer outcome was examined to choose this change.

After each grid finishes separately, run `python -B -m research_protocol.fixed_effects "$ROOT" whole` and the corresponding `segments` command using the same interpreter. The interaction is the extra reduction from continuity when the hint is absent. Equivalently, it is the extra reduction from hint removal under continuity. Establish joint improvement in a single draw by testing both control contrasts and comparing against the per-draw minimum for each component. The program also independently checks the marginal counts and intervals previously stored for each comparison with V42.

### Preflight repair

The V45 v1 preflight stopped before any production call. The derived screening module had applied label normalization and the compact unlabelled admission exception twice in the independent parent check. The archived V42 screen itself reproduces on all 120. Preserve the failed checkout. V45 v2 and the three unstarted arms keep the live screen under a separate module name, and run the reference reconstruction against the unmodified parser. Check the stored bounds, not just the pass flags. The only change to the registered V45 assignment is its ID.
