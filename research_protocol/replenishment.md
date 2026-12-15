# New-source control and colleague handover

This development comparison was specified after seeing full V42 and V43, the three sets of 120, 107 and 120 writing outcomes and the preliminary lengths from the fixed-brief study. The mechanism behind the V38 versus V2 trade-off remains uncertain. V38 and V42 put less emphasis on how the source actually uses words, sentences and notation. The older V2 output was closer on average in window topology, but a number of processes changed at once. The longer linked-material prompt in V43 improved some measures of content and the two directed TTS divergences on shared parents, while losing thirteen short English tasks and worsening indexed shuffle. We want to see whether a short, concrete handover can convey both the problem and its conventions.

Use all of [refresh240-development-v1](fresh-input.md) with its locked roles. This is separate from the 120 discovery and 480 confirmation groups. Do not recruit replacements. On all 240 inputs compare the same author messages, delivery, original word count hint, settings, per-stage limits, screening and language handling. The digest ordering of first requests uses the canonical list of refresh240-v1 and the source ID in both arms. Use the same single account lock, [transport limits](transport-limits.md) and asynchronous scheduling. Prepare all messages and test recovery before release. Both arms generate both stages anew.

| Mode | Run | First call |
|---|---|---|
| refresh-base | iter051-plain240-v2 | V38 and V42 unchanged |
| refresh-colleague | iter052-colleague240-v1 | Handover in two paragraphs with a soft quarter-length cue, matter-specific evidence and a profile of writing conventions |

Version 1 of V51 stopped in the reservation check before any live request. Preflight had overwritten the panel with discovery-120. Keep its private checkout and receipt. Resolve the panel once and use V51 v2 with the same template, configuration and registered 240 sources. V52 had no prior checkout.

The latter uses [colleague.json](colleague.json). It changes several elements of a single first-stage request. A positive effect estimates a bundle, not a pure effect of register. A request to describe conventions can strengthen irrelevant style cues or cause the author to quote the source. It may leave insufficient working material or impose a generic genre. Check these predictions with direct overlap, language, length, participation, marker and task audits. No separate invitation to reproduce a particular person's voice. The writer does not see H or an exemplar. No reranking, metric feedback or retries for quality. Inspect admission and the span of evidence before trying to explain apparent gains. Test shorter inputs explicitly by the original five strata.

The primary contrast is the joint reduction in all three main measures on balanced common whole documents. Preserve all original calculations. Report the two directed KLs, W1, signed shift, paired and indexed shuffle, both common grids and 5000 stratified parent draws for whole texts and all segments. Favor further work if all three move together with stable signs, the directed discrepancies contract, accuracy and independence hold up and neither content nor coverage sacrifices a language. Evaluate the joint criterion against the eligible benchmarks under both selections. Do not promote a single good subgroup, missingness-driven improvement or an isolated TTS asymmetry. This design does not select variants on held-out detector performance. Time-dependent effects remain possible.

```sh
# For each assigned MODE and matching RUN, in the clean pinned checkout
"$PY" -B -m unittest discover -s tests -p test_replenishment.py
"$PY" -B -m research_protocol.materialize "$ROOT" "$MODE" --indexed
cd "$ROOT/code/$RUN"
"$PY" -B -u run.py start --dataset "$ROOT/datasets/refresh240-development-v1" --workspace "$ROOT/lab" --run "$RUN" --config profiles/final.json --foreground
cd "$SRC"
"$PY" -B -m research_protocol.replenishment "$ROOT" "$MODE" --archives
"$PY" -B -u -m research_protocol.assessment "$ROOT" "$RUN"

# After both verified releases
set -- iter051-plain240-v2 iter052-colleague240-v1
"$PY" -B -u -m research_protocol.paired_grid "$ROOT" grid52-v1 "$@"
"$PY" -B -u -m research_protocol.independence "$ROOT" independence52-v1 "$@" --archives
"$PY" -B -u -m research_protocol.joint_support "$ROOT" refresh52-v1 "$@"
"$PY" -B -u -m research_protocol.cue_transfer "$ROOT" refresh52 "$@"
```
