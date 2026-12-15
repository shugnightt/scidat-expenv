# V56. Synthesis of two separately generated complete drafts

The writing process changes. The model first reads the entire human document and supplies a working brief. Two separate calls receive exactly that brief and the same request, without the original. A final editor gets the same brief and both machine texts. The editor can use either, both or neither for exposition, while checking their claims against the assignment. A claim present in both drafts is not thereby supported. There is no judgment call, ranking or selection between completions outside the model. The only delivered article is the entire single editorial response.

The [LLMTrace Update method](https://aclanthology.org/2026.findings-emnlp.1951.pdf#page=18) takes a machine text for further generation. The [Self-MoA study](https://arxiv.org/abs/2502.00674) motivates checking synthesis across outputs from one model. Those experiments do not establish this effect in bilingual long documents, nor is this procedure an exact reproduction of either. The question is whether access to different developments of a task enables more substantive use of material with fewer unsupported additions while improving all three distributional measures. Plausible alternatives include averaging into more generic prose, adopting a first draft almost intact, amplifying fabricated detail, and making regularized language and typography even more detectable.

## Scope

All 120 assigned sources of fresh120-discovery-v1 have two completed drafts from V42 and V48. Their exact inputs, settings, outputs and the arms' aggregate performance were known at design time. These are familiar development sources. V48 reused the exact original first stage. Same seed and prompts, varying service time, no claim of independent random seeds. Do not select particular examples, require differences between answers or remove examples by their measurements. The main effect compares a new procedure against both of these realized draws conditional on the same brief. This cannot identify the effect of an editor versus a single-draft editor, of input length alone or of a new time of day. A separate replication would incur one brief, two writing calls and one editing call per source.

* ID iter056-synthesis120-v1, mode synthesis. Use only two verified parent ZIPs with every identity, original payload, expected assignment and complete article rechecked. Only the original summary request is inherited. Give neither reviewer ratings nor text from H directly to the editor. Source length in words is the same scalar hint as before. Preserve the shared delivery contract, model, thinking, low reasoning, seed 42, budget 65536, shared limit 20, transport ceilings and all failures. Put each draft first for half of each language, alternating after a frozen rank of original IDs. Use one editorial attempt except for the standing transport retries. The original generated inputs remain in the stored request, together with a separate proof of both archive lineages, input and draft hashes and order. The inherited text is machine-generated. Diagnose possible carryover from H through any stage.
* Look first at the paired whole-document panel and both external draws in each language, then all released SaT segments with parent dependence. Use the complete verified ZIPs, original language balancing, all denominators and shared eligible sources. Include 13-track coverage and the two supplementary scientific comparisons. Report signed and absolute shift, both directed TTS divergences, W1, indexed and paired shuffle. Require a simultaneous decrease against **both** drafts in a single draw for joint improvement. Check ordinary points, common edges across all three versions and re-estimated common edges in each of 5000 stratified parent resamples. Report intervals for differences and variation of V48 vs V42. Isolated improvements or a low KL asymmetry hiding increased W1 do not establish the target. An encouraging change should be visible in both external selections, not just against a weaker draft.
* Audit complete pair counts, wording and length by language and support for segmentation. Describe exact reuse of H and of the two machine versions, common claims, repetitions, assignment drift and evidence of editorial replies. No hard cutoffs on matching. Do not call agreement verification of factual truth. Do not choose a favourable model draw for training. In the absence of a joint signal, move to a different process rather than varying editor instructions.

```sh
"$PY" -B -m unittest discover -s tests -p test_edition.py
"$PY" -B -m research_protocol.materialize "$ROOT" synthesis --indexed
RUN=iter056-synthesis120-v1
cd "$ROOT/code/$RUN"
"$PY" -B -u run.py start --dataset "$ROOT/datasets/fresh120-discovery-v1" --workspace "$ROOT/lab" --run "$RUN" --config profiles/final.json --foreground
cd "$SRC"
"$PY" -B -m research_protocol.edition_audit "$ROOT" synthesis --archives
"$PY" -B -m research_protocol.assessment "$ROOT" "$RUN"
set -- iter042-plain120-v1 iter048-author-repeat120-v1 "$RUN"
"$PY" -B -m research_protocol.paired_grid "$ROOT" grid56-v1 "$@"
"$PY" -B -m research_protocol.joint_support "$ROOT" edition56-v1 "$@"
"$PY" -B -m research_protocol.domain_support "$ROOT" edition56-v1
"$PY" -B -m research_protocol.participation "$ROOT" edition56-v1 "$@"
```

## Additional checks

```sh
"$PY" -B -m unittest discover -s tests -p test_edition_effects.py
"$PY" -B -m research_protocol.edition_audit "$ROOT" synthesis
"$PY" -B -m research_protocol.edition_effects "$ROOT" preliminary
# Following verification of the full archives and the common grid
"$PY" -B -m research_protocol.fragment_audit "$ROOT" discovery iter056-synthesis120-v1
for scope in final whole segments
do
  "$PY" -B -m research_protocol.edition_effects "$ROOT" "$scope"
done
```

The optional preliminary pass requires a complete generation cohort. Both passes check every assignment. For each admitted article count target positions in exact ten-word runs matching the human or one of the drafts, and the union of both draft masks. Count literal editorial terms as a flag to read in context. Record repeated sequences, agreement and transmission of digit strings of two or more digits. A digit string match or divergence is neither a factual judgment nor a selection rule. First and second in passage coverage refer to presentation order. In the performance contrast they denote V42 and V48. Require strict inequalities on all six differences for improvement over both controls, also show the intersection with smaller W1.
