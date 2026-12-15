# Two consecutive writing turns with full context (V57)

V57 tests a change in the process of writing long documents. In V42, lengths relative to H differ by language and a lexical difference persists. The independent repetition V48 shows how much the writer varies on the same brief. Altering individual writer instructions alone has so far failed to improve all three metrics relative to both controls. In particular removing the length hint reduced the number of sources that can supply machine segments. One possibility is that the model compresses and regularizes long documents to fit a single response. A fresh continuation with the complete existing context may allow a sustained argument with less uniform local exposition. Equally it may restart the paper, repeat material or drift off topic.

[LongWriter](https://proceedings.iclr.cc/paper_files/paper/2025/file/59f278de1619bdb6b53fd04e8e0976e0-Paper-Conference.pdf) tests sequential writing with cumulative context and a plan on long tasks, including far longer ones. [WriteHERE](https://aclanthology.org/2025.emnlp-main.1254/) studies recursive decomposition. Neither establishes an advantage on the present corpus or detection metrics. This is a reduced, two-turn adaptation without an additional planning call.

## Registered comparison

Use every one of the 120 V42 assignments (60 per language, fresh120-discovery-v1), reusing only the successful assignment stage with its entire authenticated provenance. This is an exploratory comparison within previously observed sources. Do not select only long or favourable cases. Exact controls are V42 and V48. Both used the same brief, word hint, writer system message, delivery requirements and low effort. The two separately observed responses are not independent datasets. V56, using both drafts as input, is a different process.

* In the first new call ask the writer for the beginning of a single work up to a substantive boundary at roughly half the work. The original task, approximate word count for the whole and delivery are unchanged. No explicit plan, fixed genre, added title, required length, headings or section markers.
* In the second new call supply the exact normalized first answer, in full, with the same task and overall word hint. Continue and complete that one work. The writer never receives H in either request. No prior machine draft from V42, V48 or V56 is shown.
* Preserve both complete visible answers and their histories. Construct G as the two whitespace-normalized answers joined with one ASCII space, which is the ordinary normalization of a paragraph boundary. Keep the character offset, both response hashes, actual metadata and request hashes. No editing or removal of repeated text. An empty, truncated or unresolved part cannot be used as a finished document. Account for all attempts. The opening must complete before calling its continuation, but different sources interleave. Both share the same 20-slot queue, per-user lock, idle timeout, retry limits, model, seed and token budget per writer call. The extra call and compute are part of the treatment.
* The article field in the ordinary journal contains the **second** provider response. The article in the delivered cohort is explicitly composite. The opening has its own journal. Check the two against the cohort before interpretation. Do not apply a single-response reader to the composite. The standard pipeline consumes complete documents, with the default eligibility, balancing and segment release. No change to SaT, topology, perturbations or bootstrap.

## Outcomes

Require the three primary scores to improve **together** against both controls on identical complete balanced parents, report the common range, recalculated ranges, autonomous points, W1, signed shift, indexed and paired shuffle. Include all 5000 stratified parent draws and counts of failures. Test both independent selection procedures of the external comparison, separately report the long scientific benchmarks. No tuning to either. Show both languages separately. A difference confined to a single histogram range, deterioration of actual distributional separation, lack of external gain or substantial losses of usable work would not justify advancing the procedure by itself.

For every delivery count matching ten-word passages with H, repeated 50-word runs, wording about the production process, length and segmentation eligibility. Compare the join with natural sentence boundaries in the two single responses matched to the join's fractional position, and with a second boundary in the same article. Use lexical continuity and repetition in fixed width word windows on either side. Report actual coverage, lexical indications and contextual checks separately. A discontinuity in a lexical statistic alone is not evidence of an incoherent argument. This is discovery work. Do not select better halves, regenerate a coherent subset or train on the confirmation roster.

```sh
"$PY" -B -m unittest discover -s tests -p test_serial_writing.py
"$PY" -B -m research_protocol.materialize "$ROOT" serial --indexed
RUN=iter057-serial120-v1
cd "$ROOT/code/$RUN"
"$PY" -B -u run.py start --dataset "$ROOT/datasets/fresh120-discovery-v1" --workspace "$ROOT/lab" --run "$RUN" --config profiles/final.json --foreground
cd "$SRC"
"$PY" -B -m research_protocol.serial_audit "$ROOT" --archives
"$PY" -B -m research_protocol.assessment "$ROOT" "$RUN"
set -- iter042-plain120-v1 iter048-author-repeat120-v1 "$RUN"
"$PY" -B -m research_protocol.paired_grid "$ROOT" grid57-v1 "$@"
"$PY" -B -m research_protocol.joint_support "$ROOT" serial57-v1 "$@"
"$PY" -B -m research_protocol.domain_support "$ROOT" serial57-v1
"$PY" -B -m research_protocol.participation "$ROOT" serial57-v1 "$@"
```

All sources, raw data, private code snapshots and checkpoints stay on the research server. The preliminary audit (without the archive flag) may run after delivery of the full cohort. Its evidence is checked again after verification of the full archive.

### Specification of the join check

Fixed after receipt of 120+120 completed turns and before examining their contents or scores. Use 80 NFKC casefolded words on either side of the join. Compare unweighted cosine of word counts, Jaccard of word types and the proportion of right-side words covered by exact five-word matches on the left. Choose the SaT boundary nearest the same fractional word position in V42 and V48. Match to 25% within V57 if the actual join is at or after 50%, otherwise to 75%. Require complete windows and no overlap with the actual join within V57. Prefer the earlier boundary for ties. Keep all losses including absent SaT and token alignment failures. The four-way comparison uses the common subset, 5000 stratified parent draws with the original seed. Markers in the full article and within 300 characters on either side of the join are broad screens. Count all 10- and 50-word matches from opening to continuation. No marker or jump changes inclusion.

Run `research_protocol.serial_effects "$ROOT" preliminary` after the preliminary receipt. Run with `final` after archive verification and with `whole` and `segments` after the corresponding grid. The two-control comparison shares the exact reduction check with V56. Reproduce earlier sealed V56 reports with their own recorded revision.

### Historical release supplement

The original V57 packer omitted opening journals. The delivery reader rejected it. Keep the
original ZIP, logs and final serial audit. For that release only, run
`python -B -m research_protocol.serial_release "$ROOT"` once after the archived audit, then
add `--serial-supplement` to the assessment command. The new directory
`lab/exports/serial-evidence-57-v1` binds both receipts. All original manifest entries
must match exactly. Only the opening journals may be added. Both turns and the assembled
bytes must verify. No text, membership, generation or measurement is replaced.
