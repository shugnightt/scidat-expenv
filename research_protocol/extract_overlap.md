# Exact overlap with the passages supplied to the writer

Supplement to [the V49 and V50 design](extracts.md). Measure word positions in each completed G covered by exact sequences of 10 and 50 words found anywhere in H. Use the existing lexical convention in writing.py. Reconcile results with two independent implementations of contiguous runs and the frozen response bodies. This is a lower bound on textual overlap under this convention. It does not detect paraphrase, attribute borrowing or establish independence.

Use the same previously selected H offsets as diagnostic regions in V42 and V44. Neither author was given those passages directly. Check both versions of the exposure manifest and their content digests. With final results require both audited ZIPs and identities of actual invitations and inherited briefs. All successful responses before statistical balancing enter the census. Use common successful parents for paired changes. Retain all assigned IDs and reasons for missing bodies in the original receipts.

* Compute separate sets of G positions matching sequences wholly inside individual chosen passages and wholly inside the remaining separate stretches of H. Never concatenate pieces for a match. Allow intersection. A position covered in both sets can belong to different runs. Count H matches outside this union as boundary-only positions.
* Test the brief actually handed over, where present. Visible denotes the union of matching G positions for this brief and the H excerpts if shown. This excludes instruction text. H matches outside this union need not correspond to unseen facts.
* Report the number of texts with any coverage, mean of individual fractions, median, maximum and length-weighted fraction. Preserve the longest match of at least ten, 50-word repetition and stratification by language. The unweighted mean by article is primary here. Paired sign summaries are descriptive.

```sh
"$PY" -B -m unittest discover -s tests -p test_extract_overlap.py
"$PY" -B -m research_protocol.extract_overlap "$ROOT" --controls
"$PY" -B -m research_protocol.extract_overlap "$ROOT"
```

Files remain sealed below assessment/passage-overlap-50-v1. The second command can run once both preflights are available. The final one uses the complete archive receipts.
