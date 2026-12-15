# Completed calls and non-delivery

**Disposition, 15 December.** Discovery materials were prepared. The queued full-panel reader was withdrawn before the first request. The cost of another pass by the same model family was not justified by a decision requiring all those labels. No estimate of non-delivery can be attributed to that reader. Existing flags and prior readings are exploratory. Use independent review of an appropriate sample when deciding whether to expand a candidate. The original protocol below is retained for traceability.

Exploratory audit after inspecting the openings of the eight G shorter than 1750 characters in V42–48. These included direct refusals and requests for unavailable materials, some in eligible pairs. Also after the preliminary overlap results of V49. The question is whether apparent coverage depends on counting such replies. An appropriate refusal can indicate that the task could not be completed with the information available. It still cannot serve as the commissioned document. Conversely a delivered document may invent missing facts. This study cannot judge truth, purpose or answerability from a lone response.

For background, [Sufficient Context](https://research.google/pubs/sufficient-context-a-new-lens-on-retrieval-augmented-generation-systems/) separates inadequacy of material from failure to use it on question answering. [Detecting (Un)answerability](https://aclanthology.org/2026.eacl-long.29/) studies model activations and abstention. Our open-form documents, reader and task differ. No access to hidden activations, no assumption of shared error rates and no inference about the appropriateness of abstention.

## Inputs and outcomes

Use all assigned H and every stopped, nonempty successful G before language balancing in two prespecified panels. Keep losses by arm. Discovery comprises V42–50 on the 120, including V45 v2. Refresh comprises V51 v2 and V52–55 on the 240, with no confirmation sources. A given H enters once per panel. Identical texts in the same language have one reading, shared across occurrences. Do not select by length, lexical flags or success in earlier measurements. Confirm bodies from raw normalized responses and again from official archives.

1. Scan each complete body for broad bilingual phrases suggesting missing materials, a response to a requester or a placeholder. These flags can apply to ordinary text. No automatic exclusion.
2. Present each complete body alone as JSON in digest order. Do not show origin, arm, IDs, length, assignment, source pair or lexical flags to the reader. A short response is allowed. The four response categories are specified in [delivery_check.json](delivery_check.json). Count blocked and mixed separately and together. Require a traceable continuous 3–20 word quote for each. Treat a malformed answer, wrong quote or nonterminal response as invalid. No second chance for content. Preserve unclear and invalid counts.
3. Display counts by panel, arm and language and contrast with the simple lexical flags, also for H. Report which flags survive the 5000-character threshold separately. This threshold does not guarantee segmentation. The exploratory cut of 1750 serves only to identify issues missed by looking at the shortest outputs. Report suspected false positives or misses separately. No post hoc changes to the score, screening, original numbers, detector samples or controls.

The reader belongs to the generator family. Agreement with a lexical pattern is not independent validation. Unknowns, rare cases, genre ambiguity and errors on ordinary documents limit interpretation. Numerical grounding and paired task support require additional evidence.

Only the read action may contact the common endpoint. It uses the project account lock, 20 workers and the bounded inactivity and retry policy. Keep it separate from production calls. A successful response is immutable. A mismatched or uncertain attempt must not trigger automatic regeneration.

```sh
"$PY" -B -m unittest discover -s tests -p test_delivery_check.py
"$PY" -B -u -m research_protocol.delivery_check "$ROOT" "$PANEL" prepare
"$PY" -B -u -m research_protocol.delivery_check "$ROOT" "$PANEL" read
"$PY" -B -u -m research_protocol.delivery_check "$ROOT" "$PANEL" verify
```

Here PANEL is discovery or refresh. Read produces a preview. The score action reproduces that preview without network requests. Verify requires all archived releases. Outputs stay under reviews/full-delivery-55-v1.
