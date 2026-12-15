# Which working materials reached the writer?

Study `material-traces-44-v1` is an exploratory check of the realized V42, V43 and V44 treatments on the 120 discovery sources. It was designed after observing earlier pilots, V43 admission losses and the distribution of note lengths, before comparing the actual lexical traces or measurement outcomes of these three arms. It imposes no new criterion for including a document. The writing task remains free to differ in argument, wording and choice of evidence.

Reconstruct the original H, the entire normalized response S to the first request (including the audience profile) and the accepted article G. Require the complete [prospective checks](prospective.md). Include all 120 notes, including those withheld from the writer. Use NFKC, Unicode letter or decimal runs, and case folding. Ignore punctuation. Define five sets of distinct signals independently within each text.

* A repeated, locally uncommon word form has at least four letters and occurs at least twice in the text. Require it to appear in 1 to 6 of the 60 original documents of its language. Freeze these frequencies on the complete human panel. No stemming.
* A digit sequence has at least two decimal digits. A year is the subset with four digits representing 1800 to 2099. Decimal points, thousands separators and hyphens split runs. Leading zeros matter.
* A possible attribution is a pair consisting of a year and a title-case word of at least three letters up to three token positions away. This includes many non-names.
* A possible local reference is a digit sequence and an uncommon form up to ten token positions away. Use the same length and frequency rule, without requiring the word to occur twice. The pair is unordered with respect to the direction of occurrence.

For each family record cardinalities H, S, G, HS, HG, SG, HSG and G outside both H and S. Within each source compute HS/H (present in the brief), HG/H (visible in G), HSG/H (visible in all three), unshared G/G, and distinct G signals per thousand tokens. Fractions with zero denominators are missing. As a secondary baseline compare G with each of the other eleven H in the same assigned language and length group. Average their HG/H fractions over defined values. Document length, spelling, quotation, inflection and field vocabulary matter. None of these overlaps implies true provenance, factual accuracy or invention. In particular, an unshared number can be a valid calculation.

Report the mean and median over documents with a defined statistic, with denominators. Report assigned, accepted and cross-arm common support **before** language balancing and measurement. Effective delivery on assigned documents is HSG/H with no article contributing zero if H contains any such signal. Keep missing G unobserved elsewhere. For each of three contrasts report paired changes in the means, median differences, sign counts and exploratory two-sided exact sign tests. A reduction means first minus second. All five families, scopes and denominators must be kept. Use the original measurement and reading outcomes for the other study questions.

```sh
"$PY" -B -m unittest discover -s tests -p test_material_traces.py
"$PY" -B -u -m research_protocol.material_traces "$ROOT"
"$PY" -B -u -m research_protocol.material_traces "$ROOT" --archives
```

The first report comes from the live immutable completions. Repeat it with all three verified archives to confirm identity. All records remain on the host.
