# Can a different generator alone beat the indexed shuffle target?

Exploratory mathematical diagnostic after observing weak joint performance against FARS and the sensitivity of the [expected shuffle score](trace-mechanism.md) to unusually small shifts. This calculation **bounds the actual median over the 128 fixed alignments**, not just the expectation, and does not change any SciDat measurement. No weight, prompt, source or threshold is selected from its output. It does not provide a construction of natural language.

## Scope

Use the complete registered whole-document intersection in each language of replicate-38-v1 and edition56-v1. Repeat on the same defined intersections for the refresh, detailed synopsis, serial and workshop arms as their external results become available. Verify the SHA-256 receipts, all 128 official order digests and scores, the external study point, original human values and positions in every arm. Hold the language, human measurements, IDs, schedule, nonmissing paired roster and seed fixed. Let a hypothetical generator vary its entire vector of normalized sentence-shuffle shifts freely in the positive simplex. This relaxation includes all results possible from a text under these conditions. It does not cover changing admission, transformations, sampling the human sources again or changing membership.

## Proof

In each alignment sort the positions back into a single generated-ID order. The score for alignment i is KL(p_i || q) with all p_i permutations of the same normalized human vector and q common. Let u be uniform on n IDs, d = KL(p_i || u). For any subset S of 64 alignments put m equal to its mean human vector. Then

    mean_{i in S} KL(p_i || q) = d - KL(m || u) + KL(m || q).

The median is at least the mean of the lowest 64 scores. Thus d minus **any uniform upper bound** on KL(m || u) over all such subsets is a lower bound for every q. A flat q gives the score d for every order. It is an upper bound on the relaxed infimum, not necessarily attainable by a text.

Take a matrix X with rows sqrt(n)(p_i-u). Then KL(m || u) ≤ log(1 + ||mean_S X||²) by Jensen under m. Let μ be the mean row, Z the row-centred matrix. A half-sample's uniform weight vector minus the full uniform weight vector has norm 1/sqrt(128). Consequently

    ||mean_S X||² ≤ (||μ|| + ||Z||op / sqrt(128))².

Expanding the square instead, one may replace the linear term with twice the mean of the largest 64 entries of Zμ and retain the squared spectral norm term. This is the second bound.

A tighter independent envelope uses t_j = n m_j. The ratio (t log t - t + 1)/(t-1)² has the integral representation ∫₀¹(1-s)/(1+s(t-1)) ds, is decreasing, and is bounded by 1. For each column j evaluate this ratio at the mean of the smallest 64 values n p_ij, a lower bound for t_j. Use 1 near unity to avoid cancellation. Weight each column of X by the square root of that upper coefficient. Bound the mean's squared norm as above, without applying log. Use the larger of the two lower bounds and allow 1e-9 in the conservative direction for ordinary floating-point evaluation. This is not interval arithmetic. Exhaustively check small problems against the optimal mean of every subset, verify an uninformative constant order and replay the primary implementation.

## Comparison

For a fixed SciDat sample count how many of the 5,000 already registered scientific control subsets of the same size have index strictly above the bound. Only these could in principle be beaten with a different q. This is an upper limit for that one-sided diagnostic. It **does not** bound the main two-sided bootstrap, whose SciDat parents also change. A positive gap does not guarantee a feasible text, let alone a three-metric or transfer improvement. A zero count is specific to the named panels and these external subsets. Report separately the entire 143-pair control point, sizes and all extrema. All files remain in assessment/median-floor-58-v1.

```sh
"$PY" -B -m unittest discover -s tests -p test_median_floor.py
"$PY" -B -u -m research_protocol.median_floor "$ROOT" replicate-38-v1 edition56-v1
```
## Two-sided extension

Defined after observing the above fixed-panel results, before computing the bound on changing parents. Repeat the inequality for every one of the original 5,000 science comparisons using the authenticated human multiplicities and paired, without-replacement scientific controls. Preserve the exact data, order of draws, membership and strata. Calculate the schedule with prehashed occurrences. Compare each empirical median to its individually stored value and re-derive all hash orders using the public scalar method on draws 1, 2, 2500 and 5000. Check existing aggregate win counts in all arms. A different lower bound is required for every draw.

Allow even a different generated vector per draw and different responses for repeated copies. The relaxation is deliberately more permissive than a real corpus. If the bound matches or exceeds the reference index in a draw, that draw cannot yield any strict joint win by changing G on the fixed parent set. Otherwise the draw is unresolved. The count of unresolved draws is an upper bound, not a predicted win frequency, a population guarantee or a confidence limit. Apply first to the same two studies in both languages and then newly released panels, retaining failures. No changes to the main protocol.

```sh
"$PY" -B -m unittest discover -s tests -p test_resampled_floor.py
"$PY" -B -u -m research_protocol.resampled_floor "$ROOT" replicate-38-v1 edition56-v1
```

Per-draw scores in assessment/resampled-median-floor-58-v1. The mathematical diagnostic is separate from the original paired comparison. Do not select or homogenize human sources to reach a target.
