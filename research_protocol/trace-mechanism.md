# Why might indexed shuffle fall after revision?

Exploratory audit after observing the three linked LLMTrace cohorts. Reuse exactly the complete H/D/U triples of each [registered study](trace-chains.md). Obtain SaT counts from the original authenticated checkpoints and verify the topic draws. No model calls, fresh measurements, sorting by performance or selection of different texts.

**The published SciDat index is the median across 128 hash orders.** Replay all 128 and check both that median and the separate paired KL against the sealed comparison. The following analytic mean over all possible orders is an additional diagnostic only.

For one language and equal numbers of observations, let p and q be empirical vectors of sentence perturbation scores, adding 10⁻¹⁰ to each before normalizing the two vectors separately. With a uniform independent permutation π of q and uniform vector u,

    Eπ KL(p || qπ) = Σ pᵢ log(n pᵢ) − (1/n) Σ log(n qᵢ)
                    = KL(p || u) + KL(u || q).

The first term stays fixed for a comparison on the same humans. Consequently the change of this expectation depends only on the two generated samples. It rewards a reduction in dispersion of their normalized scores, especially fewer extremely small responses. It does not measure pairwise similarity. This identity does not assert equality with the median, does not cover unbalanced language groups, and does not apply to the within-topic alignment. Compare directions of improvements across the same 5,000 resamples. Verify the formula by enumeration on small inputs.

Report the exact terms for each class, counts of structural and embedding zeros, coefficients of variation, lengths and difference from the official statistic. For topic i, with empirical weight wᵢ including multiplicity, the contribution to the reduction is wᵢ log((Uᵢ/mean U)/(Dᵢ/mean D)), using smoothed raw shuffle responses. Aggregate by draft scenario, draft sentence count (2–3, 4–9, ≥10), presence of zeros and change in word count. Categories are descriptive and exhaust the sample. Their contributions use the global normalizers.

For the second metric decompose the *signed* change Δ_D − Δ_U = log(mean U) − log(mean D) using the raw lexical responses, weighting each difference Uᵢ − Dᵢ by wᵢ times the common divided difference of the logarithm at the two means. Its continuous limit at equal means m is 1/m. Show cancellation before taking an absolute value. No inferred causal effect of length, editing, prompt or model. Retain the observed absolute outcomes as primary.

Run `research_protocol.trace_mechanism "$ROOT"` after the sealed full comparisons. All evidence stays in response-components-v1 under the original three panel folders.
