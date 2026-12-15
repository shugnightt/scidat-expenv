# Human-only and relabeling diagnostics for the three measures

## Decision

V38 and its replication V42 have a small asymmetry of the directional divergences on English despite a visible separation of the two TTS distributions. A subjectively small number can be a poor design target. We need the scale of all three measures, including indexed shuffle, for two groups of humans and for different assignments of the very same observations. These checks are exploratory and concern interpretation. They cannot establish that a detector transfers, that a particular generator is good or that the two classes are exchangeable.

Use the whole official observations for V38 and V42, separately by language. No new view chosen by an outcome. Before scoring, the memberships show 128 and 60 pairs per language. The smallest English V38 stratum has 23 observations after balance, so a split of this cohort alone into two groups of 12 per stratum would require replacement or altered strata. The controls below preserve equal numbers in the five recorded strata. A stratum is a sampling block, not a guarantee of matching character counts.

1. For the 60 V42 humans in each language, replace the second side with 12 distinct human observations per stratum sampled without replacement from V38. This holds V42 H fixed.
2. Pool all 188 H in that language, verify different document, content and duplicate group IDs, and draw 12 plus 12 different H per stratum without replacement in each draw. This varies both sides.
3. Separately for V38 and V42 exchange H and G labels with probability one half independently within each pair. The source IDs stay in place. The original measurements, including perturbations, move with the texts.
4. Duplicate the vector of H measurements on both sides. This is a fixed arithmetic control on feature records only. It represents no writing procedure or new application of the transformations. In particular it fixes the realization of the noise for both labels.

Use 5000 replicates, separate deterministic streams keyed by design, language and cohort. Compute the native 12-bin TTS statistic including a fresh range in every draw, both directions, Wasserstein distance, signed and absolute shift and indexed shuffle with all 128 orders. The indexed order for each pseudo-label uses the corresponding class key. Recheck scalar values for boundary draws. Give the fraction of resamples with all three losses smaller than the observed result, and the intervals of the individual diagnostics. These fractions are descriptive and have no threshold for selecting a variant.

As an additional scale check use the same seven or six eligible comparisons in [joint support](joint-support.md) and their native matched-size draws. Pair one independent control draw with each external draw. This isolates what beats a benchmark even without machine writing. Use the existing eligibility audit and all 13 entries in both selections. The controls do not enter any leaderboard or change the evaluation protocol. No equivalence or finite-sample optimality claim follows from these examples.

Run `python -B -m research_protocol.human_controls "$ROOT"` on the server. Outputs are sealed below `assessment/human-controls-15-v1`. Reuses verified benchmark resamples where present.
