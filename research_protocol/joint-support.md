# External comparison on common support

## Motivation and scope

The historical comparison reports three available-case metrics for each of 13 benchmarks. Their denominators can refer to different texts. A conditional sensitivity analysis asks how often a single SciDat method wins all three for complete documents of the same language at the same sample size with a common observation mask. This is separate from the primary published protocol and from comparisons to the historical table. Never compare segments to whole documents here.

Freeze the 13 tracks and both selections (42 and 20261213) already registered. Verify official hashes and recompute the full available-case metrics of each from the measured shards. Keep the original exclusions and the full descriptive comparison, including the pooled bilingual score. Record the joint support of TTS, perturbation and shuffle before filtering. Require at least 400 of 500 documents per class with all three measurements and no existing coverage exclusion for the supplementary matched comparison. This carries the historical 80% floor to the intersection. Coverage was inspected before this exploratory protocol. No track is replaced. No document is chosen using its metric value.

## Estimands

Use the balanced intersection of official SciDat parents for each specified contrast. Compute one matched result per method, language, selection and eligible external dataset. For the initial comparison use the pre-existing V2 and V38 arms on 256 parents, and separately the V37b and V39 arms on 56. Future comparisons use separate IDs. Retain all parent pairs within a language. For an eligible external track with that language, draw the same number per class by uniform sampling without replacement from each complete class separately. No arbitrary pairing of external records. The same external draws are reused across methods of the same size. Record the first fixed draw and all 5,000 draws. Derive a separate random stream from the study version, sample SHA, class and size. Record the roster hash, seed and draw hashes. Also give the external point on its complete support before equalization.

1. For the historical native formula, take the empirical range of each selected dataset independently and recompute it per resample. For the common-grid check, fix 12 equal-width bins on the pooled range of both classes across all compared methods and the complete eligible external dataset, per track and selection. Use 0.5 in both cases. Show both rules including reversals. Neither can replace the other after inspection.
2. Keep the signed shift, take its absolute value for the comparison and use the registered 128 orders, epsilon and seed for the indexed KL. Compute exact empirical W1 separately. Compare the three decreases jointly with strict inequalities within a row. Report unrounded differences and distributions of external minus SciDat on those quantities, including W1 and signed shift. A missing comparison cannot count as a victory.
3. First keep SciDat fixed and vary the external subset. Then vary SciDat by resampling paired parents within language and source-length quintile, keeping all paired measurements together. Share the same parent draws across methods. Report the frequency of a strict joint win for each track and the distribution of the number of such wins. Show how many tracks have an improvement on the first fixed draw. No decision or model selection uses only that draw. Check the first and last external draws against independent scalar calculations. Do not rank multiple methods as one candidate.
4. Conditional simulations address support, sample size and the source of variability. They are not confidence levels for new domains. They ignore unknown cross-document clusters in the external registry and repeated generations. The two selections can overlap. Report overlap, token lengths and group coverage. They are not independent replications. Different source genres, length and extraction artifacts remain potential confounds. In particular a frozen subset of measured documents cannot recover classes missing a metric.

## Commands

Use the verified Python environment and a clean research checkout.

```sh
"$PY" -B -m unittest discover -s tests -p test_joint_support.py
"$PY" -B -m research_protocol.joint_support "$ROOT" replicate-38-v1 iter002-control260-v1 iter038-plain260-v1
"$PY" -B -m research_protocol.joint_support "$ROOT" development-39-v1 iter037b-plain-low60-v1 iter039-evidence60-v1
```

The two selections can be processed separately using `--selection external` or `--selection redraw`. Results and immutable draw caches live under `assessment/joint-support-v1`. Every invocation validates the raw measurements. Numbers from a different sample size, source panel or implementation cannot be silently reused.
