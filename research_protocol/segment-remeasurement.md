# Sensitivity to measuring the same human segments again

The official segment identifier binds the segmentation release, parent document, positions and text hash. Consequently identical human segments from different releases can have different seeds. This affects sampled point clouds, lexical substitutions, sentence order and the matching order for indexed KL. Whole-document comparisons already demand identical H scores. Retain all official measurements unchanged.

In the Russian V42/V45 segment graph on common parents, all three point scores improve, even though the count of available G segments drops. The H curves differ as well. A preliminary check on all common H segments in each comparison with V42 confirmed identical hashes in ordinal order for every paired comparison with V45 through V48. No H segment identifiers were equal. This motivates an additional check of how much of each observed contrast is attributable to repeated measurements on H.

For each completed registered paired grid, on **exactly** its parents, use every available H realization with every G. Hold all of H's original observed scores and source keys fixed within a row, preserving the per-class data and the ordinary language balancing of indexed shuffle. Preserve every G realization in its column. Use the same common cutpoints as in the paired grid, even if an extreme H realizing an endpoint belongs to another row. Retain the autonomous TTS result of each cell. Verify the diagonal, the input hashes and nominal sample sizes against the original. Check each scalar score independently. This is supplementary deterministic arithmetic on existing results. No repeated inference, new draws, new selection or measured text changes.

With 0 as the reference and j as the comparison, write S(a,b) for a score pairing H of a with G of b. Positive gains denote a reduction. Split S(0,0)−S(j,j) symmetrically between two terms, averaging the two orders of changing H and G.

* H measurement contribution = [S(0,0)−S(j,0) + S(0,j)−S(j,j)]/2.
* G contribution = [S(0,0)−S(0,j) + S(j,0)−S(j,j)]/2.

Also retain S(a,0)−S(a,j) for each row a. Count how often strict improvement on all three survives. Rows are a finite sensitivity check, **not** independent samples or an estimate of the probability of a win. Signed shift gains for a fixed H must cancel the H term. This identity does not hold for its absolute value. The G term combines generation, changes in segment count and new measurements, so even a large G contribution cannot isolate the effect of a writing procedure.

```sh
"$PY" -B -m unittest discover -s tests -p test_segment_remeasurement.py
"$PY" -B -m research_protocol.segment_remeasurement "$ROOT" grid-fixed48-v1
```

Additional grids can be passed as separate positional arguments. Use this check for related controls, including V2 and V38, and the structural writing experiments as their paired segment grids finish. Reports are immutable under assessment/crossed-segment-measurements-v1.
