# Numerical spot audit from source bytes

Run the following against verified complete ZIPs. The research checkout uses the approved runtime assets. It does not write into the original trials. The private evidence goes to assessment/numeric-replay-15-v1.

```sh
"$PY" -B -m unittest discover -s tests -p test_numeric_replay.py
"$PY" -B -u -m research_protocol.numeric_replay "$ROOT" iter038-plain260-v1
"$PY" -B -u -m research_protocol.numeric_replay "$ROOT" iter042-plain120-v1
```

Sampling is for implementation coverage, without estimating a prevalence. Within each language and origin choose one official whole article per distance backend. Target 1500 native content tokens for the dense regime and 3850 for the tiled regime, nearest count then source ID. Document any missing cell or unsuitable size. Require 1000–6500 tokens for this independent dense check. Use all bytes and every token.

- Verify the official parent and implementation. Use the same pinned neural weights, library and tokenizer with a separate forward path. Reconstruct the owned portions of overlapping contexts and match the byte, token and span identities. Special positions are excluded. Compare before rounding.
- Rebuild Euclidean distances with double precision on CPU. Use Prim's algorithm with zero edges and no k-neighbour sparsification. Replay all global PHD draws, measure MLE from sorted complete rows and recompute each window's dimension from the three slopes. For the first, middle and last windows also regenerate each subset and compare every individual tree energy. Use log covariance and variance for the slope. Verify the arithmetic mean across all windows, including the final one.
- Use the archived SaT spans, check coverage, reconstruct the seeded reversal of selected sentences, regenerate substitutions from the pinned dictionary inventory and the operation seed. Require identical transformation bytes. Check all three full E5 inputs, vectors, and distances via one minus cosine.
- Require absolute agreement within 1e−8 on point values and energies, recording maxima. Stop and investigate deviations. This test shares vocabularies, weights, RNG libraries and word eligibility logic. It does not independently validate sentence boundary quality, synonym suitability or the statistical interpretation of the dimensions.

## Amendment for the available length regimes

The first audit (6e61ba2, v1) stopped at selection, before any model replay. Neither Russian origin in the V38 whole release had a single eligible document in the dense regime. Retain the failed attempt. Use the same commands with the revised code and new audit ID `numeric-replay-15-v2`. Keep both English targets unchanged. For each Russian origin select the shortest tiled input and the distinct tiled input closest to 11,500 tokens, ties by source ID. Require 1,000–13,000 tokens. Sort complete distance rows in groups of 128 to bound temporary memory. The independent computation still uses a full CPU matrix for each input. A complete audit thus has two dense and six tiled production histories. The same selection rule applies before observing the V42 outcomes. It is an engineering coverage check. It cannot characterize all longer inputs.
