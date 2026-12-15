# Prospective private panels

Only the original, access-controlled input packaging step uses the local pool. It reuses the site's private release ordering and normalization modules. They and the data are excluded from Git. All scientific measurements, assignment of roles, generation and model training run on the server.

1. Begin with the historical input manifests in `datasets/*` and `runs/iter*/result/input`. Record the multiset of their hashes. Block all previous source groups, independently of earlier failures. Block groups with any test, audit test, cross-split or unspecified flag. Match publication IDs when available, source hashes and NFKC case-folded collapsed-space text hashes, including alternate files within protected groups. Do not select by earlier measurements.
2. In each language, group screened files by ID and sort groups by ID length then lexicographically. Sort each family by numeric filename and filename. Shuffle groups using Python Random with string seed `2026121501:ru` or `2026121501:en`. Take the numerically first member of each unblocked distinct family. Check raw bytes and normalized output length. Counts are 300 per language. Original screening normalized UTF-8 decodes one HTML entity layer, drops leading BOM and collapses whitespace. Preserve normalization identity in the manifest. Never send the full pool, catalog or earlier assignments to the server.
3. Compute length quintiles on all selected texts within language sorted by character count and source ID. Transfer only the sealed new package within the authorized workspace. Check transport hash, membership, raw and normalized identities against available server history, then split each of the ten cells by independent deterministic hashes. Use 12 for development and 48 for confirmation. On development, reserve one validation and one internal test identity per cell. On confirmation, reserve five of each per cell. The remainder is available for training. Do not replenish missing observations. Keep both members of a pair and all of their segments under the same role. Check near duplicates before training.
4. The confirmation panel is reserved for a separately frozen hypothesis. Do not use any of its output texts or scores for method choice. Development is not independent confirmation. The new panel is still within the eLibrary population. A different domain is a separate transfer question.

```sh
# Private input station only
python -B -m selection.pool
python -B -m research_protocol.fresh_input pack . .runtime/day15/fresh600-20261215-v1.zip
# Clean server checkout, after transfer into the user home
"$PY" -B -m unittest discover -s tests -p test_fresh_input.py
"$PY" -B -m research_protocol.fresh_input admit "$ROOT" "$HOME/fresh600-20261215-v1.zip" --sha256 "$DIGEST"
```

The artifact digest must be obtained at the input station independently of the server copy. Store roles and receipts privately. A repeat admission checks exact identity. Any change to the pool, history, normalization or sampling conditions needs a new package ID. No study uses a generated response to decide which sources enter these panels.

## Second development panel

The first 120 were used to choose several interventions. To reduce adaptation to those documents, allocate a new 240 from the original screened population. This is a new development comparison. It does not open confirmation or replace failed texts from other panels. Repeat the V42 procedure and compare alternatives according to their separate designs. No screening on outcome, domain, names, surface markers, ease, agreement or any score.

First reproduce the initial intake with its frozen source revision 5b226ad. Its package and sealed server manifests are inputs to the new design. The ingestion program is fingerprinted, so legacy packages must be admitted by their original version. With the new program use the same local history and add the entire previous 600 assignment, including aliases, publication identities and normalized hashes. Require the exact parent manifest digest in the excluded history at admission. Use seed 2026121502 in the same private selection routine, take 120 per language and recompute length quintiles within language. Allocate 20 train, 2 validation and 2 internal-test groups per cell by the existing design-specific rank. Lock roles before any new generation. Verify both private panels against their receipts on the server.

```sh
# Private input station
python -B -m research_protocol.fresh_input pack . .runtime/day15/refresh240-20261215-v1.zip --refresh
# Research server
"$PY" -B -m unittest discover -s tests -p test_fresh_input.py
"$PY" -B -m research_protocol.fresh_input admit "$ROOT" "$HOME/refresh240-20261215-v1.zip" --sha256 "$DIGEST" --refresh
```

## Independent reference works for the context experiment

Keep the same screened source population and take the next disjoint 120 RU and 120 EN, seed 2026121503. Exclude all assignments of both earlier private packages (including unobserved, failed and reserved documents), all historical assignments and all protected groups. Verify both original receipts and all panel manifests on the server. Reproduce the earlier inputs with their original releases (5b226ad and 4fd6e03). These new works are never targets, training examples or substitutes for an unsuccessful target. They serve only as disjoint examples for the form of writing. Partition 20/2/2 per language and input-length quintile. A reference can only occur in one role, assigned once, independently of generated material. Keep the 480 confirmation documents sealed. Record evidence of any source passage reused in a new text separately for the paired article and the example.

```sh
python -B -m research_protocol.fresh_input pack . .runtime/day15/exemplars240-20261215-v1.zip --exemplars
"$PY" -B -m research_protocol.fresh_input admit "$ROOT" "$ROOT/exemplars240-20261215-v1.zip" --sha256 "$DIGEST" --exemplars
```
