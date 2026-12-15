# Verify human sentence boundaries inherited from an earlier release

The original final check in `extract_audit` assumes that every successful article has local H boundaries. V49 and V50 cache the 120 H measurements from V44. Their archives have 120 new G boundary files. A valid archive does not imply the availability of the other files. Preserve the failed checks, frozen programs, receipts, released ZIPs and intermediate audit. Do not copy missing files into them.

Use a separate read-only audit. Reproduce the original preliminary record, including its code fingerprints, and verify both ZIPs. Require a real reference to V44 in the inheritance or comparison receipt, identical measured H records, input hashes, one common boundary method and complete H and G inventories where each was computed. Compare all H spans to the independent V42 digests in the original preflight, and recompute the extraction in the original audit. Any unexplained absence, different method or change in content fails. The direct V50 release also needs this source during the verification of its single-stage messages. Materialize a separate, local reader from its exact parent commit. Only the import of the archived boundary reader changes and a small resolver is added. Neither the actual prompt nor segmentation, generation, SaT or measurement code changes. Record the two changed paths and revision in a new receipt. All original implementation files are still checked against the original checkout. Never use the reader for generation.

With the original workspace set in `SCIDAT_PARENT_WORKSPACE`, run the following in a clean checkout after the original preliminary assessments and both verified archives exist. Each arm can run independently. Retain the output from both original failed final checks.

```sh
"$PY" -B -m unittest discover -s tests -p 'test_extract*.py'
"$PY" -B -m research_protocol.extract_cache "$ROOT" task-extract
"$PY" -B -m research_protocol.assessment "$ROOT" iter049-context120-v1
"$PY" -B -m research_protocol.extract_cache "$ROOT" extract-only
"$PY" -B -m research_protocol.segment_extracted "$ROOT" prepare
"$PY" -B -c 'from research_protocol.segment_extracted import main; main()' "$ROOT" all
"$PY" -B -m research_protocol.extract_coverage "$ROOT"
"$PY" -B -m research_protocol.extract_overlap "$ROOT"
```

The optional `--whole-only` for standard assessment or `whole` before `all` for V50 allows whole-document comparisons to proceed independently. Reproduction requires V42 and V44 alongside the new ZIPs, not just the individual derived delivery. The supplementary passage-overlap audit now consumes the corrected receipts under `assessment/extracted-50-cached-v1`.

Use the command shown for the full reading. With `-m`, newly spawned topology workers can resolve the older experiment package that predates the reader. Invoking the same entry point with `-c` preserves the implementation and the existing method receipt. For the coverage audit, the generic two-stage reader would require a summary that the direct run never used. The auxiliary process opens the same archive with its certified direct reader and returns its complete document inventory and lineage to the ordinary audit. Two-stage verification is unchanged.
