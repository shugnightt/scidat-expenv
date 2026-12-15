# Paired order audit of a self-contained request

The comparison uses all assigned development documents. The historical plain writer and the self-contained brief writer differ in the first stage only. The main reading and the ten designated reverse readings per arm already exist. Complete exactly the unassigned orders. Keep all answers, failures and unsupported quotes. There is no rerolling based on labels.

Use the same full-document model, template, inference parameters and global production lock. Rebuild the original input hashes and re-parse the existing responses before submitting anything. The four phases are separate.

```sh
python -B -m unittest discover -s tests -p test_cross_order.py
python -B -m research_protocol.cross_order "$ROOT" verify
python -B -m research_protocol.cross_order "$ROOT" read
python -B -m research_protocol.cross_order "$ROOT" report
python -B -m research_protocol.cross_order "$ROOT" final
```

The last phase requires the validated whole archives and the two final parent review receipts. The sealed design and outputs live under `reviews/cross-order-37b-39-v1`. Replaying an existing phase checks for drift.

The main outcome is support for both a common specific question and compatible purpose. Count zero, one and two supporting orders separately on the same sources with four strictly valid responses. A strict response has the required schema and exact whitespace-normalized excerpts of 5–18 words from each text. Report evidence gaps in both directions and unresolved cases as separate outcomes. A gap is a discrepancy, not an external fact check. Also report valid JSON and anchored responses allowing other quote lengths. The two orientations of one pair are dependent. Use one difference per parent with a descriptive two-sided sign test, and show each orientation separately. For the change in mean support over all assigned parents, bound every missing binary vote separately by 0 and 1 while retaining known votes. The reader belongs to the generator family. This is exploratory measurement of order sensitivity, not independent human validation.

## Secondary sensitivity to a missing quote

After observing structural failures, use `python -B -m research_protocol.vote_sensitivity "$ROOT"` to recover only the three categorical decisions in valid, unique-key JSON. Recheck all already parsed labels independently. Do not infer a missing quote, change the strict decisions or issue new requests. Preserve every original response and bind this supplementary report to the verified two-order parent. This comparison lacks direct evidence of accurate quotation.
