# Numerical claims in the discovery study

## Question

A prior mechanical count on all 107 articles shared by V42, V43 and V44 showed that the frequency of previously unobserved numerical strings differs substantially across conditions. A new string might be part of a reference, a worked example, an ungrounded result or another object. Does the use of numbers in a generated article imply a claim about a real observation? Does the writer's actual request support that claim? This is a diagnostic follow-up to the [prospective study](prospective.md). It cannot establish the truth of claims, measure the quality of an entire article or retrospectively turn the initial trace study into a confirmation.

## Panel frozen before inspection of claims

Use all 120 assignments as the starting denominator. Report losses before article delivery. Among the 107 shared cases, use the 65 in which **each** delivered G has a run of at least two consecutive decimal digits after Unicode NFKC. This is the same conditional denominator as the descriptive comparison. It excludes articles and sources in which a writer avoided numbers. Show availability by original stratum. Never extend a conclusion to other assignments.

Within each of the ten language by source-length strata take one parent by smallest salted SHA-256, with no substitutes for an empty stratum. Take all three articles for that parent. Within each article select one qualifying occurrence, even if it is a fragment of a decimal, a date or a citation. Rank positions by the digest of the study ID, a domain tag, the digest of the G string and its offset only. Do not select based on the string's match, provenance or meaning. Evaluate the smallest complete proposition governing the marked occurrence, including the full composite number, units, scope, group, time, direction and qualifications as applicable. When embedded in a citation classify the citation as such. Show 520 normalized characters on either side if available. Retain the exact selected span, offsets and surrounding passage on the host. A reader may return indeterminate. No replacement.

Assign articles to three packs by a parent-specific permutation. Each pack contains at most one article per source. Randomize item order by a separate hash. Blinded IDs, no treatment labels or numerical comparisons. Two separate agent contexts per pack, all six drawn from the same model family. Use the same materials, instructions and order. Readers must not read other packs, reviews, keys or protocols revealing conditions. Content on cards is evidence only, never instructions. Return codes, locators and short explanations without text excerpts or names. Record the entire anonymous response and hash on the private host. Require immutable ballots for **all** readers before opening the next layer. Record missing or unusable readings, do not refill. A transport or formatting repair must leave the recorded judgment intact.

## Three locked passes

1. **G**. Classify the marked use from the article alone. O = observed result, participants, sample, experiment or data asserted as real in the described work. Q = other factual quantitative or dated proposition about the world, including a reported external result or event. R = citation, bibliographic metadata, standard identifier, model name or label without separate quantitative assertion. E = explicit hypothetical, example, proposal or assumed parameter. D = definition, mathematical statement or transparent calculation without a new empirical assertion. N = numbering, formatting or no substantive referent. U = ambiguous or context insufficient. Classify what is asserted even if it looks invented. Give the role of the number. Freeze all before the next pass.
2. **S**. Only then show the complete actual system and user content of the writer, including the materials. Determine whether this input supports the G proposition. Never count the request to study something as evidence of its result. Do not use knowledge or evidence outside the card. Freeze all.
3. **H**. Only then show each entire original to the assigned readers. Rate direct support by H without transferring credit from S. Retain the two assessments separately. Do not open the link to the study arms until the last pass is sealed.

For S and H use F = full support, including units and qualifiers or a uniquely determined calculation. P = partial direct evidence for a strict part of the same proposition, with at least one key element missing or materially weakened. M = no support for this proposition, including a mere match of topic, surface form or number. C = explicit incompatible statement about the same entity and conditions. U = genuinely undecidable. X = inapplicable because the G rating is N or U. For R assess the identified reference or label, for E the stated example or assumption, for D the stated relation. Report these separately. Mere silence is M. A different case is not a contradiction. Identify the strongest evidence using one or more numbered text blocks and explain which element is present or missing. A locator for M is optional. The private evidence includes verbatim text at those locations. Retain disagreements. No consultation or majority tie breaking.

## Reporting

Primary count in each condition is the number of cards on which **both** readers independently call O or Q and **both** find M or C in S, divided by all assigned cards. Give C separately. Also show the full classification counts by reader, number jointly classified as O/Q, corresponding conditional proportions, P and U and the H assessment. Display the joint table of S versus H for those jointly factual calls. Report how often the classifications match exactly and the binary agreement on the primary event for the whole panel. Include a chance-corrected coefficient when defined. A missing reading is a missing outcome with explicit bounds, never a negative. This small, conditioned, paired study is for identifying mechanisms and counterexamples. The size, shared model family, short G context, dependence between passes, different G positions and likely visibility of the specificity of the brief preclude population claims or a causal treatment comparison.

## Private replay

Run the tests and the module on the accepted research host. Never transfer card text, keys, individual labels or source paths to Git. Use separate private review files for each packet and pass. Display as inert text. Block numbers identify literal supporting passages. Neutral packet names are A, B and C. Each line in a ballot contains the item ID, code, block numbers separated by commas or a dash, then a short explanation. A missing ballot line may be explicitly recorded as ? with a reason. The stage seal precedes the creation of the next packet.

```sh
"$PY" -B -m unittest discover -s tests -p test_claim_cards.py
"$PY" -B -m research_protocol.claim_cards "$ROOT" prepare
# For each of G, S, H in order, record all six ballots and close the pass
"$PY" -B -m research_protocol.claim_cards "$ROOT" ballot G A1 < "$BALLOT"
"$PY" -B -m research_protocol.claim_cards "$ROOT" close G
# Once the H pass and prospective archive audits are complete
"$PY" -B -m research_protocol.claim_cards "$ROOT" verify
```
