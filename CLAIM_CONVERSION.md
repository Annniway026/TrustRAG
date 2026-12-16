# Claim conversion review

Claim conversion must turn the proposed answer into propositions that retain the question's target relation. A verifier score is useful only when the converted claims faithfully represent that answer in context. Successful parsing alone does not establish this.

Review of 22 local pilot annotation rows found these concrete problems:

| Question / answer | Observed claim problem | Required behavior |
|---|---|---|
| Which surfer won the Rip Curl Pro Portugal? / John John Florence | Claim gives identity and birthday but omits winning | Include the winning relation and identifying conditions |
| Which town was the mill located in? / Barnoldswick | Claim identifies the town as a mill | Keep town and mill roles distinct; closure describes the mill |
| Which actor, who died in 1942, produced the stage version? / George M. Cohan | Claim omits the death-year condition | Preserve the identifying condition as well as the production relation |
| Three bad antibiotic practices / a list of practices | Multiple items are combined into one claim | Retain all answer items; decompose without inventing facts |

Comparison claims in the reviewed pilot generally preserved both sides. Missing evidence about one side is an evidence limitation rather than a conversion error. Likewise, an incomplete answer may convert faithfully; answer completeness and claim fidelity are separate review questions.

## Implemented safeguards

Both adapters reject empty claim lists, blank/non-string claims, explicit abstention tokens, and outputs ending in a question mark. FLAN-T5 also rejects claim generation that reaches its output limit without an EOS token. The pipeline validates nonempty-answer conversions before verification, so an empty conversion cannot silently pass. These failures are recorded as model errors by the existing experiment runner.

These checks cannot detect omitted relations, changed entity roles, missing negation, or invented facts.

## Main and condition claims (`tagged-fewshot-v3`)

Each claim now carries a role:

- **main**: states that the answer satisfies the relation the question asks (e.g. *John John Florence won the Rip Curl Pro Portugal.*), one per answer item. Only main claims gate acceptance, drive repair queries, and count in the pooled K=0 rule.
- **condition**: restates another descriptive detail the question gives (e.g. *John John Florence was born on 18 October 1992.*). Condition claims are scored and exported (`claim_role` column) but never cause rejection.

Rationale: acceptance requires every gating claim to reach the threshold. Requiring question conditions such as birth dates would reject correct answers whenever retrieval found the target relation but not every identifying detail, lowering coverage without measuring answer support. Condition scores remain available to analyse that effect separately. If a conversion yields no main claim, all its claims are gated, so verification is never vacuous. Records written before roles existed are treated as all-main.

The T5 vocabulary has no newline token: newlines in prompts read as spaces and the decoder cannot emit them. The previous "one sentence per line" format therefore always produced a single claim on FLAN-T5. The FLAN-T5 prompt now uses five short few-shot examples (relation with a condition, a bridge question without inventing the bridge entity, a comparison, a negated yes/no answer with a condition, and a two-item list) and inline `main:` / `condition:` tags. The examples are disjoint from the fixture cases below. Untagged output falls back to the old parser with every claim gated as main; text before the first tag is rejected. The chat backend returns `{"main_claims": [...], "condition_claims": [...]}`.

Small is an interface/diagnostic check, not a substitute for XL evaluation. On Small the tagged prompt followed the tag format in 6/7 fixtures and fixed the target-relation case, but the list, negation and uncertainty cases still fail; XL review is required before adopting results. The `claim_conversion_version` metadata and source hash distinguish new runs; existing results are not rewritten.

## Entity-attribute claims for comparison and yes/no questions (`tagged-fewshot-v3+entity-attributes`)

MiniCheck cannot verify comparative claims. In real FLAN-T5-XL + MiniCheck runs, *Vivaha Bandham came out earlier than The Night Visitor* scored 0.02 even though the evidence contained *Vivaha Bandham is a 1964 film* and *Night Visitor is a 1989 film*. The tagged prompt still turns comparison questions into a gated comparative main claim (its example is *The Severn is longer than the Thames.*), so correct comparison answers were rejected. Stating each entity's attribute separately raised the share of correct 2Wiki answers passing verification from 37.5% to 62.5%, with no increase in wrong answers passing and no regressions on HotpotQA, NQ or MuSiQue.

`claims(question, answer, evidence=None)` now classifies the question (`question_type` in `trustrag/models.py`):

- **comparison**: `..., A or B?`, or a comparative word (earlier, later, first, older, younger, more, fewer, longer, shorter, same, both) together with two named entities;
- **yes_no**: starts with is/are/was/were/do/does/did/can/has/have, or the answer is yes/no;
- **factoid**: everything else. Factoid questions keep the tagged conversion above exactly as it is.

For comparison and yes/no questions with evidence, the pipeline passes the current evidence texts, and the model writes one attribute claim per compared entity (e.g. *Vivaha Bandham was released in 1964.*), copying values from the evidence and writing nothing for an entity whose attribute the evidence lacks. FLAN-T5 delimits these claims with inline `main:` tags (no newline token). They get role **main**. Candidates are dropped if they compare entities or say yes/no, name no compared entity, or introduce a capitalized multi-word name or a 4-digit year found in neither the question, the answer nor the evidence. The comparative statement itself is never gated. If no attribute claim survives, or there is no evidence (e.g. `scripts/check_claim_conversion.py`), the unchanged tagged conversion is used.

FLAN-T5 drops letters such as "ø" (*Heetmøller* becomes *Heetmller*). Answer and options are compared after NFKD normalization, removing combining marks, casefolding and dropping non-ASCII characters, as whole words. An answer matching neither option never raises. Claims get the question's original spelling of both options back. The answer itself is not changed.

Records written before this change carry `claim_conversion_version` `tagged-fewshot-v3`. New FLAN-T5 and chat runs record `tagged-fewshot-v3+entity-attributes`.

## Reproducible semantic review

Seven cases in [tests/fixtures/claim_conversion.json](tests/fixtures/claim_conversion.json) cover target relations, entity roles, comparisons, multiple facts, quantities, negative answers, and uncertainty. Each case includes a human review rubric. The tool uses only the question and proposed answer, without gold answers or retrieved evidence.

Run on the intended XL environment before adopting a new prompt:

```bash
python -m scripts.check_claim_conversion --model google/flan-t5-xl --revision 7d6315df2c2fb742f0f5b556879d730926ca9001 --device cuda --compare-previous --output runs/claim-conversion-xl-review.json
```

For a local Small diagnostic, use `--model google/flan-t5-small --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab --device cpu`. With checkpoints already cached, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` to avoid network requests. Windows uses `.venv/Scripts/python.exe`.

The report contains the current outputs (parsed claims with roles and the raw decoder text), the optional previous untagged-prompt outputs, generation errors, model metadata, and the previous instruction. It deliberately does not assign semantic pass/fail from substring or exact-string matches. Review whether every answer fact and identifying condition is preserved with the correct roles and polarity, without adding information. A claim receiving a high MiniCheck score does not establish conversion fidelity.

An earlier rules-only candidate instruction (no examples) regressed on Small and was dropped. XL comparison of the tagged prompt against the previous prompt remains outstanding because the local machine lacks the memory for XL; run it on Colab. Review main claims for the asked relation and polarity, and condition claims for correct entity roles (e.g. the mill, not the town, closed in 1979).
