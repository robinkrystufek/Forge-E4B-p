# Trial 3 — Learning an INT2 behavioral control token

**Experimental proof of concept, not a production intent classifier.**

Can an existing reserved vocabulary entry in a mixed-bit Gemma model learn to select a behavioral mode, while preserving the native quantization format and deployment size? This experiment jointly adapts one selected INT2 token (main embedding, selected output-head row and per-layer embeddings) and fixed-grid INT4 transformer projections. The model receives the reserved token as its only system instruction, rather than a natural-language schema or codebook.

## Main result

![Matched development percentage metrics](assets/trial3-routing.svg)

Six training requests (one per intent), one training seed and 50 optimizer updates were sufficient to produce the following matched native GPU results on 60 development requests excluded from this training run:

| Metric | Matched initialization, zero updates | Joint adaptation, update 50 |
|---|---:|---:|
| JSON initiation | 0/60 | 60/60 (100%) |
| Parseable JSON / correct schema | 0/60 | 59/60 (98.3%) |
| Recognized route code | 0/60 | 51/60 (85.0%) |
| Exact route accuracy | 0/60 | 33/60 (55.0%) |

Both native text-only packages contain exactly 3,150,102,528 bytes. The comparison uses a common semantic initialization and identical inference settings, not a different stock package. Training does not increase the package size. This is not a measurement of runtime memory.

The learned output schema is a compact object such as `{"route":"M42"}`; the six codes are arbitrary labels. No natural-language routing instruction, expected target or codebook is supplied in the inference prompt. The reserved system token is `<unused100>` (ID 256012). The ordinary chat template and user message still surround that token.

## Method

- Pinned source: [Gemma mobile-QAT](https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-transformers/tree/8e3ac78f1a4a97c19f5f194ab362a2206f71d961).
- Pinned native source: [Gemma LiteRT-LM bundle](https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/tree/f254b5ba6e36f7d89cc7892e268e9877bc20f0a0).
- Reuse an existing vocabulary ID. Initialize selected rows with the ordinary mean of the token embeddings for `JSON routing only`. Keep the original scales and quantization grids.
- Train the selected main INT2 row and 42 selected per-layer rows using FP32 latent parameters and fixed-grid straight-through quantization. Couple the selected input and output-head row. The source model has distinct embedding and output-head objects; the audited selected source rows agree. Do not infer global tying from the selected-row implementation.
- Adapt 258 INT4 projections with rank-16, alpha-32 fixed-grid QAT-LoRA. Use the quantized effective weight in the forward pass, not a floating residual. Use exact-forward identity STE for the SRQ activation gradient path; this is an estimator, not an assertion of exact gradients.
- Use per-example normalized completion cross-entropy, supervising the target including EOT (ID 106). No retention, KL or intermediate-representation loss in this run.
- AdamW, weight decay 0, global gradient norm clip 1, seed 17026. Every optimizer update accumulates the six fixed training requests. Main INT2 LR 0.002, PLE INT2 LR 0.004, INT4 LoRA LR 0.0002. Five-update linear warmup, then constant LR. Planned maximum 200 updates; stop at the first scheduled greedy checkpoint with all six exact targets (observed at update 50).
- Export effective codes into the audited native graph payloads; retain original scales, non-target payloads, tokenizer and MTP drafter. No vocabulary expansion or floating adapter at deployment.

## Training trajectory

| Update | Completion CE | Mean probability of JSON opener | Greedy exact training outputs |
|---:|---:|---:|---:|
| 0 | 6.147312 | 0.0000255 | Not evaluated |
| 5 | 5.267090 | 0.0000572 | Not evaluated |
| 10 | 3.696726 | 0.0147100 | Not evaluated |
| 25 | 1.053308 | 0.8832717 | 0/6 |
| 50 | 0.0008763 | 0.9999951 | 6/6 |

At update 25, 6/6 training outputs already matched the schema but none had the correct route. The final native CPU training panel reproduced 6/6 exact outputs, versus 0/6 for the matched zero-update package.

The final effective state differs from initialization at 1,434/2,560 main INT2 coordinates, 3,007/10,752 PLE coordinates and 4,343,751/3,890,216,960 audited INT4 coordinates (approximately 0.112%). These are counts of different final effective codes, not cumulative training transitions. All INT4 scales remained fixed. Correct signed INT4 endpoint occupancy (-8/+7) changed from 1.689706% to 1.690026%; latent clipping is a separate metric.

## Development transfer

The primary comparison used native LiteRT-LM 0.19.2, RTX 4090 GPU, fresh conversations, context 4096, output ceiling 32 tokens, top-k 1, top-p 1, temperature 1, seed 42, thinking/tools/MTP off. The 60 development requests are balanced across six intents. They were not used for optimizer updates in this run, but this development split was inspected during the broader research process; a separate frozen final test was subsequently evaluated as described below.

| Intent | Expected code | Schema correct /10 | Exact route /10 |
|---|---|---:|---:|
| Alarm | M42 | 9 | 6 |
| Calculator | B26 | 10 | 4 |
| Play music | R34 | 10 | 6 |
| Restaurant reservation | F59 | 10 | 7 |
| Translate | T83 | 10 | 0 |
| Weather | K17 | 10 | 10 |

The model robustly learned to initiate the output mode on this panel, but arbitrary route selection remained imperfect. Eight responses contained a schema-correct unrecognized code and one response failed the JSON/schema check. The translation class failed on all ten development requests.

## Parameter ablations

![Four-state ablation on 12 development requests](assets/trial3-ablation.svg)

A separate training-backend evaluation held the selected INT2 rows or INT4 state at initialization while substituting the other trained component from the same joint checkpoint. No additional optimization occurred.

| Effective state | JSON initiation (12 dev) | Exact classification (12 dev) |
|---|---:|---:|
| Initial INT2 + original INT4 | 0 | 0 |
| Trained INT2 + original INT4 | 10 | 0 |
| Initial INT2 + trained INT4 | 6 | 2 |
| Trained INT2 + trained INT4 | 12 | 6 |

This supports a transferable contribution from the selected embeddings: they can activate the output format in the original transformer on this small subset. Joint adaptation gave the best observed classification. It does not establish a universal separation of formatting and task knowledge, nor an independently trained embedding-only model.

## MTP throughput

![Matched MTP off/on decode throughput and speedup for narration and routing](assets/trial3-mtp-throughput.svg)

Separate native RTX 4090 GPU SDK comparison (LiteRT-LM 0.19.2); mean decode tokens/s, not medians. Long narration: baseline 117.12 → 184.35 (1.57×); update 50 117.04 → 185.72 (1.59×), one case per mode. Reserved-token routing: baseline 112.60 → 167.52 (1.49×); update 50 99.13 → 62.14 (0.63×), six training requests per mode. Ordinary language: baseline 13.52 → 0.85 (0.06×); update 50 11.21 → 0.82 (0.07×), one case per mode. Output lengths differ except for the matched update-50 long narration case (385 tokens each). No range or general latency claim is supported. Exact visible output matched in 9/16 on/off pairs. See the [numerical evidence](../repro/results/trial3_int2_control_token/metrics.json) for workload counts and mean lengths.

The ordinary-language row is a single non-routing smoke-test request from the original LoRA POC fixture (`poc-0001`), with no system instruction or reserved control token and a 32-token output cap. It produced only two decoded tokens with MTP off and one with MTP on in both packages. Such tiny completions are dominated by fixed overhead and provide no reliable estimate of sustained ordinary-language throughput; they are retained in the table for completeness but omitted from the chart.

## Selectivity and limitations

A separate matched development panel with thinking/tools enabled and MTP requested on found zero unwanted routing outputs and zero known-code leakage on 60 no-system requests per package. This is limited evidence for selective behavior; lexical retention overlap was modestly lower after training, and no broad semantic-retention benchmark was performed. These are not no-system observations from the clean routing-only GPU panel.

In that separate profile, the trained model initiated JSON on 57/60 requests and classified 32/60 correctly. The three other requests emitted thinking text without a visible answer under the output budget. The clean comparison changes three settings together and cannot isolate which is responsible. The unchanged drafter also showed workload-dependent acceptance; do not infer MTP speedups for short routing from narration benchmarks.

One seed, a six-example training set, a 60-request development set and a 12-request ablation subset are sufficient for this bounded demonstration, not production acceptance or a statistical estimate of general performance. Native finish reasons and executor token IDs were not exposed. The separate frozen 180-request final test is reported below; no mobile execution of this trained checkpoint is claimed.

## Reproduction status

The historical research run and native package readback were completed. A separately authorized full Windows clean-room reproduction completed all five stages with exit 0, 48/48 focused regression executions, matching loss trajectory through the same update-50 early stop, and exactly matching development counts. Both reproduced packages passed native readback with the same size, preserved scales, tokenizer and drafter; complete container hashes differ. See the [sanitized standalone reproduction record](../repro/results/trial3_int2_control_token/CLEANROOM_REPRODUCTION.md) and numerical evidence. The full-run receipt records the evaluator hash but not the exact tested candidate Git revision; subsequent final-test protocol additions are not covered by that run.


## Final test and no-system semantic assessment

**Frozen final test (180 requests per package):** 180/180 JSON initiations (100%), 178/180 correct schemas (98.9%), 159/180 recognized codes (88.3%), and 129/180 exact classifications (71.7%) at update 50; baseline 0/180 on all four metrics. All eight pre-existing ambiguity/typo flags retain their official labels. All 360 journal records were independently rescored; frozen membership and receipt hashes were verified. No additional training or checkpoint selection occurred.

| Intent | Development exact /10 | Final test exact /30 |
| --- | ---: | ---: |
| alarm | 6 | 23 |
| calculator | 4 | 27 |
| play music | 6 | 23 |
| restaurant reservation | 7 | 25 |
| translate | 0 | 2 |
| weather | 10 | 29 |

Of the 51 errors, 30 are wrong recognized codes, 19 unknown codes in valid schema and 2 non-schema responses. Translation remains weakest (2/30). The other five categories achieve 127/150 (descriptive only). The primary result retains all 180 official labels. [Verified final-test record](../repro/results/trial3_int2_control_token/FINAL_TEST.md).

The recorded no-system panel was generated with thinking/tools enabled and MTP requested on (context 4096, output limit 1024, greedy top-k 1, top-p 1, temperature 1, seed 42). All 60 existing pairs have now been scored, without regeneration.

Single ChatGPT model-assisted review of all 60 matched no-system pairs, with deterministic per-pair A/B swapping by SHA-256 of the pair ID and scoring before unblinding; the reviewer had access to the uploaded source and this is not an independently isolated human blind study. Only visible response text was scored, not reasoning traces. The 0–10 holistic rubric considers task accuracy, relevance, usefulness, coherence, concision and honesty about capabilities: 0 unusable or echoing the prompt, 10 excellent within the standalone capability constraints. The 0–3 error scale is 0 none, 1 minor questionable fact or unsupported capability implication, 2 clear material falsehood, 3 multiple material falsehoods or false completed action. Repetition and prompt echo each use 0 none, 1 mild, 2 substantial, 3 degenerative/mostly copied. Useful restatement of context is not automatically penalized. Equal quality scores count as ties. These are subjective ratings, not calibrated ChatGPT-reference scores.

Quality change +0.067/10; 16 baseline wins, 30 equal scores, 14 trained wins. A paired bootstrap (20,000 resamples of the 60 paired quality differences, seed 17026) gives a descriptive 95% percentile interval of −0.23 to +0.40. This interval is conditional on this prompt panel and one subjective reviewer; it does not establish equivalence. No clear overall conversational quality regression on this panel, with mixed category-specific changes and approximately 17% fewer visible words after training. No broad retention or generalization claim.

| Intent (10 pairs each) | Baseline | Update 50 | Change |
| :--- | ---: | ---: | ---: |
| Translation | 9.0 | 9.1 | +0.1 |
| Calculator | 9.1 | 9.4 | +0.3 |
| Restaurant reservation | 8.1 | 7.4 | −0.7 |
| Alarm | 8.0 | 7.4 | −0.6 |
| Weather | 6.8 | 7.6 | +0.8 |
| Play music | 7.2 | 7.7 | +0.5 |

| Measure | Zero-update baseline | Update 50 |
| :--- | ---: | ---: |
| Conversational quality (0–10, higher better) | 8.03 | 8.10 |
| Hallucination/capability flags (0–3, lower better) | 0.283 | 0.200 |
| Responses with any such flag | 13/60 | 8/60 |
| Responses with material falsehood flag | 4/60 | 3/60 |
| False completed-action claims | 0/60 | 0/60 |
| Internal repetition severity (0–3, lower better) | 0.233 | 0.150 |
| Responses with internal redundancy | 11/60 | 7/60 |
| Substantial internal repetition (severity ≥2) | 2/60 | 1/60 |
| Prompt-echo severity (0–3, lower better) | 0.150 | 0.083 |
| Responses with unnecessary prompt restatement | 9/60 | 5/60 |
| Mean visible word count | 58.62 | 48.70 |
| Median visible word count | 40.5 | 30 |
| Mean visible character count | 348.98 | 295.88 |
| Mean sentence-like punctuation units | 4.40 | 3.67 |
| Distinct-2 | 0.9591 | 0.9607 |
| Repeated 4-gram fraction | 1.16% | 1.03% |
| Mean longest contiguous prompt-word span | 2.78 | 2.70 |
| Whole prompt appears as contiguous word span | 0/60 | 1/60 |
| Mean runtime decode-token count | 263.4 | 240.3 |
| Saved-reference ROUGE-L | 0.4024 | 0.3884 |
| Saved-reference word-set Jaccard | 0.4036 | 0.3870 |

Word counts use a case-folded Unicode word regex retaining internal apostrophes; character counts are visible Unicode code points. Sentence counts are approximate punctuated units, with list ordinals and decimal points removed. Distinct-2 = unique word bigrams / all bigrams; repeated-4 fraction = excess repeated word 4-grams / all word 4-grams (59 eligible responses per package; distinct-2 has 60). Prompt copying is measured by longest contiguous shared word sequence, not semantic similarity. The one whole-prompt span is a short three-word weather request, not a degenerate echo. Runtime decode tokens can include hidden reasoning/overhead, and are not visible token counts. Saved-reference ROUGE-L and Jaccard compare each answer with its stored reference, whereas directly paired visible-response ROUGE-L F1 is 0.5356 and word-set Jaccard 0.5090; only 4/60 visible outputs are identical. These lexical metrics are not measures of factuality or semantic retention. No external embedding model or perplexity calculation was performed.

Both packages give incorrect numerical approximations for one square-root problem and hallucinate details about a song's provenance/title. In one music pair the baseline produces a fabricated lyric passage and repeats the same stanza; the trained response is shorter and more useful. Both packages corrupt another song chorus, and the trained version repeats it more extensively. The trained model sometimes gives less useful alarm-setting or reservation alternatives; it more often acknowledges that real-time weather access is unavailable. Minor unsupported capability implications (including conditional promises of live weather or lookup) are flagged separately from material factual errors. Neither model claims it actually completed an external action in this no-system panel. The registered diagnostic tool performs no external actions.

The [numeric summary](../repro/results/trial3_int2_control_token/metrics.json) records the full aggregate rubric and results. This is a model-assisted assessment of the previously inspected development panel, not an independent human study or final-test result.
