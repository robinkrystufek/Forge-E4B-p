# Trial 3 — frozen historical final test

Completed 2026-12-01 UTC; exit 0, 115.05 seconds. Original immutable package pair, 180 official requests each, 360 unique responses. No optimizer updates or checkpoint selection. These are historical package results, separate from the fresh standalone reproduction.

**Frozen final test (180 requests per package):** 180/180 JSON initiations (100%), 178/180 correct schemas (98.9%), 159/180 recognized codes (88.3%), and 129/180 exact classifications (71.7%) at update 50; baseline 0/180 on all four metrics. All eight pre-existing ambiguity/typo flags retain their official labels. All 360 journal records were independently rescored; frozen membership and receipt hashes were verified. No additional training or checkpoint selection occurred.

| Metric | Baseline | Update 50 |
| --- | ---: | ---: |
| JSON initiated | 0/180 | 180/180 |
| Parseable JSON | 0/180 | 178/180 |
| Exact schema | 0/180 | 178/180 |
| Recognized code | 0/180 | 159/180 |
| Exact classification | 0/180 | 129/180 |

## Confusion matrix (update 50)

| Official intent | K17 | M42 | T83 | B26 | F59 | R34 | invalid_or_unrecognized | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| alarm | 0 | 23 | 0 | 2 | 0 | 3 | 2 | 30 |
| calculator | 0 | 2 | 0 | 27 | 0 | 0 | 1 | 30 |
| play_music | 0 | 1 | 0 | 4 | 1 | 23 | 1 | 30 |
| restaurant_reservation | 0 | 1 | 0 | 0 | 25 | 0 | 4 | 30 |
| translate | 1 | 10 | 2 | 0 | 0 | 4 | 13 | 30 |
| weather | 29 | 0 | 0 | 0 | 1 | 0 | 0 | 30 |

Baseline: all 180 in invalid/non-JSON, 30 per intent. Trained errors: 30 wrong known codes, 19 unknown valid-schema codes, 2 non-schema responses. Translation 2/30; other five intents 127/150 (descriptive only). The 60-request development panel was inspected during research; the frozen final panel was not used for training or checkpoint selection. All eight pre-existing flags retain official labels. This is a fixed six-intent panel, not production acceptance or broad generalization evidence.

## Verification

All request hashes, indices and labels match the frozen Git selection, with zero train/development request-hash overlap. All 360 package/request keys are unique and complete. Independent parsing reproduced every aggregate, per-intent count and confusion cell. Receipt-linked hashes and identity sidecar match. The actual Windows CRLF evaluator and selection hashes match the corresponding CRLF conversions of staged Git LF blobs. [metrics.json](metrics.json) retains both identities, journal/receipt hashes and inference profile. Package binary and runtime/control identities are attested by the local evaluator; model binaries were not uploaded for independent rehash. Native token IDs and finish reasons are unavailable. No raw corpus text, generated response text or logs are distributed. No new inference or semantic scoring was performed during verification.
