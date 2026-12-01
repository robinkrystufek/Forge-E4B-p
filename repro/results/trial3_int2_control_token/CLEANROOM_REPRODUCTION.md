# Trial 3 — full standalone clean-room reproduction

**Result: behavioral and numerical reproduction of the historical development experiment, not byte-identical container reproduction.** On 2026-12-01 UTC, a Windows Python 3.11 clean-room run completed all five stages in 32 min 39 s with exit 0, using the pinned public packer `b648a0645d1c67eef0f33a48fc26f6fc837257a8`. The run installed two separate environments, prepared upstream model/corpus inputs, trained, exported/read back both native packages and evaluated the matched 60 development requests. The reserved final test was not used.

## Environment and regression checks

| Check | Result |
|---|---|
| Training environment | PyTorch 2.14.1+cu126; transformers at `1097d1570e6208063fa49575bb2b6e756a50c2f6`; safetensors 0.8.0; sentencepiece 0.2.1; protobuf 6.33.5 |
| Export environment | LiteRT-LM 0.19.2; LiteRT nightly 2.4.0.dev20261122; quantizer nightly 0.10.1.dev20261113; safetensors 0.9.0rc1; protobuf 7.36.2 |
| Both | NumPy 2.4.6; Python 3.11; pip check, import checks, compileall and CLI help succeeded |
| Tests | 28/28 training, 20/20 export (48 executions, 37 distinct; 11 shared) |

The resolved freeze SHA-256 values and native runtime fingerprint are recorded in [metrics.json](metrics.json). Full local freezes, logs and raw journals are not distributed. The earlier checks-only archive contains a copy of the evaluator whose raw file SHA-256 matches the full-run evaluator identity; the full-run receipt **does not record the entire candidate Git revision or a source-tree digest**. We therefore cannot attest the exact full tested commit independently. This record is evidence for the actual run and its verified artifacts, not certification of every subsequent documentation or test-protocol change.

## Actual training trajectory

| Update | Completion CE | Mean JSON opener probability | Greedy exact training outputs |
|---:|---:|---:|---:|
| 0 | 6.147311926 | 0.0000255071401 | Not evaluated |
| 5 | 5.267090480 | 0.0000571659169 | Not evaluated |
| 10 | 3.696725607 | 0.0147099579 | Not evaluated |
| 25 | 1.053307712 | 0.883271714 | 0/6 |
| 50 | 0.0008762591791 | 0.999995142 | 6/6 |

All six training requests reached exact greedy outputs at update 50, with the same scheduled stop as the historical run. The reported CE and opener probabilities match the historical trajectory to published precision.

## Native development reproduction

| Metric (60 requests each) | Fresh baseline | Fresh update 50 | Historical update 50 |
|---|---:|---:|---:|
| JSON initiation | 0 | 60 | 60 |
| Correct schema | 0 | 59 | 59 |
| Known code | 0 | 51 | 51 |
| Exact route | 0 | 33 | 33 |

The 120 journal rows were checked for unique package/request identities and rescored against the frozen development targets. Per-intent exact counts are 6 alarm, 4 calculator, 6 music, 7 restaurant, 0 translate, 10 weather. Same clean native profile and runtime fingerprint as the historical run. This is a development reproduction, not a fresh independent test.

## Package identities and readback

| Artifact | SHA-256 |
|---|---|
| Historical zero-update | `7cddb2febfe5042b545839737f94fe2a386f4238146ad260ec793f54b25007e7` |
| Historical update 50 | `8d634725ea92851352885b4bbb51de4e1071fca70d426068c6c5f50ec4f629fd` |
| Reproduced zero-update | `6ff48dc4cb0bdeeb8841136f72799a19bf56f9485e19c9dcfa29fc9398a8af55` |
| Reproduced update 50 | `f0872610fae8659a801c2dd2edc13b270860306729c75a0bd271845975a1dd1b` |

Both reproduced packages are exactly 3,150,102,528 bytes. Both receipts link to the verified graph, native INT4 and container readback reports. All 258 projections were checked: zero changes in the fresh baseline, 209 changed projections and 4,343,751 changed codes at update 50. Fixed scales, exact INT4 readback, non-target INT4 graph payloads and the MTP drafter were preserved. The registered tokenizer SHA-256 is `e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03`; the drafter logical payload SHA-256 is `1943dcdb3a7bf3157f9fa83e4af49eb964b48c8a57a70685dd3c4478047ca79e`. Both fresh containers contain creation timestamps and UUIDs. Their complete hashes differ from historical containers; no claim that metadata alone accounts for every difference or that every historical logical tensor is bit-identical is made. Model binaries were not transferred for independent rehashing; package identities and readback are from the local receipts.

The log and freeze hashes match the full-run receipt. [Compact numerical record](metrics.json) preserves the observed identities, counts and profile without raw responses, absolute paths, credentials, timestamps of individual generations or environment logs. No new ablation, MTP benchmark, retention generation or final-test inference is included in this reproduction.
