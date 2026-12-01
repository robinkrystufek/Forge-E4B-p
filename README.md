# Forge-E4B-p

**Deployment-native adaptation of mixed-precision Gemma models**

*Fixed-grid quantization-aware training, behavioral control tokens, and native LiteRT-LM deployment with MTP.*

A reproducible experimental project exploring behavioral control-token learning, fixed-scale LoRA adaptation and text-only deployment of Google's Gemma 4 E4B mobile-QAT model while preserving the original mixed INT2/INT4/INT8 representation and official multi-token prediction (MTP) drafter.

[Trial 3](#trial-3--learning-a-reserved-int2-behavioral-control-token) · [Trial 2](#trial-2--removal-of-vision-and-audio-towers) · [Trial 1](#trial-1--fixed-scale-lora-proof-of-concept) · [Benchmarks](#mtp-performance) · [Reproduce](#reproduce-it) · [Repository layout](#repository-layout) · [MIT license](LICENSE) · [Upstream attribution and model terms](docs/TRIAL3_ATTRIBUTION.md)

---

| **6** | **100%** | **71.7%** | **3.15 GB** |
| :---: | :---: | :---: | :---: |
| Training requests | Final-test JSON initiation (180/180) | Final-test exact routing (129/180) | Unchanged native package size |

> **Scope:** Trial 3 is the flagship behavioral adaptation experiment. Trial 2 establishes the text-only deployment foundation; Trial 1 documents the initial synthetic fixed-scale LoRA proof of concept. None establishes production-quality generalization.

## Experimental showcase

| Trial | Intervention | Result | Evidence |
| :--- | :--- | :--- | :--- |
| **3 · Reserved control token** (Nov 29–30) | Six-request joint INT2/INT4 fixed-grid adaptation | Frozen final test: 180/180 JSON initiation, 178/180 valid schemas, 129/180 exact routes (71.7%); 3.15 GB unchanged size | [Method](docs/INT2_CONTROL_TOKEN_QAT.md) |
| **2 · Removal of vision and audio towers** (Nov 26) | No training or weight replacement; remove six multimodal graph sections | 3.15 GB package (13.92% smaller than official); all four retained logical graphs and payloads match | [Method](docs/TEXT_ONLY_PACKAGING_20261126.md) · [Results](repro/results/stock_qat_textonly_20261126/RESULTS.md) |
| **1 · Fixed-scale LoRA POC** (Nov 24) | One synthetic optimizer update; patch original packed graph | 127 INT4 values changed; 3.49 GB package; MTP retained | [Reproduction](repro/results/POC_REPRODUCTION_20261124.md) |

Trial 2 uses the official stock package, **not** the Trial 1 LoRA artifact. Trial 3 has its own matched zero-update baseline. The interventions are independent.

## Trial 3 · Learning a reserved INT2 behavioral control token

**Experimental proof of concept, not a production classifier.** The existing reserved token `<unused100>` (ID 256012) was initialized from the ordinary mean of “JSON routing only” and adapted jointly with 258 fixed-grid INT4 projections (rank-16 LoRA). Six training requests, one per intent, used completion-only cross-entropy through EOT, seed 17026. There is no codebook or natural-language routing instruction in the inference prompt.

**Headline result — frozen final test (180 requests per package):** 180/180 JSON initiations (100%), 178/180 valid schemas (98.9%), 159/180 recognized codes (88.3%) and **129/180 exact routes (71.7%)**, versus 0/180 on all four metrics for the matched zero-update baseline. Both packages are exactly 3,150,102,528 bytes (3.15 GB), unchanged in size. [Final-test record](repro/results/trial3_int2_control_token/FINAL_TEST.md).

**Matched native GPU development and final-test comparison:** the development panel (60 requests per package) was previously inspected but not used for optimizer updates; the separate frozen final test contains 180 requests per package.

![Trial 3 native GPU routing, update 50: development (60 requests) versus frozen final test (180 requests). JSON initiation 100% versus 100%, schema validity 98.3% versus 98.9%, recognized code 85.0% versus 88.3%, and exact classification 55.0% versus 71.7%. Zero-update baseline is 0% on all four metrics in both panels.](docs/assets/trial3-routing.svg)

| Metric | Development baseline | Development update 50 | Final-test baseline | Final-test update 50 |
| :--- | ---: | ---: | ---: | ---: |
| JSON initiation | 0/60 | 60/60 (100%) | 0/180 | 180/180 (100%) |
| Correct schema | 0/60 | 59/60 (98.3%) | 0/180 | 178/180 (98.9%) |
| Recognized arbitrary code | 0/60 | 51/60 (85.0%) | 0/180 | 159/180 (88.3%) |
| Exact classification | 0/60 | 33/60 (55.0%) | 0/180 | 129/180 (71.7%) |

The clean profile was LiteRT-LM 0.19.2 GPU, context 4096, 32-token cap, greedy top-k 1, top-p 1, temperature 1, seed 42, thinking/tools/MTP disabled. Translation remains the weakest class (0/10 development, 2/30 final test). This is strong format activation but imperfect classification.

All eight pre-existing ambiguity/typo flags retain their official labels. All 360 final-test journal records were independently rescored; frozen membership and receipt hashes were verified. No additional training or checkpoint selection occurred.

**Training trajectory** (completion cross-entropy): 6.147312 at update 0 → 5.267090 at 5 → 3.696726 at 10 → 1.053308 at 25 → 0.0008763 at 50. Greedy exact training outputs changed from 0/6 at update 25 to 6/6 at update 50, triggering the predefined early-stop rule. Matched native CPU training output reproduced 0/6 versus 6/6 exact. Both text-only packages contain exactly **3,150,102,528 bytes**; this is package size, not runtime RAM. Fixed INT2/INT4 scales, non-target payloads and the MTP drafter were preserved in the historical export/readback. The trained package retains the registered tokenizer without vocabulary expansion.

**Parameter-state ablation** (12 development requests, training backend, no further optimization):

![Trial 3 four-state ablation: percentage bars for JSON initiation, schema, recognized code and exact route on 12 development requests per state.](docs/assets/trial3-ablation.svg)

| Effective state | JSON initiation | Exact route |
| :--- | ---: | ---: |
| Initial INT2 + original INT4 | 0/12 | 0/12 |
| Trained INT2 + original INT4 | 10/12 | 0/12 |
| Initial INT2 + trained INT4 | 6/12 | 2/12 |
| Joint trained INT2 + INT4 | 12/12 | 6/12 |

The separately recorded no-system panel (60 requests per package, thinking/tools enabled, MTP requested on) had no unwanted routing JSON or recognized-code leakage. Mean token Jaccard was 0.404 → 0.387, ROUGE-L 0.402 → 0.388. These are lexical diagnostics, not semantic retention. **Paired conversational regression assessment (single model-assisted reviewer, 60 pairs):** mean quality 8.03 → 8.10/10; 16 baseline wins, 30 equal scores, 14 trained wins. Hallucination/capability flags occurred in 13 → 8 answers (material flags 4 → 3); neither package falsely claimed a completed external action. Mean visible words fell 58.6 → 48.7. The paired quality-change bootstrap interval was −0.23 to +0.40 points. No clear overall regression was observed on this panel, but this does not establish equivalence or general retention. See the [technical assessment](docs/INT2_CONTROL_TOKEN_QAT.md#final-test-and-no-system-semantic-assessment) for the rubric, category changes and limitations. No mobile execution of this checkpoint or native token-ID/finish-reason evidence is available.

[Technical method and limitations](docs/INT2_CONTROL_TOKEN_QAT.md) · [Numerical evidence](repro/results/trial3_int2_control_token/metrics.json) · [Standalone reproduction](repro/trial3/README.md).

**Full standalone reproduction succeeded** (Windows, 2026-12-01 UTC): 48/48 regression executions, the same 50-update early stop and training loss trajectory, and exactly the historical native development counts (0/60 versus 33/60 exact). Both 3.15 GB packages passed native readback, but full container SHA-256 values differ from the historical pair. This is behavioral/numerical reproduction, not byte-identical reproduction. The receipt lacks the exact tested candidate revision; see the [sanitized reproduction record](repro/results/trial3_int2_control_token/CLEANROOM_REPRODUCTION.md) for scope and artifact identities.

### MTP performance

### Trial 3 · Reserved control-token adaptation

![Trial 3 MTP throughput on RTX 4090: zero-update and update-50 packages, MTP off/on, mean decode tokens per second and within-package speedups for narration and routing.](docs/assets/trial3-mtp-throughput.svg)

| Workload | Package | N per mode | MTP off (tok/s) | MTP on (tok/s) | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Long narration | Zero-update baseline | 1 | 117.12 | 184.35 | **1.57×** |
| Long narration | Update 50 | 1 | 117.04 | 185.72 | **1.59×** |
| Reserved-token routing | Zero-update baseline | 6 | 112.60 | 167.52 | **1.49×** |
| Reserved-token routing | Update 50 | 6 | 99.13 | 62.14 | **0.63×** |
| Ordinary language | Zero-update baseline | 1 | 13.52 | 0.85 | **0.06×** |
| Ordinary language | Update 50 | 1 | 11.21 | 0.82 | **0.07×** |

These are SDK mean decode rates, not medians or an end-to-end latency comparison. RTX 4090 GPU (WebGPU/D3D12), LiteRT-LM 0.19.2. Narration and ordinary language each have one case per package/mode; routing uses the six training requests, not development requests. No observed ranges were recorded in the compact evidence. The update-50 narrator generated 385 tokens in each mode, whereas routing and ordinary-language lengths vary. MTP improved the long narration case, but slowed trained routing and the very short ordinary-language cases. Visible output matched exactly in only 9/16 paired comparisons. This separate exploratory benchmark is not the clean 60-request routing evaluation, and does not establish a general MTP speedup or semantic equivalence.

The ordinary-language row is a single non-routing smoke-test request from the original LoRA POC fixture (`poc-0001`), with no system instruction or reserved control token and a 32-token output cap. It produced only two decoded tokens with MTP off and one with MTP on in both packages. Such tiny completions are dominated by fixed overhead and provide no reliable estimate of sustained ordinary-language throughput; they are retained in the table for completeness but omitted from the chart.

## Trial 2 · Removal of vision and audio towers

**Deployment foundation.** Independent text-only packaging of the untrained official stock package, with native readback and mobile benchmarking.

![Trial 2 MTP throughput: official stock and text-only stock, RTX 4090 and Pixel 10 Pro GPU; medians and observed ranges with sample counts, separate device axes.](docs/assets/mtp-throughput-textonly.svg)

| Backend | Package | N off/on | MTP off (tok/s) | MTP on (tok/s) | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| RTX 4090 GPU | Official stock | 3/3 | 110.26 (107.53–111.56) | 153.27 (99.18–156.19) | **1.39×** |
| RTX 4090 GPU | Text-only stock | 3/3 | 111.61 (106.96–111.68) | 144.32 (109.98–156.21) | **1.29×** |
| Pixel 10 Pro GPU | Official stock | 3/3 | 7.76 (6.45–7.80) | 13.35 (13.11–13.43) | **1.72×** |
| Pixel 10 Pro GPU | Text-only stock | 4/5 | 7.64 (7.55–7.65) | 13.26 (12.94–13.29) | **1.74×** |

All values are median (observed min–max); whiskers are not uncertainty intervals. RTX 4090: LiteRT-LM 0.19.2, 453 input tokens, 4096 context, top-k 64/top-p 0.95/temperature 1. Pixel: probe v113, LiteRT-LM 0.19.1 / LiteRT 2.3.2, GPU/model-default precision, 458 input tokens, 1024 requested context with dynamic maximum 4096, 441 generated tokens. Both use the narrator fixture and a 500-token output ceiling. Trial 1 and Trial 2 were separate sessions with different Pixel profiles and summary statistics; compare MTP modes within each configuration, not the trials as a controlled head-to-head experiment.

**Packaging result:** 3,659,530,240 → 3,150,102,528 bytes (−13.92%); the decrease includes removal of multimodal data and builder deduplication of shared embedding data. 345 unique retained source quantized tensors and all four final logical text/MTP graphs match. The CPU greedy panel (MTP off, up to 128 generated tokens) matched decoded text in 12/12 cases. Native token IDs and logits were unavailable.

**Long-context validation:** both packages completed GPU inference at requested/max context 4096 with MTP off/on. In the controlled MTP-on benchmark (fresh app process and absent compiled cache per run, two runs per package), mean inference-window peak PSS was 4,152 vs 4,179 MiB (official vs text-only; +0.65%), and decode throughput was 18.45 vs 18.20 tok/s (−1.35%). See the [matched long-context results](repro/results/stock_qat_textonly_20261126/RESULTS.md#matched-mtp-on-memory-repeat).

## Trial 1 · Fixed-scale LoRA proof of concept

**Foundational engineering proof of concept.** Retained for its minimal synthetic reproduction and historical provenance; Trial 3 extends the demonstrated adaptation scope.

### Workflow

The adaptation retains the original quantization grid. Only audited packed weight payloads in the official LiteRT-LM graph are patched; package metadata and the MTP drafter are preserved.

![Five-step workflow: inspect pinned mixed-bit weights, prepare masked chat examples, adapt and merge at fixed scales, patch and repack the official graph while preserving MTP, and validate CPU/GPU inference and narrator throughput.](docs/assets/workflow.svg)

The workflow supports exact source-weight round-tripping, masked chat preparation, fixed-scale LoRA merging, audited graph patching and inference validation without converting the source checkpoint to uniform precision.

### Validation

The [clean reproduction record](repro/results/POC_REPRODUCTION_20261124.md) documents a run from a fresh checkout on November 24, 2026.

| Check | Observed result |
| :--- | :--- |
| Source round-trip | Bit-exact across all 613 packed weight tensors |
| Synthetic LoRA update | One optimizer update; finite loss and nonzero adapter gradients |
| Fixed-scale merge | 127 INT4 values changed in one tensor; INT2 and INT8 unchanged |
| Graph patch | Packed merge hashes match; bytes outside target payloads unchanged |
| LiteRT-LM package | 20 sections, 3,492,003,840 bytes; original config, tokenizer and MTP drafter retained |
| Functional inference | CPU and RTX 4090 GPU smoke tests generated the expected response |

![Decode throughput with MTP off and on for all five benchmark configurations: PC CPU stock and LoRA POC, RTX 4090 stock and LoRA POC, and Pixel 10 Pro GPU LoRA POC. PC medians and Pixel means are distinguished; N is shown per mode. All bars share a zero-based linear scale and error bars show observed min–max ranges.](docs/assets/mtp-throughput.svg)

| Backend | Package | Statistic | N per mode | MTP off (tok/s) | MTP on (tok/s) | Speedup | TTFT off (s) | TTFT on (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PC CPU | Official stock | Median | 3 | 13.73 (12.88–13.86) | 17.45 (17.16–17.46) | **1.27×** (+27.1%) | 2.16 (2.14–2.67) | 2.01 (2.00–2.16) |
| PC CPU | LoRA POC | Median | 3 | 14.59 (14.56–14.70) | 18.90 (18.63–18.96) | **1.30×** (+29.6%) | 2.105 (2.068–2.476) | 1.973 (1.964–2.108) |
| RTX 4090 | Official stock | Median | 3 | 111.45 (108.41–111.58) | 154.48 (100.92–154.91) | **1.39×** (+38.6%) | 0.12 (0.12–0.84) | 0.12 (0.12–1.47) |
| RTX 4090 | LoRA POC | Median | 3 | 110.91 (107.54–111.53) | 151.62 (110.74–153.91) | **1.37×** (+36.7%) | 0.120 (0.120–0.765) | 0.119 (0.117–1.205) |
| Pixel 10 Pro GPU | LoRA POC | Mean | 4 | 7.7 (7.5–7.8) | 12.8 (12.7–13.0) | **1.66×** (+66.2%) | 2.85 (2.52–3.03) | 2.77 (2.42–2.98) |

Values are **median (min–max)** of valid generations for the PC configurations. **Pixel values are mean (min–max):** individual run measurements are not included in the reproduction record, so exact medians cannot be reported. N is the number of generations per MTP mode (32 generations total across all configurations). Speedup is the ratio of the reported central statistics; the table ranges and chart whiskers are observed extrema, not confidence intervals or standard deviations.

**Benchmark protocol.** All runs used the registered Forge-GM `benchmark.narrator` v1 fixture, a 4,096-token context, 500-token output ceiling and disabled thinking; every generation passed the 200-token validity floor. TTFT denotes time to first token.

- **PC:** LiteRT-LM 0.19.2, CPU (XNNPACK for the stock baseline) and RTX 4090 (WebGPU/Dawn over Direct3D 12), three runs per package/backend/MTP mode. The explicit sampler used top-k 64, top-p 0.95 and temperature 1.0. Cold-start samples remain included in the medians. Stock drafter success was 41.9% on CPU and 47.6% on GPU; POC drafter success was 47.6% and 46.4%, respectively.
- **Pixel:** Android 17, Forge GM 1.0-v116, LiteRT-LM 0.19.1 / LiteRT 2.3.2, GPU with model-default precision and sampler, four valid serial runs per mode. The transferred POC package was verified by SHA-256 and the app reported MTP effective off/on as configured. Mean generation time decreased from 59.88 s (59.08–61.49) to 37.09 s (36.26–37.74), a **38.1% reduction**, with 440 → 441 output tokens. Total time excludes engine/model initialization.

These are separate within-configuration MTP comparisons. PC results use medians and Pixel results use means; the differing runtimes and samplers preclude a controlled cross-device comparison. Output lengths vary with natural generation endings. No Pixel CPU or stock Pixel results were collected in Trial 1, and these measurements do not establish model quality.

**Full evidence:** [LoRA POC PC](repro/results/POC_REPRODUCTION_20261124.md#app-aligned-narrator-benchmark) · [Official stock PC](repro/results/POC_REPRODUCTION_20261124.md#stock-official-e4b-pc-baseline) · [Pixel GPU](repro/results/POC_REPRODUCTION_20261124.md#pixel-10-pro-gpu-mtp-benchmark) · [Pixel engine and metric collection](docs/MOBILE_QAT_LORA_TO_MIXED_BIT_LITERT_LM.md#6b-pixel-10-pro-gpu-mtp-benchmark). The records retain package hashes, per-run values or available ranges, and exact settings.

## Reproduce it

**Trial 3:** [Standalone reproduction workflow](repro/trial3/README.md) · [Verified clean-room record](repro/results/trial3_int2_control_token/CLEANROOM_REPRODUCTION.md) · [Final test](repro/results/trial3_int2_control_token/FINAL_TEST.md).

**Trial 2:** [Text-only packaging and reproduction](docs/TEXT_ONLY_PACKAGING_20261126.md#reproduction-commands) (no training required).

**Trial 1:** [Clean proof-of-concept reproduction instructions](docs/MOBILE_QAT_LORA_TO_MIXED_BIT_LITERT_LM.md#clean-proof-of-concept-reproduction-repository-tracked-inputs)

The Trial 1 clean proof of concept was executed from a fresh clone with fresh pinned environments and publicly downloadable model inputs on November 24, 2026. All required implementation code, synthetic fixtures and provenance mapping are tracked here. No private workstation, private corpus or separate development repository is required for the documented POC. The implementation guide separates the canonical runnable procedure from historical R14-D/P10 results. The validated platform is Windows with a compatible NVIDIA GPU for training; other environments have not been established by this record.

| Environment | Tested configuration |
| :--- | :--- |
| Training | Python 3.11, pinned PyTorch / Transformers stack |
| Export and inference | Separate pinned environment, LiteRT-LM and builder 0.19.2 |
| Host | Windows, NVIDIA RTX 4090; inference via CPU or WebGPU/Dawn over Direct3D 12 |
| Inputs | Pinned mobile-QAT checkpoint and stock LiteRT-LM bundle; external downloads |

## License and upstream attribution

Original software and associated original documentation: [MIT license](LICENSE). Upstream models, datasets and dependencies retain their respective terms; see [Attribution and model terms](docs/TRIAL3_ATTRIBUTION.md).

## Repository layout

| Path | Purpose |
| :--- | :--- |
| [`docs/INT2_CONTROL_TOKEN_QAT.md`](docs/INT2_CONTROL_TOKEN_QAT.md) | Trial 3 technical guide and results |
| [`repro/trial3/`](repro/trial3/) | Standalone fixed-grid adaptation and evaluation |
| [`docs/TEXT_ONLY_PACKAGING_20261126.md`](docs/TEXT_ONLY_PACKAGING_20261126.md) | Trial 2 stock text-only package, audits and reproduction |
| [`docs/MOBILE_QAT_LORA_TO_MIXED_BIT_LITERT_LM.md`](docs/MOBILE_QAT_LORA_TO_MIXED_BIT_LITERT_LM.md) | Trial 1 implementation guide and clean-checkout instructions |
| [`repro/scripts/`](repro/scripts/) | Download, inspect, prepare, train, merge, patch, package and benchmark |
| [`repro/fixtures/`](repro/fixtures/) | Synthetic chat sample, provenance mapping and exact narrator prompt |
| [`repro/requirements-training.lock`](repro/requirements-training.lock) | Pinned training dependencies |
| [`repro/requirements-export.lock`](repro/requirements-export.lock) | Pinned export dependencies |
| [`repro/results/`](repro/results/) | Reproduction evidence, hashes, audits and benchmark results |

Model downloads and environments are intentionally excluded from Git. The Trial 1 training fixture is synthetic; Trial 3 uses frozen selections from the public CLINC150 corpus; use an access-controlled corpus for private data and follow the guide's split and masking requirements.

---

Upstream references: [Gemma mobile-QAT checkpoint (pinned revision)](https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-transformers/tree/8e3ac78f1a4a97c19f5f194ab362a2206f71d961) · [Stock LiteRT-LM bundle (pinned revision)](https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/tree/f254b5ba6e36f7d89cc7892e268e9877bc20f0a0) · [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)
