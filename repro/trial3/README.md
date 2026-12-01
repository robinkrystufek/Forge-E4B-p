# Trial 3: standalone fixed-grid control-token example

Experimental, not a production classifier. The historical six-request run reached the original exact-six early-stop criterion at update 50. A subsequent full clean-room run on Windows reproduced the training trajectory and native development metrics; see [the reproduction record](../results/trial3_int2_control_token/CLEANROOM_REPRODUCTION.md). See [the technical guide](../../docs/INT2_CONTROL_TOKEN_QAT.md).

## Requirements and clean-room fixture

Windows, Python 3.11 (launcher `py -3.11`), Git, a suitable NVIDIA CUDA GPU/driver and native LiteRT-LM GPU runtime, adequate disk/RAM/VRAM, Internet access, and upstream model access/terms accepted. The historical GPU was an RTX 4090. Other platforms are not validated.

Double-click `cleanroom.bat` (keep it beside `cleanroom.py`), or run it from a terminal:

```bat
cleanroom.bat
```

With no arguments on Windows, the launcher creates a new timestamped workspace under `D:\Trial3-Cleanroom\`, with a random suffix to prevent collisions. For a different disposable directory, run `cleanroom.bat "X:\disposable\trial3-check"`. The console remains open after completion. The merged stdout/stderr transcript is `validation.log`; `cleanroom-receipt.json` records completed stages, terminal success/failure, exit code, and the log SHA-256. Failures before workspace creation (for example, a missing Python launcher or unavailable drive) are displayed in the console.

The default checks-only mode creates separate training and export venvs, obtains the pristine public packer at `b648a0645d1c67eef0f33a48fc26f6fc837257a8`, installs its pinned dependencies, checks pip resolution/imports/compilation/CLI help, and executes the focused CPU tests. No model weights or GPU computation are used in this mode.

For a fresh complete reproduction (new optimization), obtain separate authorization first and supply an external approval JSON with `authorized: true`, `scope: "fresh-full-training-reproduction"`, and `approval_reference` identifying that approval. Then:

```bat
cleanroom.bat "X:\disposable\trial3-full" --mode full --approval "X:\approved\training.json"
```

The fixture downloads the public inputs using the pinned packer scripts, prepares the six-example objective, trains, exports, verifies readback, and evaluates the 60 development requests. It does not select, materialize or evaluate the reserved final-test records. `--mode prepare` stops after preparation without optimization or inference. The directory must be new or empty; failures stop the run, and all generated files remain there. The fixture is not a resource scheduler. Provision appropriate resource access before starting it, and do not start another instance against the same outputs. Model access may require a preconfigured upstream credential; do not pass credentials on the command line or publish logs.

## Manual environment installation

In PowerShell, choose absolute paths outside the separate pristine packer checkout. The two environments deliberately retain different safetensors versions. The additional training-side SentencePiece/protobuf pins and export build tooling installed successfully in the recorded Windows clean-room run; record your own resolved environment.

```powershell
$work = "X:\disposable\trial3"
$packer = "$work\packer"
git clone https://github.com/robinkrystufek/Forge-E4B-p.git $packer
git -C $packer checkout --detach b648a0645d1c67eef0f33a48fc26f6fc837257a8
py -3.11 -m venv "$work\training-venv"
py -3.11 -m venv "$work\export-venv"
$tp = "$work\training-venv\Scripts\python.exe"
$ep = "$work\export-venv\Scripts\python.exe"
& $tp -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1+cu126
& $tp -m pip install -r "$packer\repro\requirements-training.lock" -r requirements-training-extra.lock wheel==0.45.1
& $ep -m pip install -r "$packer\repro\requirements-export.lock" setuptools==78.1.0 wheel==0.45.1
& $tp -m pip install --no-deps --no-build-isolation -e .
& $ep -m pip install --no-deps --no-build-isolation -e .
& $tp workflow.py check --training-python $tp --export-python $ep
```

Stop if any command returns nonzero. Keep venvs, inputs, outputs and caches outside the pinned packer checkout. Obtain model files with the pinned `download_checkpoint.py`, `download_checkpoint_metadata.py` and `download_stock_litertlm.py` scripts; see `cleanroom.py` for exact arguments. Download [CLINC150 at its frozen revision](https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json). Source: Larson et al., *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction* (EMNLP 2019), CC BY 3.0. Requests are obtained from upstream; only selection identities and route annotations are bundled.

## Explicit stages

With the appropriate paths supplied:

```powershell
& $tp workflow.py prepare --training-python $tp --export-python $ep --work "$work\experiment" --source "$work\inputs\model" --official "$work\inputs\official.litertlm" --clinc "$work\inputs\data_full.json" --packer $packer
& $tp workflow.py train --training-python $tp --work "$work\experiment" --source "$work\inputs\model"
& $tp workflow.py export --training-python $tp --export-python $ep --work "$work\experiment" --source "$work\inputs\model" --packer $packer
& $tp workflow.py evaluate --export-python $ep --work "$work\experiment"
```

Preparation uses the training interpreter for tokenizer registration, the export interpreter for graph/scale mapping, and the training interpreter for the exact objective. Training and CPU effective-code extraction use the training interpreter; packaging/readback and native inference use the export interpreter. A fresh run may reach exact-six at another scheduled checkpoint; export records that actual update and the evaluator labels it accordingly. Use `--historical-target` on export to require update 50 explicitly. No fallback checkpoint or change in the original early-stop rule is allowed.

Resume training only from an intact checkpoint in the same run directory with the identical inputs. **Only load checkpoints you created and trust**; RNG state uses pickle. Evaluator journals bind package hashes, split, profile, runtime, source and authorization. A completed response is never regenerated; an ambiguous interrupted in-flight request or partial journal line fails closed and requires reconciliation, not an automatic retry. The evaluator uses an OS-held exclusive journal lock. Do not run concurrent writers.

Optional historical update-50 four-state ablation: `workflow.py ablate --training-python ... --work ... --source ...` (no optimizer updates; only the two original checkpoint states).

## Separate final-test protocol (historical packages only)

The frozen 180-request test split is never materialized by default, and its eight ambiguity flags do not change official labels. For an explicitly approved historical test only, provide an external JSON authorization containing `authorized: true`, `scope: "historical-final-test-360"`, `approval_reference`, `selection_sha256` (actual SHA-256 of final_test_selection.json), and `packages` (the exact historical name/hash mapping in protocol.py). The record is an operator attestation, not a cryptographic authorization service.

Prepare a separate external package manifest (list of two objects with `update`, absolute `path`, and `sha256`; updates 0 and 50). Use the immutable historical control manifest. No newly reproduced package may substitute for either historical hash.

```powershell
& $tp workflow.py prepare-test --work "$work\historical-test" --clinc "$work\inputs\data_full.json" --authorization "$work\test-approval.json"
& $tp workflow.py evaluate --split test --export-python $ep --work "$work\historical-test" --authorization "$work\test-approval.json" --historical-packages "$work\historical-packages.json" --control-manifest "$work\historical-control.json"
```

The historical test enforces the original runtime fingerprint and exactly 360 responses. Both clean routing profiles use GPU, context 4096, top-k 1, top-p 1, temperature 1, seed 42, 32 output tokens, thinking/tools/MTP off, fresh conversations. All official labels are retained. Native finish reasons and executor token IDs are unavailable. The original historical final test is complete (129/180 exact vs 0/180 baseline); do not repeat it for the authors' result; the separate model-assisted no-system assessment is documented in the technical guide.

## Evaluate your own reproduced packages on the frozen test (optional)

The default full workflow already evaluates your own native packages on development, without historical artifacts. For an additional frozen test evaluation, decide to evaluate **before inspecting test outputs** and bind the pair from your own completed `export/packages.json` (no post-test checkpoint selection). This uses a separate scope, `reproduced-final-test-360`; it does not report the authors' historical test. Both packages must be your own, not the historical hashes. Use your own actual control manifest, and record the LiteRT-LM 0.19.2 runtime fingerprint. Example from the standalone trial3 directory, with the prior full-workspace variables set:

```powershell
$exp = "$work\experiment"
$pair = Get-Content "$exp\export\packages.json" -Raw | ConvertFrom-Json
$zero = $pair | Where-Object update -eq 0
$trained = $pair | Where-Object update -ne 0
if (@($zero).Count -ne 1 -or @($trained).Count -ne 1) { throw "Expected one matched pair" }
$update = [int]$trained.update
$hashes = @{ zero_update = $zero.sha256 }
$hashes[("update_{0:D3}" -f $update)] = $trained.sha256
$control = "$exp\model-preparation\control_token_manifest.json"
$out = "$work\reproduced-final-test"
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
$approval = "$out\approval.json"
@{ authorized = $true; scope = "reproduced-final-test-360"; approval_reference = "Operator precommitted own completed pair"; packages = $hashes; selection_sha256 = (Get-FileHash .\final_test_selection.json).Hash.ToLower(); control_sha256 = (Get-FileHash $control).Hash.ToLower() } | ConvertTo-Json | Set-Content -Encoding Ascii $approval
& $ep prepare_data.py --source "$work\inputs\data_full.json" --output $out --split test --test-kind reproduced --authorization $approval
if ($LASTEXITCODE -ne 0) { throw "Test materialization failed" }
& $ep evaluate.py --input-jsonl "$out\test.jsonl" --control-manifest $control --model-zero $zero.path --model-zero-sha256 $zero.sha256 --model-trained $trained.path --model-trained-sha256 $trained.sha256 --trained-update $update --output-jsonl "$out\responses.jsonl" --summary-json "$out\summary.json" --cache-root "$out\cache" --split test --test-kind reproduced --authorization $approval
if ($LASTEXITCODE -ne 0) { throw "Test evaluation failed; inspect journal; do not blindly retry" }
```

The same fixed 180 official labels and eight flags apply. Keep test outputs separate from training and development, and preserve the journal. These additional explicit commands extend the already reproduced development workflow; they were not part of the recorded full clean-room execution.
