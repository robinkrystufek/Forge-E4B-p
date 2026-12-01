"""Disposable Windows reproduction fixture; no private host dependency.

Default checks only. Full reproduction requires an explicit approval record.
Never evaluates the reserved final test or uses historical private artifacts.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import traceback
import uuid
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import venv

HERE=Path(__file__).resolve().parent
PACKER_URL="https://github.com/robinkrystufek/Forge-E4B-p.git"
PIN="b648a0645d1c67eef0f33a48fc26f6fc837257a8"
CLINC="https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json"

def run(*command,cwd=None):
    env=dict(os.environ,PIP_NO_INPUT="1",GIT_TERMINAL_PROMPT="0",
             PYTHONNOUSERSITE="1",PIP_DISABLE_PIP_VERSION_CHECK="1")
    for key in ("PYTHONPATH","PYTHONHOME","PIP_INDEX_URL","PIP_EXTRA_INDEX_URL","PIP_FIND_LINKS","PIP_TARGET","PIP_PREFIX"):
        env.pop(key,None)
    env["PIP_CONFIG_FILE"]=os.devnull
    subprocess.run([str(x) for x in command],check=True,cwd=cwd,env=env)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",nargs="?",type=Path,help="new or empty disposable directory; default: fresh timestamped workspace on D:")
    p.add_argument("--internal-worker",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--mode",choices=("check","prepare","full"),default="check")
    p.add_argument("--approval",type=Path,help="owner approval for new optimization; required for full")
    a=p.parse_args()
    if a.mode=="full":
        if not a.approval: p.error("full training reproduction requires separate owner approval")
        approval=json.loads(a.approval.read_text(encoding="utf-8"))
        if (approval.get("authorized") is not True or approval.get("scope")!="fresh-full-training-reproduction"
            or not str(approval.get("approval_reference","")).strip()):
            p.error("invalid training authorization record")
    if sys.version_info[:2]!=(3,11): p.error("Python 3.11 required")
    if a.directory is None:
        if os.name!="nt":
            p.error("specify a disposable directory on non-Windows platforms")
        stamp=datetime.now().strftime("%Y%m%d-%H%M%S")
        a.directory=Path("D:/Trial3-Cleanroom")/f"{stamp}-{uuid.uuid4().hex[:8]}"
    work=a.directory.resolve()
    if work.is_relative_to(HERE) or HERE.is_relative_to(work):
        p.error("disposable directory must be separate from the source tree")
    receipt_path=work/"cleanroom-receipt.json"
    log_path=work/"validation.log"
    if a.internal_worker:
        # The supervisor owns the directory, transcript and terminal status.
        receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("status")!="running" or receipt.get("mode")!=a.mode or not log_path.is_file():
            p.error("invalid clean-room supervisor state")
        def persist():
            write_receipt(receipt_path,receipt)
        def stage(name):
            receipt["completed_stages"].append(name); persist()
        execute(a,work,receipt,persist,stage)
        return 0
    if work.exists() and (not work.is_dir() or any(work.iterdir())): p.error("directory must be empty")
    work.mkdir(parents=True,exist_ok=True)
    receipt={"schema_version":1,"mode":a.mode,"packer_revision":PIN,
             "status":"running","success":None,"exit_code":None,"completed_stages":[],
             "started_utc":datetime.now(timezone.utc).isoformat(),"validation_log":"validation.log"}
    write_receipt(receipt_path,receipt)
    command=[sys.executable,"-u",str(Path(__file__).resolve()),str(work),"--mode",a.mode,"--internal-worker"]
    if a.approval: command.extend(["--approval",str(a.approval.resolve())])
    print(f"Workspace: {work}\nLog: {log_path}",flush=True)
    exit_code=1
    child=None
    try:
        with log_path.open("xb",buffering=0) as log:
            def emit(data):
                log.write(data)
                # Preserve the original merged bytes even if the console cannot display them.
                try:
                    sys.stdout.buffer.write(data); sys.stdout.buffer.flush()
                except (AttributeError,OSError,UnicodeError):
                    pass
            emit(f"Clean-room mode: {a.mode}\n".encode("utf-8"))
            try:
                env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8")
                child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
                with child.stdout:
                    while chunk:=child.stdout.read1(65536):
                        emit(chunk)
                exit_code=child.wait()
            except KeyboardInterrupt:
                if child is not None and child.poll() is None:
                    child.terminate(); child.wait()
                exit_code=130
                emit(b"\nValidation interrupted.\n")
            except Exception:
                if child is not None and child.poll() is None:
                    child.terminate(); child.wait()
                emit(traceback.format_exc().encode("utf-8",errors="replace"))
            emit(f"\nValidation exit code: {exit_code}\n".encode("utf-8"))
    finally:
        # Reload stage progress written by the child; only the supervisor records
        # terminal success, and a successful process exit is mandatory.
        try:
            latest=json.loads(receipt_path.read_text(encoding="utf-8"))
            receipt.update(latest)
        except (OSError,ValueError):
            exit_code=1 if exit_code==0 else exit_code
        receipt.update(status="complete" if exit_code==0 else "failed",
                       success=exit_code==0,exit_code=exit_code,
                       finished_utc=datetime.now(timezone.utc).isoformat())
        if log_path.is_file():
            receipt["validation_log_sha256"]=hashlib.sha256(log_path.read_bytes()).hexdigest()
        write_receipt(receipt_path,receipt)
    return exit_code

def write_receipt(path,receipt):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)

def execute(a,work,receipt,persist,stage):
    candidate=work/"candidate"
    # Copy only the expected public runnable payload, not local generated files.
    files=("README.md","ablate.py","cleanroom.bat","cleanroom.py","codebook.json","common.py",
           "evaluate.py","export_codes.py","final_test_selection.json","helpers.py","package_model.py",
           "prepare_data.py","prepare_model.py","protocol.py","pyproject.toml","requirements-training-extra.lock",
           "selection.json","train.py","workflow.py",
           *("src/portable_qat/"+name+".py" for name in ("__init__","embedding_export","embedding_provenance",
             "gemma4_sparse","qat_lora","runtime_identity","sparse_rows","srq_ste","token_rows","tokenizer")),
           *("tests/"+name+".py" for name in ("test_g0","test_protocol","test_qat_lora","test_showcase","test_sparse_rows","test_srq_ste")))
    for name in files:
        target=candidate/name; target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(HERE/name,target)
    packer=work/"packer"
    run("git","-c","core.autocrlf=false","clone","--no-checkout",PACKER_URL,packer)
    run("git","-C",packer,"-c","core.autocrlf=false","checkout","--detach",PIN)
    training_root=work/"training-venv"; export_root=work/"export-venv"
    for folder in (training_root,export_root):
        venv.EnvBuilder(with_pip=True,clear=False,system_site_packages=False).create(folder)
    def python(folder): return folder/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    train,export=python(training_root),python(export_root)
    run(train,"-m","pip","install","--index-url","https://download.pytorch.org/whl/cu126","torch==2.14.1+cu126")
    run(train,"-m","pip","install","-r",packer/"repro/requirements-training.lock","-r",candidate/"requirements-training-extra.lock","wheel==0.45.1")
    run(export,"-m","pip","install","-r",packer/"repro/requirements-export.lock","setuptools==78.1.0","wheel==0.45.1")
    for interpreter in (train,export):
        run(interpreter,"-m","pip","install","--no-deps","--no-build-isolation","-e",candidate)
        with (work/("training-freeze.txt" if interpreter==train else "export-freeze.txt")).open("w",encoding="utf-8") as stream:
            subprocess.run([str(interpreter),"-m","pip","freeze","--all"],check=True,stdout=stream)
    wf=candidate/"workflow.py"
    flags=["--training-python",train,"--export-python",export]
    run(train,wf,"check",*flags,cwd=candidate)
    stage("separate_venvs_pip_check_import_compile_cli_regressions")
    receipt["training_freeze_sha256"]=hashlib.sha256((work/"training-freeze.txt").read_bytes()).hexdigest()
    receipt["export_freeze_sha256"]=hashlib.sha256((work/"export-freeze.txt").read_bytes()).hexdigest()
    persist()
    if a.mode=="check":
        print("Clean environment checks completed; no models downloaded or inference run.")
        return
    inputs=work/"inputs"; inputs.mkdir(); model=inputs/"model"; model.mkdir()
    scripts=packer/"repro/scripts"
    run(train,scripts/"download_checkpoint.py","--output",model/"model.safetensors","--metadata",inputs/"source-download.json")
    run(train,scripts/"download_checkpoint_metadata.py","--output-dir",model)
    run(export,scripts/"download_stock_litertlm.py","--output",inputs/"official.litertlm")
    clinc=inputs/"data_full.json"
    with urllib.request.urlopen(CLINC,timeout=120) as response,clinc.open("xb") as out:
        shutil.copyfileobj(response,out)
    experiment=work/"experiment"
    run(train,wf,"prepare",*flags,"--work",experiment,"--source",model,"--official",inputs/"official.litertlm",
        "--clinc",clinc,"--packer",packer,cwd=candidate)
    stage("public_model_and_corpus_preparation")
    if a.mode=="prepare":
        return
    run(train,wf,"train",*flags,"--work",experiment,"--source",model,cwd=candidate)
    stage("training")
    run(train,wf,"export",*flags,"--work",experiment,"--source",model,"--packer",packer,cwd=candidate)
    stage("native_export_readback")
    run(train,wf,"evaluate",*flags,"--work",experiment,cwd=candidate)
    stage("development_evaluation")
    manifest=json.loads((experiment/"training/run_manifest.json").read_text(encoding="utf-8"))
    receipt["actual_final_update"]=manifest["final_update"]
    receipt["historical_update50_target_met"]=manifest["final_update"]==50
    persist()
    print("Fresh reproduction completed; inspect actual checkpoint update, package audits and development metrics.")

if __name__=="__main__": sys.exit(main())
