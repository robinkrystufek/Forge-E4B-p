"""Run one explicit stage using the active Python environment."""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from common import filehash,read_json,write_once

HERE=Path(__file__).resolve().parent
PACKER="b648a0645d1c67eef0f33a48fc26f6fc837257a8"
OFFICIAL_SHA="0b2a8980ce155fd97673d8e820b4d29d9c7d99b8fa6806f425d969b145bd52e0"

def run(python,script,**args):
    command=[str(python),str(HERE/script)]
    for key,value in args.items():
        if value is True: command.append("--"+key.replace("_","-"))
        elif value is not None and value is not False: command.extend(["--"+key.replace("_","-"),str(value)])
    subprocess.run(command,check=True,cwd=HERE)

def check(training,export):
    for python,imports,scripts,tests in (
        (training,"import numpy,torch,transformers,safetensors,sentencepiece; from transformers.integrations import gemma_quant",
         ("prepare_model.py","prepare_data.py","train.py","export_codes.py","ablate.py"),
         ("test_sparse_rows.py","test_srq_ste.py","test_qat_lora.py","test_showcase.py","test_protocol.py")),
        (export,"import numpy,safetensors,ai_edge_litert,litert_lm; from portable_qat import embedding_provenance",
         ("prepare_model.py","package_model.py","evaluate.py"),("test_g0.py","test_showcase.py","test_protocol.py"))):
        subprocess.run([str(python),"-m","pip","check"],check=True)
        subprocess.run([str(python),"-m","compileall","-q",str(HERE)],check=True)
        subprocess.run([str(python),"-c",imports],check=True,cwd=HERE)
        for script in scripts:
            subprocess.run([str(python),str(HERE/script),"--help"],check=True,cwd=HERE)
        for test in tests:
            subprocess.run([str(python),"-m","unittest","discover","-s",str(HERE/"tests"),"-p",test,"-v"],check=True,cwd=HERE)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("check","prepare","prepare-test","train","export","evaluate","ablate"))
    for name in ("work","source","official","clinc","packer","cli","resume-from"):
        parser.add_argument("--"+name,type=Path)
    for name in ("training-python","export-python","authorization","historical-packages","control-manifest"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--split",choices=("dev","test"),default="dev")
    parser.add_argument("--historical-target",action="store_true")
    a=parser.parse_args()
    training=a.training_python.resolve() if a.training_python else None
    export_python=a.export_python.resolve() if a.export_python else None
    if a.stage in ("check","prepare","train","export","ablate") and training is None: parser.error("--training-python required")
    if a.stage in ("check","prepare","export","evaluate") and export_python is None: parser.error("--export-python required")
    if training and export_python and training==export_python: parser.error("use separate training and export environments")
    if a.stage=="check":
        check(training,export_python); return
    required={"prepare":("work","source","official","clinc","packer"),
              "prepare-test":("work","clinc","authorization"),"train":("work","source"),"export":("work","source","packer"),
              "evaluate":("work",),"ablate":("work","source")}[a.stage]
    for name in required:
        if getattr(a,name) is None: parser.error("--"+name+" is required for "+a.stage)
    for name in ("work","source","official","clinc","packer","cli","resume_from","authorization","historical_packages","control_manifest"):
        if getattr(a,name) is not None: setattr(a,name,getattr(a,name).resolve())
    work=a.work
    if a.packer and work.is_relative_to(a.packer):
        parser.error("work directory must be outside the pristine pinned packer checkout")
    g0=work/"model-preparation"; data=work/"data"; trained=work/"training"; export=work/"export"
    shared=dict(semantic_rows=g0/"semantic_rows.json",control_manifest=g0/"control_token_manifest.json",
                objective_audit=data/"objective.json")
    cli=a.cli or (export_python.parent/"litert-lm.exe" if export_python and sys.platform=="win32" else export_python.parent/"litert-lm" if export_python else None)
    if a.stage in ("prepare","export") and (not cli or not Path(cli).is_file()):
        parser.error("install the LiteRT-LM CLI or pass --cli")
    if a.stage=="prepare":
        work.mkdir(parents=True,exist_ok=True)
        run(training,"prepare_model.py",source=a.source,official=a.official,packer=a.packer,work=g0,cli=cli,export_python=export_python)
        run(training,"prepare_data.py",source=a.clinc,tokenizer=g0/"hf-tokenizer",
            control_manifest=g0/"control_token_manifest.json",output=data)
    elif a.stage=="prepare-test":
        run(sys.executable,"prepare_data.py",source=a.clinc,output=data/"final-test",split="test",authorization=a.authorization)
    elif a.stage=="train":
        run(training,"train.py",model_dir=a.source,tokenizer=g0/"hf-tokenizer",output=trained,
            resume_from=a.resume_from,**shared)
    elif a.stage=="export":
        effective=export/"effective"
        run(training,"export_codes.py",model_dir=a.source,run_manifest=trained/"run_manifest.json",
            checkpoint_root=trained/"checkpoints",stock_graph_dir=g0/"stock",registered_spm=g0/"registered.spiece",
            output_root=effective,official_sha256=OFFICIAL_SHA,packer_commit=PACKER,historical_target=a.historical_target,**shared)
        results=[]
        for item in read_json(effective/"candidate-export-receipt.json")["candidates"]:
            update=item["update"]; handoff=Path(item["packaging_handoff"])
            hand=read_json(handoff); destination=Path(hand["expected_output_directory"])
            run(export_python,"package_model.py",handoff=handoff,semantic_rows=g0/"semantic_rows.json",
                mapping=g0/"embedding_mapping.json",stock_graph_dir=g0/"stock",registered_spm=g0/"registered.spiece",
                packer=a.packer,cli=cli,output=destination,arm=hand["arm"],update=update)
            receipt=read_json(destination/"package_receipt.json")
            if filehash(receipt["package_path"])!=receipt["package_sha256"]:
                raise ValueError("package receipt hash mismatch")
            results.append({"update":update,"path":receipt["package_path"],"sha256":receipt["package_sha256"]})
        write_once(export/"packages.json",results)
    elif a.stage=="evaluate":
        if a.split=="test":
            if not a.authorization or not a.historical_packages or not a.control_manifest:
                parser.error("historical test requires authorization, historical package manifest and control manifest")
            from protocol import authorize_test
            authorize_test(a.authorization)
            package_file=a.historical_packages
            input_file=data/"final-test"/"test.jsonl"
            manifest=a.control_manifest
        else:
            package_file=export/"packages.json"
            input_file=data/"dev.jsonl"
            manifest=g0/"control_token_manifest.json"
        packages={x["update"]:x for x in read_json(package_file)}
        trained_updates=set(packages)-{0}
        if len(packages)!=2 or len(trained_updates)!=1 or 0 not in packages: raise ValueError("expected one matched pair")
        update=trained_updates.pop()
        out=work/"evaluation"/a.split
        run(export_python,"evaluate.py",input_jsonl=input_file,control_manifest=manifest,
            model_zero=packages[0]["path"],model_zero_sha256=packages[0]["sha256"],
            model_trained=packages[update]["path"],model_trained_sha256=packages[update]["sha256"],
            trained_update=update,split=a.split,authorization=a.authorization,
            output_jsonl=out/"responses.jsonl",summary_json=out/"summary.json",cache_root=out/"cache")
    elif a.stage=="ablate":
        manifest=read_json(trained/"run_manifest.json")
        if manifest.get("status")!="exact_greedy_6_of_6" or manifest.get("stopped_at_update")!=50 or manifest.get("final_update")!=50:
            raise ValueError("historical four-state ablation requires an actual update-50 early stop")
        run(training,"ablate.py",model_dir=a.source,tokenizer=g0/"hf-tokenizer",dev_jsonl=data/"dev.jsonl",
            initial_checkpoint=trained/"checkpoints"/"update-000",trained_checkpoint=trained/"checkpoints"/"update-050",
            output=work/"ablation",**shared)

if __name__=="__main__":
    main()
