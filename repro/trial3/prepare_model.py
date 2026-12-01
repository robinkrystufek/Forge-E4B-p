"""Explicit real-artifact CPU integration entrypoint; no inference or GPU allocation."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from portable_qat.embedding_export import file_hash, manifest_hash
from portable_qat.embedding_provenance import audit, selected_rows
from portable_qat.tokenizer import register_hf, probe_sentencepiece, completion_contract, unchanged_diagnostic

PACKER="b648a0645d1c67eef0f33a48fc26f6fc837257a8"
SOURCE_REV="8e3ac78f1a4a97c19f5f194ab362a2206f71d961"
SOURCE_SHA="391946da2e0bec22288e9fe50a4d31d2401c9570ba3baaf0ba43d644dadeb1d4"
OFFICIAL_REV="f254b5ba6e36f7d89cc7892e268e9877bc20f0a0"
OFFICIAL_SHA="0b2a8980ce155fd97673d8e820b4d29d9c7d99b8fa6806f425d969b145bd52e0"
SP_SHA="e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03"
SLOT="<unused100>"
PHRASE="JSON routing only"
GRAPH_NAMES={
    "official_main":"Section10_TFLiteModel_tf_lite_prefill_decode.tflite",
    "official_embedder":"Section2_TFLiteModel_tf_lite_embedder.tflite",
    "official_per_layer_embedder":"Section3_TFLiteModel_tf_lite_per_layer_embedder.tflite"}
DRAFTER="Section11_TFLiteModel_tf_lite_mtp_drafter.tflite"
DRAFTER_SHA="d6b1b5e9ac298ae832cbf10f4810cf022d73fcea9c93f6905039a377e0be50ca"
MTP_HEAD={"name":"MtpDrafterModel.decode_softmax/transformer.decode_softmax/embedder.decode/composite",
    "shape":[262144,256],"tensor_type":17,"buffer_bytes":33554432,
    "buffer_sha256":"65119d0724fecd087bf9ce8e5c52fae589684586078cd53901f8e93437c1cc09",
    "quantized_dimension":0,"scale_count":262144,
    "scale_sha256":"e69dd2e481846fb8e641e8f7e124baa110a2a124dfe306568556c9ee09a61814",
    "zero_point_count":262144,"zero_points_all_zero":True}
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def run(*args):
    subprocess.run([str(a) for a in args],check=True)
def recipe(packer):
    def git(*args):
        return subprocess.check_output(["git","-C",str(packer),*args],text=True).strip()
    if git("rev-parse","HEAD")!=PACKER or git("status","--porcelain"):
        raise ValueError("packer checkout is not clean and pinned")
    public=json.loads((packer/"repro/results/stock_qat_textonly_20261126/source_tensor_audit.json").read_text(encoding="utf-8"))
    if public["source_checkpoint_revision"]!=SOURCE_REV or public["source_safetensors_sha256"]!=SOURCE_SHA:
        raise ValueError("wrong source audit")
    graphs={GRAPH_NAMES[k]:v for k,v in public["official_graph_sha256"].items()}
    graphs[DRAFTER]=DRAFTER_SHA
    tables={}
    for graph,records in public["mapped_by_graph"].items():
        for row in records["matches"]:
            if row["bits"]!=2:
                continue
            name=row["source_tensor"]
            if name=="lm_head.weight":
                continue # checked as a separate source alias below
            source,_,slab=name.partition("#slab")
            scale=source.removesuffix(".embedding_quantized")+".embedding_scale"
            width=row["logical_shape"][1]
            table=tables.setdefault(name,dict(source_tensor=source,scale_tensor=scale,width=width,
                scale_sha256=row["scale_sha256"],copies=[]))
            if table["width"]!=width or table["scale_sha256"]!=row["scale_sha256"] or row["logical_shape"][0]!=262144:
                raise ValueError("inconsistent source mapping")
            table["copies"].append(dict(graph=GRAPH_NAMES[graph],buffer=row["official_buffer"]))
            if slab:
                table.update(slab=int(slab),slab_count=42)
            else:
                table["aliases"]=[dict(source_tensor="lm_head.weight",scale_tensor="lm_head.weight_scale")]
    if len(tables)!=43 or sorted(t["slab"] for t in tables.values() if "slab" in t)!=list(range(42)):
        raise ValueError("missing source slab mapping")
    main=[t for t in tables.values() if "slab" not in t]
    if len(main)!=1 or main[0]["width"]!=2560 or {c["graph"] for c in main[0]["copies"]}!={GRAPH_NAMES["official_main"],GRAPH_NAMES["official_embedder"]}:
        raise ValueError("missing tied main copies")
    # The stock MTP drafter contains one independent INT4 vocabulary output
    # head. It has no corresponding tensor in the pinned HF checkpoint and is
    # preserved byte-for-byte; its exact identity is asserted by the drafter
    # graph hash plus this tensor/scale readback record.
    return dict(vocab=262144,source_sha256=SOURCE_SHA,graphs=graphs,tables=tables,
                preserve_vocab_constants={DRAFTER:[MTP_HEAD]})

def token_path(root):
    model=tomllib.loads((root/"model.toml").read_text(encoding="utf-8"))
    matches=[root/s["data_path"] for s in model["section"] if s["section_type"]=="SP_Tokenizer"]
    if len(matches)!=1:
        raise ValueError("expected one native tokenizer")
    return matches[0]

def read_recipe(work):
    return json.loads((work/'recipe.json').read_text(encoding='utf-8'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","official","packer","work","cli"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--export-python",type=Path,required=True)
    p.add_argument("--graph-only",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    source,official,packer,work,cli=[getattr(args,k).resolve() for k in ("source","official","packer","work","cli")]
    if args.graph_only:
        spec=recipe(packer)
        if read_recipe(work)!=spec or file_hash(source/"model.safetensors")!=SOURCE_SHA:
            raise ValueError("graph preparation identity mismatch")
        control=json.loads((work/"control_token_manifest.json").read_text(encoding="utf-8"))
        hf=json.loads((work/"tokenizer_probe.json").read_text(encoding="utf-8"))["hf"]
        inventory=audit(source/"model.safetensors",work/"stock",spec)
        write(work/"embedding_mapping.json",inventory)
        control["mapping_sha256"]=manifest_hash(inventory)
        semantic=selected_rows(source/"model.safetensors",spec,inventory,control["token_id"],hf["phrase_ids"])
        write(work/"semantic_rows.json",semantic)
        control["preparation_status"]="mapping_and_tokenizer_verified"
        write(work/"control_token_manifest.json",control)
        return
    if work.exists() or file_hash(official)!=OFFICIAL_SHA:
        raise ValueError("use fresh work directory and exact official package")
    spec=recipe(packer)
    work.mkdir(parents=True)
    write(work/"recipe.json",spec)
    stock=work/"stock"
    run(cli,"unpack",official,"--output-dir",stock)
    if file_hash(token_path(stock))!=SP_SHA:
        raise ValueError("unexpected native tokenizer")
    source_file=source/"model.safetensors"
    if file_hash(source_file)!=SOURCE_SHA:
        raise ValueError("unexpected source checkpoint")
    # Sidecars are acquired from the pinned public revision with its download manifest.
    meta=json.loads((source/"metadata_manifest.json").read_text(encoding="utf-8"))
    if meta["revision"]!=SOURCE_REV or meta["repo_id"]!="google/gemma-4-E4B-it-qat-mobile-transformers":
        raise ValueError("HF sidecar revision mismatch")
    hashes={f["filename"]:f["sha256"] for f in meta["files"]}
    for name in ("tokenizer.json","tokenizer_config.json","chat_template.jinja","config.json"):
        if file_hash(source/name)!=hashes[name]:
            raise ValueError("HF sidecar hash mismatch")
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    hf=register_hf(tok,SLOT,phrase=PHRASE)
    token_id=hf["token_id"]
    if len(tok)!=spec["vocab"] or any(i in tok.all_special_ids for i in hf["phrase_ids"]):
        raise ValueError("phrase/vocab mismatch")
    hf_dir=work/"hf-tokenizer"
    tok.save_pretrained(hf_dir)
    modified_sp=work/"registered.spiece"
    sp=probe_sentencepiece(token_path(stock),modified_sp,SLOT,token_id)
    write(work/"tokenizer_probe.json",dict(hf=hf,sp=sp))
    registered=AutoTokenizer.from_pretrained(hf_dir,local_files_only=True)
    if registered.get_vocab()!=tok.get_vocab() or registered.encode(SLOT,add_special_tokens=False)!=[token_id]:
        raise ValueError("HF registration did not survive reload")
    completion=completion_contract(registered,SLOT,token_id)
    import sentencepiece as sentencepiece
    for tokenizer_file in (token_path(stock),modified_sp):
        native=sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_file))
        if native.piece_to_id(completion["eot_token"])!=completion["eot_id"] or native.id_to_piece(completion["eot_id"])!=completion["eot_token"]:
            raise ValueError("HF/native EOT vocabulary ID mismatch")
    completion["native_sp_eot_id"]=completion["eot_id"]
    original_hf=AutoTokenizer.from_pretrained(source,local_files_only=True)
    unrelated=unchanged_diagnostic(original_hf,registered,token_path(stock),modified_sp,SLOT)
    control=dict(schema_version=1,completion_contract=completion,unrelated_token=unrelated,reserved_token=SLOT,token_id=token_id,initialization_phrase=PHRASE,
        source_revision=SOURCE_REV,source_sha256=SOURCE_SHA,official_revision=OFFICIAL_REV,official_sha256=OFFICIAL_SHA,
        packer_revision=PACKER,original_hf_hashes=hashes,modified_hf_hashes={f.name:file_hash(f) for f in hf_dir.iterdir() if f.is_file()},
        native_tokenizer_original_sha256=SP_SHA,native_tokenizer_modified_sha256=file_hash(modified_sp),
        mapping_sha256=None,main_and_per_layer_scale_policy="unchanged",
        native_tokenization_status="unverified",export_status="not_run")
    write(work/"control_token_manifest.json",control)
    run(args.export_python.resolve(),Path(__file__).resolve(),"--graph-only",
        "--source",source,"--official",official,"--packer",packer,"--work",work,"--cli",cli,
        "--export-python",args.export_python.resolve())
if __name__=="__main__":
    main()
