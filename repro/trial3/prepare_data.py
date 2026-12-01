"""Derive the fixed train and development panels from the pinned CLINC150 source."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from common import CONFIG,CODES,filehash,read_json,write_once
from protocol import selection,validate_records,authorize_test

def token_ids(value):
 if hasattr(value,'keys'): value=value['input_ids']
 if hasattr(value,'tolist'): value=value.tolist()
 if value and isinstance(value[0],list): value=value[0]
 return list(value)

def encode(record,tok,eot):
 messages=record['messages']
 prefix=token_ids(tok.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True,enable_thinking=False))
 full=token_ids(tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,enable_thinking=False))
 if full[:len(prefix)]!=prefix: raise ValueError('chat template prefix changed: '+record['id'])
 comp=full[len(prefix):]
 if comp.count(eot)!=1: raise ValueError('expected exactly one real EOT: '+record['id'])
 e=comp.index(eot)
 labels=[-100]*len(prefix)+comp[:e+1]
 labels += [-100]*(len(full)-len(labels))
 if len(labels)!=len(full): raise AssertionError('label shape mismatch')
 # The independent causal shift used by PyTorch HF losses.
 targets=[{'target_position':i+1,'predictor_logit_position':i,
           'input_token_id':full[i], 'target_token_id':full[i+1],
           'target_piece':tok.convert_ids_to_tokens(full[i+1]),
           'supervised':labels[i+1]!=-100}
          for i in range(len(full)-1)]
 supervised=[x for x in targets if x['supervised']]
 if not supervised or supervised[0]['target_position']!=len(prefix):
  raise ValueError('first supervised target is not predicted from final prefix position')
 if supervised[-1]['target_token_id']!=eot: raise ValueError('EOT is not last supervised target')
 if any(x['supervised'] for x in targets if x['target_position']>len(prefix)+e):
  raise ValueError('suffix was included in supervision')
 return {'id':record['id'],'pair_id':record['pair_id'],'intent':record.get('intent'),
  'mode':record['id'].rsplit('-',1)[1],'system':messages[0]['content'] if messages[0]['role']=='system' else None,
  'user':messages[-2]['content'],'target_text':messages[-1]['content'],
  'full_token_count':len(full),'prefix_token_count':len(prefix),'supervised_token_count':len(supervised),
  'eot_id':eot,'suffix_token_count':len(full)-len(prefix)-e-1,
  'control_id_count_in_prefix':prefix.count(record.get('_control_id',-999)),
  'labels':labels,'tokens':[{ 'position':i,'id':tid,'piece':tok.convert_ids_to_tokens(tid),
    'role':'prompt' if i<len(prefix) else ('completion_through_eot' if i<len(prefix)+e+1 else 'post_eot_suffix'),
    'label':labels[i], 'predicted_by_logit_position':i-1 if i>0 else None,
    'contributes_to_loss':i>0 and labels[i]!=-100} for i,tid in enumerate(full)],
  'causal_target_alignment':targets}

def materialize(source, requested=("train","dev")):
    if filehash(source)!=CONFIG["source_sha256"]:
        raise ValueError("CLINC150 source bytes mismatch")
    data=read_json(source)
    splits={}
    for split in requested:
        records=[]
        for row in selection(split):
            partition=row["p"]; user,intent=data[partition][row["i"]]
            pair=f"clinc150-{partition}-{row['i']:05d}"
            records.append({"id":pair+"-routing","pair_id":pair,"intent":intent,
                "messages":[{"role":"system","content":CONFIG["control_token"]},
                            {"role":"user","content":user},
                            {"role":"assistant","content":json.dumps({"route":CODES[intent]},separators=(",",":"))}]})
        validate_records(records,split)
        splits[split]=records
    if "train" in splits and {r["intent"]:r["id"] for r in splits["train"]}!=CONFIG["training_panel_ids"]:
        raise ValueError("training panel differs from recorded run")
    return splits

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("tokenizer","control-manifest","authorization"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--split",choices=("train-dev","test"),default="train-dev")
    p.add_argument("--test-kind",choices=("historical","reproduced"),default="historical")
    a=p.parse_args()
    if a.split=="test":
        authorize_test(a.authorization,test_kind=a.test_kind)
        write_once(a.output/"test.jsonl",materialize(a.source,("test",))["test"],jsonl=True)
        return
    if a.tokenizer is None or a.control_manifest is None:
        p.error("train-dev requires tokenizer and control manifest")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True, trust_remote_code=False)
    manifest = read_json(a.control_manifest)
    slot, token_id, eot = CONFIG["control_token"],CONFIG["control_token_id"],CONFIG["eot_id"]
    if (manifest["reserved_token"],manifest["token_id"],manifest["completion_contract"]["eot_id"]) != (slot,token_id,eot):
        raise ValueError("registered token identity mismatch")
    if tokenizer.encode(slot,add_special_tokens=False)!=[token_id] or tokenizer.encode(manifest["completion_contract"]["eot_token"],add_special_tokens=False)!=[eot]:
        raise ValueError("tokenizer identity mismatch")
    splits=materialize(a.source)
    items=[]
    for record in splits["train"]:
        item=encode(dict(record,_control_id=token_id),tokenizer,eot)
        if item["control_id_count_in_prefix"]!=1 or item["supervised_token_count"]!=8 or item["full_token_count"]>1024:
            raise ValueError("training objective token contract mismatch")
        items.append(item)
    write_once(a.output/"objective.json",{"annotated_examples":items,"tokenizer_manifest_sha256":filehash(a.control_manifest)})
    write_once(a.output/"dev.jsonl",splits["dev"],jsonl=True)
    write_once(a.output/"train.jsonl",splits["train"],jsonl=True)

if __name__=="__main__":
    main()
