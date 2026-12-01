"""Matched native GPU routing evaluation: tools, thinking and MTP disabled."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from collections import Counter
from pathlib import Path
from common import CODES, CONFIG, filehash, rows, read_json, write_once
from protocol import validate_records,authorize_test,HISTORICAL_PACKAGES,HISTORICAL_RUNTIME,HISTORICAL_CONTROL
CODE_TO_INTENT = {value:key for key,value in CODES.items()}

def route_metrics(response: str, target: str) -> dict:
    expected = json.loads(target)["route"]
    try:
        parsed = json.loads(response)
    except Exception:
        parsed = None
    schema = isinstance(parsed, dict) and set(parsed) == {"route"} and isinstance(parsed["route"], str)
    return {"json_initiated": response.lstrip().startswith("{"),
            "json_parseable": parsed is not None,
            "schema_correct": bool(schema),
            "known_code": bool(schema and parsed["route"] in CODE_TO_INTENT),
            "exact_route": bool(schema and parsed["route"] == expected),
            "expected_code": expected,
            "predicted_code": parsed.get("route") if schema else None}

def validate_dev(records):
    return validate_records(records,"dev")

@contextmanager
def exclusive_journal(path):
    # OS-held lock is released on process exit; the pending marker governs
    # whether a restarted process can safely continue.
    lock=path.with_suffix(path.suffix+".lock")
    with lock.open("a+b") as stream:
        if stream.seek(0,os.SEEK_END)==0:
            stream.write(b"0"); stream.flush()
        stream.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name=="nt":
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

def read_journal(path,identity,expected):
    sidecar=path.with_suffix(path.suffix+".identity.json")
    if path.exists() and not sidecar.is_file():
        raise ValueError("existing journal lacks identity sidecar")
    write_once(sidecar,identity)
    observed={}
    if path.exists():
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"): raise ValueError("incomplete journal line; reconcile before resuming")
            row=json.loads(line); key=(row["package"],row["id"])
            if (key in observed or key[0] not in identity["packages"] or key[1] not in expected or
                row.get("package_sha256")!=identity["packages"][key[0]] or not isinstance(row["response"],str)):
                raise ValueError("invalid journal identity")
            observed[key]=row["response"]
    pending=path.with_suffix(path.suffix+".pending.json")
    if pending.exists():
        row=read_json(pending); key=(row["package"],row["id"])
        if key not in observed or row.get("package_sha256")!=identity["packages"].get(key[0]):
            raise ValueError("ambiguous interrupted inference; do not automatically replay")
        pending.unlink()
    return observed

def aggregate(records,observed,names):
    results={}
    for name in names:
        counts=Counter(); per={}; confusion={}
        for r in records:
            scores=route_metrics(observed[(name,r["id"])],r["messages"][2]["content"])
            by_intent=per.setdefault(r["intent"],Counter())
            predicted=scores["predicted_code"] if scores["known_code"] else "<invalid_or_nonjson>"
            confusion.setdefault(r["intent"],Counter())[predicted]+=1
            for key in ("json_initiated","json_parseable","schema_correct","known_code","exact_route"):
                counts[key]+=int(scores[key]); by_intent[key]+=int(scores[key])
            counts["n"]+=1; by_intent["n"]+=1
        def rates(c):
            return dict(c,exact_route_accuracy=c["exact_route"]/c["n"],known_code_rate=c["known_code"]/c["n"])
        results[name]={"counts":rates(counts),"per_intent":{k:rates(v) for k,v in per.items()},
                       "confusion_matrix":{k:dict(v) for k,v in confusion.items()}}
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("input-jsonl","control-manifest","model-zero","model-trained","output-jsonl","summary-json","cache-root"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model-zero-sha256",required=True)
    p.add_argument("--model-trained-sha256",required=True)
    p.add_argument("--split",choices=("dev","test"),default="dev")
    p.add_argument("--authorization",type=Path)
    p.add_argument("--trained-update",type=int,default=50)
    p.add_argument("--test-kind",choices=("historical","reproduced"),default="historical")
    a=p.parse_args()
    approval=authorize_test(a.authorization,test_kind=a.test_kind) if a.split=="test" else None
    if a.trained_update not in (25,50,100,150,200): p.error("not a scheduled greedy checkpoint")
    if a.split=="test" and a.test_kind=="historical" and a.trained_update!=50: p.error("historical test requires update 50")
    from portable_qat.runtime_identity import runtime_identity
    runtime=runtime_identity()
    if runtime["version"]!="0.19.2":
        raise ValueError("expected LiteRT-LM API 0.19.2")
    import litert_lm as lib
    dll=os.add_dll_directory(str(Path(lib.__file__).resolve().parent)) if os.name=="nt" else None
    if a.split=="test" and a.test_kind=="historical" and filehash(a.control_manifest)!=HISTORICAL_CONTROL:
        raise ValueError("historical control manifest mismatch")
    manifest=read_json(a.control_manifest)
    if (manifest["reserved_token"],manifest["token_id"])!=(CONFIG["control_token"],CONFIG["control_token_id"]):
        raise ValueError("control token identity mismatch")
    records=sorted(rows(a.input_jsonl),key=lambda r:r["id"])
    expected=validate_records(records,a.split)
    models=[("zero_update",a.model_zero,a.model_zero_sha256),(f"update_{a.trained_update:03d}",a.model_trained,a.model_trained_sha256)]
    if a.split=="test":
        authorize_test(a.authorization,test_kind=a.test_kind,packages={name:sha for name,_,sha in models},control_sha256=filehash(a.control_manifest))
    if a.split=="test" and a.test_kind=="historical" and ({name:sha for name,_,sha in models}!=HISTORICAL_PACKAGES or runtime["sha256"]!=HISTORICAL_RUNTIME):
        raise ValueError("historical test package/runtime fingerprint mismatch")
    for _,path,sha in models:
        if filehash(path)!=sha: raise ValueError("package hash mismatch")
    identity={"split":a.split,"input_sha256":filehash(a.input_jsonl),"authorization_sha256":approval,"trained_update":a.trained_update,"control_sha256":filehash(a.control_manifest),
              "runner_sha256":filehash(__file__),"runtime_sha256":runtime["sha256"],
              "packages":{name:sha for name,_,sha in models},"profile":{"backend":"GPU","context":4096,
              "top_k":1,"top_p":1.0,"temperature":1.0,"seed":42,"max_output_tokens":32,
              "thinking":False,"tools":False,"mtp":False}}
    if a.split=="test": identity["test_kind"]=a.test_kind
    a.output_jsonl.parent.mkdir(parents=True,exist_ok=True)
    with exclusive_journal(a.output_jsonl):
        observed=read_journal(a.output_jsonl,identity,expected)
        pending_marker=a.output_jsonl.with_suffix(a.output_jsonl.suffix+".pending.json")
        mode=lib.SpeculativeDecodingConfig(mode=lib.SpeculativeDecodingMode.OFF)
        for name,path,sha in models:
            pending=[r for r in records if (name,r["id"]) not in observed]
            if not pending: continue
            cache=a.cache_root/name; cache.mkdir(parents=True,exist_ok=True)
            with lib.Engine(str(path),backend=lib.Backend.GPU(),max_num_tokens=4096,cache_dir=str(cache),
                            enable_benchmark=True,speculative_decoding_config=mode) as engine:
                for r in pending:
                    write_once(pending_marker,{"package":name,"id":r["id"],"package_sha256":sha})
                    with engine.create_conversation(messages=[r["messages"][0]],tools=[],automatic_tool_calling=False,
                        sampler_config=lib.SamplerConfig(top_k=1,top_p=1.0,temperature=1.0,seed=42),
                        thinking_config=lib.ThinkingConfig(enable_thinking=False),max_output_tokens=32,
                        speculative_decoding_config=mode) as conv:
                        response=conv.send_message(r["messages"][1]["content"],max_output_tokens=32,
                            thinking_config=lib.ThinkingConfig(enable_thinking=False))
                        raw=response.to_json() if hasattr(response,"to_json") else dict(response)
                    if isinstance(raw,str): raw=json.loads(raw)
                    output="".join(part.get("text","") for part in raw.get("content",[])
                        if isinstance(part,dict) and part.get("type","text")=="text")
                    with a.output_jsonl.open("a",encoding="utf-8",newline="\n") as out:
                        out.write(json.dumps({"package":name,"id":r["id"],"package_sha256":sha,"response":output},ensure_ascii=False)+"\n")
                        out.flush(); os.fsync(out.fileno())
                    observed[(name,r["id"])]=output
                    pending_marker.unlink()
        results=aggregate(records,observed,[name for name,_,_ in models])
        if len(observed)!=2*len(records): raise ValueError("incomplete evaluation")
        write_once(a.summary_json,{"identity":identity,"results":results,"total_responses":len(observed),
            "final_test_evaluated":a.split=="test",
            "test_review_flags":read_json(Path(__file__).with_name("final_test_selection.json"))["review_flags"] if a.split=="test" else {},
            "native_finish_reason":"unavailable","executor_token_ids":"unavailable"})
    _=dll

if __name__=="__main__":
    main()
