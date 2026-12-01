"""Frozen split identities and explicit historical final-test admission."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
from common import CONFIG,CODES,HERE,read_json,filehash

HISTORICAL_PACKAGES={
    "zero_update":"7cddb2febfe5042b545839737f94fe2a386f4238146ad260ec793f54b25007e7",
    "update_050":"8d634725ea92851352885b4bbb51de4e1071fca70d426068c6c5f50ec4f629fd",
}
HISTORICAL_RUNTIME="cd0600348f7b9b6c5623a696d79bc95835445f1ac5fb7a5535b14802697845f6"
HISTORICAL_CONTROL="e7e9434ed910beface99b674d931f2a6eca36fe75a228314a298e70c87a656f5"
TRAIN_DEV_SHA="b63690fb5d72cf04980845bb0ba7f5fd39f091f5902cbdf46003065ec8e3e368"
TEST_SHA="3035867543685bfff6e587c0798b5e2ce4cf39acc3138b5b817a776aff7127a0"

def frozen_text_hash(path):
    # Git worktrees on Windows may materialize CRLF; normalize line endings only.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()

def selection(split):
    if frozen_text_hash(HERE/"selection.json")!=TRAIN_DEV_SHA:
        raise ValueError("training/development selection digest mismatch")
    part={"train":"train","dev":"val","test":"test"}[split]
    if split=="test":
        if frozen_text_hash(HERE/"final_test_selection.json")!=TEST_SHA:
            raise ValueError("final-test selection digest mismatch")
        test=read_json(HERE/"final_test_selection.json")
        if (test["source_revision"],test["source_sha256"])!=(CONFIG["source_revision"],CONFIG["source_sha256"]):
            raise ValueError("final-test source identity mismatch")
        records=test["selected"]
        if len(test["review_flags"])!=8 or not set(map(int,test["review_flags"])).issubset({x["i"] for x in records}):
            raise ValueError("test ambiguity inventory mismatch")
        if {x["request_sha256"] for x in records}&{x["request_sha256"] for x in CONFIG["selected"]}:
            raise ValueError("final test overlaps train/development")
    else:
        records=[x for x in CONFIG["selected"] if x["p"]==part]
    count={"train":1,"dev":10,"test":30}[split]
    if (len(records)!=count*6 or any(x["p"]!=part for x in records) or
        Counter(x["c"] for x in records)!=Counter({k:count for k in CODES}) or
        len({x["i"] for x in records})!=len(records) or len({x["request_sha256"] for x in records})!=len(records)):
        raise ValueError("frozen selection inventory mismatch")
    return records

def validate_records(records,split):
    expected={f"clinc150-{x['p']}-{x['i']:05d}-routing":x for x in selection(split)}
    if len(records)!=len(expected) or {r["id"] for r in records}!=set(expected):
        raise ValueError("frozen split identity mismatch")
    for r in records:
        x=expected[r["id"]]; m=r["messages"]
        if ([z["role"] for z in m]!=["system","user","assistant"] or
            m[0]["content"]!=CONFIG["control_token"] or r["intent"]!=x["c"] or
            r["pair_id"]!=r["id"].removesuffix("-routing") or
            hashlib.sha256(m[1]["content"].encode("utf-8")).hexdigest()!=x["request_sha256"] or
            m[2]["content"]!=json.dumps({"route":CODES[x["c"]]},separators=(",",":"))):
            raise ValueError("frozen request identity mismatch")
    return expected

def authorize_test(path, *, test_kind="historical", packages=None, control_sha256=None):
    if path is None:
        raise ValueError("explicit final-test owner authorization record required")
    selection("test")
    record=read_json(path)
    if test_kind not in ("historical","reproduced"):
        raise ValueError("unknown test kind")
    claimed=record.get("packages")
    if test_kind=="historical":
        valid=claimed==HISTORICAL_PACKAGES
    else:
        valid=(isinstance(claimed,dict) and len(claimed)==2 and "zero_update" in claimed and
               len(set(claimed)-{"zero_update"})==1 and next(iter(set(claimed)-{"zero_update"}),None) in
               {f"update_{u:03d}" for u in (25,50,100,150,200)} and
               all(isinstance(v,str) and re.fullmatch(r"[0-9a-f]{64}",v) for v in claimed.values()) and
               len(set(claimed.values()))==2 and not set(claimed.values())&set(HISTORICAL_PACKAGES.values()) and
               isinstance(record.get("control_sha256"),str) and re.fullmatch(r"[0-9a-f]{64}",record["control_sha256"]) is not None and
               (control_sha256 is None or record["control_sha256"]==control_sha256))
    if (record.get("authorized") is not True or record.get("scope")!=f"{test_kind}-final-test-360" or
        not valid or (packages is not None and claimed!=packages) or
        record.get("selection_sha256")!=filehash(HERE/"final_test_selection.json") or
        not isinstance(record.get("approval_reference"),str) or not record["approval_reference"].strip()):
        raise ValueError("authorization record does not bind this exact protocol")
    return filehash(path)
