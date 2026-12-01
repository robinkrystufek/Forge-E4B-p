"""Shared exact SDK inventory and CPU-only API inspection; never loads a model."""
import hashlib
import importlib.metadata
import json
import inspect
from .embedding_export import file_hash

def runtime_identity():
    dist=importlib.metadata.distribution("litert-lm-api")
    items=[]
    for f in sorted(dist.files or [],key=str):
        name=str(f).replace("\\","/")
        if name.endswith(".pyc") or "/__pycache__/" in name or name.endswith(("/RECORD","/INSTALLER","/direct_url.json","/REQUESTED")):
            continue
        p=dist.locate_file(f)
        if not p.is_file(): raise ValueError("installed SDK inventory missing: "+name)
        items.append([name,file_hash(p)])
    if not items: raise ValueError("runtime inventory empty")
    return {"version":dist.version,"sha256":hashlib.sha256(json.dumps(items,separators=(",",":")).encode("utf-8")).hexdigest(),"files":items}

def describe():
    """Requested API surface only, not actual runtime telemetry."""
    import sys
    import litert_lm as lib
    out={"runtime":runtime_identity(),"python":sys.executable,"python_version":sys.version,
         "module_file":str(lib.__file__),"api":{},"native_behavior":"unverified"}
    for name,func in (("Engine",lib.Engine),("Engine.create_conversation",lib.Engine.create_conversation),
                      ("SamplerConfig",lib.SamplerConfig),("ThinkingConfig",lib.ThinkingConfig)):
        try: out["api"][name]=str(inspect.signature(func))
        except (TypeError,ValueError): out["api"][name]="signature unavailable"
    for name in ("Conversation","AbstractConversation"):
        obj=getattr(lib,name,None)
        if obj: out["api"][name]=[x for x in dir(obj) if not x.startswith("_")]
    return out

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--describe",action="store_true")
    args=p.parse_args()
    print(json.dumps(describe() if args.describe else runtime_identity(),indent=2))
