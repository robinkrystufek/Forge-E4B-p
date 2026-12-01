"""Audit source rows against native INT2 tables without full float expansion.

The pinned model recipe supplies names, hashes and expected table geometry.
Every packed row and every original row scale is compared directly. Unknown
vocabulary-bearing constant tensors or external source graphs fail closed.
"""
from __future__ import annotations
import hashlib
import mmap
from pathlib import Path
import numpy as np
from .embedding_export import file_hash
from .token_rows import unpack

def verify_preserved_vocab_constant(actual, expected, name):
    if actual != expected:
        raise ValueError("preserved vocabulary constant identity/metadata mismatch: "+name)

def inspect_graph(path, expected_sha, targets, vocab, preserve_vocab_constants=()):
    from ai_edge_litert import schema_py_generated as schema
    if file_hash(path) != expected_sha:
        raise ValueError("native graph identity mismatch: "+str(path))
    result, vocabulary_tensors, preserved = {}, [], {}
    expected_preserved = {x["name"]:x for x in preserve_vocab_constants}
    with Path(path).open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
        model=schema.Model.GetRootAsModel(mm,0)
        if model.ExternalBuffersLength() or model.ExternalBufferGroupsLength():
            raise ValueError("source graph already externalized; resolve references before patching")
        ranges={}
        for i in range(model.BuffersLength()):
            b=model.Buffers(i)
            off,size=int(b.Offset()),int(b.Size())
            if size:
                if off <= 0 or off+size>len(mm) or b.DataLength():
                    raise ValueError("ambiguous graph storage range")
                ranges[i]=(off,size)
            elif b.DataLength():
                # Inline FlatBuffer vector location; do not infer from tensor index.
                o=b._tab.Offset(4)
                if not o:
                    raise ValueError("inline buffer without vector offset")
                ranges[i]=(b._tab.Vector(o),b.DataLength())
        for i in targets:
            if i not in ranges:
                raise ValueError("missing expected graph buffer")
            off,n=ranges[i]
            for j,(other,m) in ranges.items():
                if j!=i and off<other+m and other<off+n:
                    raise ValueError("overlapping physical buffers require an explicit alias map")
        for gi in range(model.SubgraphsLength()):
            sg=model.Subgraphs(gi)
            for ti in range(sg.TensorsLength()):
                t=sg.Tensors(ti)
                bid=int(t.Buffer())
                shape=tuple(map(int,t.ShapeAsNumpy())) if t.ShapeLength() else ()
                name=(t.Name() or b"").decode(errors="replace")
                if t.ExternalBuffer():
                    raise ValueError("unresolved tensor external reference")
                if vocab in shape:
                    record=dict(subgraph=gi,tensor=ti,name=name,shape=list(shape),
                                buffer=bid,constant=bid in ranges)
                    if bid in ranges and bid not in targets:
                        expected=expected_preserved.get(name)
                        if expected is None:
                            raise ValueError("unmapped vocabulary-bearing constant: "+name)
                        off,n=ranges[bid]
                        q=t.Quantization()
                        if q is None:
                            raise ValueError("preserved vocabulary constant lacks quantization")
                        scales=np.array(q.ScaleAsNumpy(),dtype=np.float32,copy=True)
                        zeros=[int(q.ZeroPoint(i)) for i in range(q.ZeroPointLength())]
                        record.update(tensor_type=int(t.Type()),buffer_bytes=n,
                            buffer_sha256=hashlib.sha256(mm[off:off+n]).hexdigest(),
                            quantized_dimension=int(q.QuantizedDimension()),
                            scale_count=int(q.ScaleLength()),
                            scale_sha256=hashlib.sha256(scales.tobytes()).hexdigest(),
                            zero_point_count=len(zeros),zero_points_all_zero=not any(zeros))
                        actual={k:record[k] for k in ("shape","tensor_type","buffer_bytes","buffer_sha256",
                            "quantized_dimension","scale_count","scale_sha256","zero_point_count","zero_points_all_zero")}
                        verify_preserved_vocab_constant(actual,
                            {k:expected[k] for k in actual},name)
                        preserved[name]=record
                    vocabulary_tensors.append(record)
                if bid not in targets:
                    continue
                table=targets[bid]
                if t.Type()!=schema.TensorType.INT2 or shape!=(vocab,table["width"]):
                    raise ValueError("inconsistent shared INT2 tensor metadata")
                q=t.Quantization()
                if q is None or q.QuantizedDimension()!=0 or q.ScaleLength()!=vocab:
                    raise ValueError("unsupported scale grouping/axis")
                zeros=[q.ZeroPoint(i) for i in range(q.ZeroPointLength())]
                if len(zeros) not in (0,1,vocab) or any(zeros):
                    raise ValueError("unsupported zero points")
                scales=np.array(q.ScaleAsNumpy(),dtype=np.float32,copy=True)
                if not np.all(np.isfinite(scales)) or np.any(scales<=0):
                    raise ValueError("invalid graph scales")
                off,n=ranges[bid]
                if n!=vocab*(table["width"]//4):
                    raise ValueError("unsupported physical row alignment")
                scale_hash=hashlib.sha256(scales.tobytes()).hexdigest()
                if scale_hash!=table["scale_sha256"]:
                    raise ValueError("source audit scale hash mismatch")
                prior=result.setdefault(bid,dict(offset=off,length=n,scales=scales,
                                                  scale_sha256=scale_hash,references=[]))
                if not np.array_equal(prior["scales"],scales):
                    raise ValueError("shared buffer scales differ")
                prior["references"].append(dict(subgraph=gi,tensor=ti,name=name,
                                                zero_point_count=len(zeros),quantized_dimension=0))
        if set(result)!=set(targets):
            raise ValueError("missing graph reference")
        if set(preserved)!=set(expected_preserved):
            raise ValueError("missing pinned preserved vocabulary constant")
    return result,vocabulary_tensors

def source_layout(source, table, rows):
    weight=source.get_slice(table["source_tensor"])
    scale=source.get_slice(table["scale_tensor"])
    slab=table.get("slab")
    width=table["width"]
    if slab is None:
        if list(weight.get_shape())!=[rows,width//4] or list(scale.get_shape()) not in ([rows],[rows,1]):
            raise ValueError("unexpected main source layout")
    else:
        slabs=table["slab_count"]
        if list(weight.get_shape())!=[rows,slabs*width//4] or list(scale.get_shape())!=[rows,slabs]:
            raise ValueError("unexpected per-layer source layout")
    return weight,scale

def source_chunk(source, table, rows, start, end):
    weight,scale=source_layout(source,table,rows)
    slab=table.get("slab")
    if slab is None:
        packed=weight[start:end,:]
        scales=scale[start:end]
    else:
        stride=table["width"]//4
        packed=weight[start:end,slab*stride:(slab+1)*stride]
        scales=scale[start:end,slab]
    packed=np.asarray(packed)
    if packed.dtype not in (np.dtype("uint8"),np.dtype("int8")):
        raise ValueError("unexpected source packed dtype")
    scales=np.asarray(scales,dtype=np.float32).reshape(-1)
    if scales.size!=end-start or not np.all(np.isfinite(scales)) or np.any(scales<=0):
        raise ValueError("invalid source row scales")
    return packed.astype(np.uint8,copy=False),scales

def audit(source_file, stock, recipe):
    from safetensors import safe_open
    stock=Path(stock)
    if file_hash(source_file)!=recipe["source_sha256"]:
        raise ValueError("incorrect source checkpoint identity")
    vocab=recipe["vocab"]
    tables=recipe["tables"]
    graphs=recipe["graphs"]
    inventory=dict(schema="portable-int2-mapping-v1",source_sha256=recipe["source_sha256"],
                   graphs=graphs,tables={},vocabulary_tensors={})
    for name,table in tables.items():
        inventory["tables"][name]=dict(rows=vocab,width=table["width"],copies=[],
                                        source_tensor=table["source_tensor"],scale_tensor=table["scale_tensor"],
                                        source_packing="offset_binary_lsb",native_packing="twos_complement_lsb",
                                        scale_sha256=table["scale_sha256"],slab=table.get("slab"))
    with safe_open(str(source_file),framework="numpy") as source:
        for graph,sha in graphs.items():
            targets={}
            for name,table in tables.items():
                for copy in table["copies"]:
                    if copy["graph"]==graph:
                        bid=copy["buffer"]
                        if bid in targets:
                            raise ValueError("ambiguous logical target")
                        targets[bid]=table
            preserve=recipe.get("preserve_vocab_constants",{}).get(Path(graph).name,())
            found,vt=inspect_graph(stock/graph,sha,targets,vocab,preserve)
            inventory["vocabulary_tensors"][graph]=vt
            with (stock/graph).open("rb") as native:
                for name,table in tables.items():
                    for copy in table["copies"]:
                        if copy["graph"]!=graph:
                            continue
                        bid=copy["buffer"]
                        info=found[bid]
                        native.seek(info["offset"])
                        for start in range(0,vocab,2048):
                            end=min(start+2048,vocab)
                            packed,scales=source_chunk(source,table,vocab,start,end)
                            if not np.array_equal(scales,info["scales"][start:end]):
                                raise ValueError("actual source/native scales differ")
                            # Offset-binary to two's complement flips each 2-bit field's high bit.
                            expected=np.bitwise_xor(packed,0xaa).tobytes()
                            if native.read(len(expected))!=expected:
                                raise ValueError("actual source/native integer bytes differ")
                            for alias in table.get("aliases",[]):
                                alias_table={**table,**alias}
                                ap,asc=source_chunk(source,alias_table,vocab,start,end)
                                if not np.array_equal(ap,packed) or not np.array_equal(asc,scales):
                                    raise ValueError("source tied head differs from embedding")
                        inventory["tables"][name]["copies"].append(dict(graph=graph,buffer=bid,
                            offset=info["offset"],length=info["length"],references=info["references"]))
    if any(not t["copies"] for t in inventory["tables"].values()):
        raise ValueError("incomplete native mapping")
    return inventory

def selected_rows(source_file, recipe, inventory, token_id, phrase_ids):
    from safetensors import safe_open
    from .token_rows import initialize
    from .embedding_export import manifest_hash
    vocab=recipe["vocab"]
    if not phrase_ids or token_id in phrase_ids or not 0<=token_id<vocab or any(not 0<=i<vocab for i in phrase_ids):
        raise ValueError("invalid phrase/selected token IDs")
    if file_hash(source_file)!=inventory["source_sha256"]:
        raise ValueError("source identity changed")
    entries=[]
    with safe_open(str(source_file),framework="numpy") as source:
        for name,table in recipe["tables"].items():
            def read(i):
                packed,scales=source_chunk(source,table,vocab,i,i+1)
                return unpack(packed.tobytes(),table["width"],"offset_binary_lsb"),scales[0]
            old,scale=read(token_id)
            phrase=[read(i) for i in phrase_ids]
            report=initialize(old,[p[0] for p in phrase],[p[1] for p in phrase],scale)
            entries.append(dict(table=name,token_id=token_id,**report))
    return dict(schema="portable-int2-rows-v1",mapping_sha256=manifest_hash(inventory),
                phrase_ids=phrase_ids,rows=entries)
