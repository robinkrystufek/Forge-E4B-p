"""General exact row patcher for independently verified native byte ranges."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
from .token_rows import pack, unpack, row_offset

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def manifest_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def outside_hash(path, ranges):
    h = hashlib.sha256()
    size = Path(path).stat().st_size
    with Path(path).open("rb") as f:
        pos = 0
        for start, length in sorted(ranges):
            if start < pos or length <= 0 or start + length > size:
                raise ValueError("overlapping or invalid ranges")
            remaining = start - pos
            while remaining:
                b = f.read(min(remaining, 8 << 20))
                if not b:
                    raise ValueError("short read")
                h.update(b)
                remaining -= len(b)
            f.seek(length, 1)
            pos = start + length
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()

def patch_graphs(source, output, inventory, manifest):
    """Patch all physical copies of every selected logical row, or reject.

    Inventory is supplied by the independent graph/source auditor, not inferred
    from a checkpoint's selected-row manifest. Byte-range proof is restricted
    to the explicitly verified original (un-externalized) graph layout.
    """
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if inventory.get("schema") != "portable-int2-mapping-v1" or manifest.get("schema") != "portable-int2-rows-v1":
        raise ValueError("unsupported schema")
    if manifest.get("mapping_sha256") != manifest_hash(inventory):
        raise ValueError("wrong inventory identity")
    tables, graphs = inventory["tables"], inventory["graphs"]
    updates = manifest["rows"]
    if not isinstance(updates, list):
        raise ValueError("invalid rows")
    seen = set()
    by_graph = {g: {} for g in graphs}
    for name, sha in graphs.items():
        if Path(name).name != name or file_hash(source / name) != sha:
            raise ValueError("source graph identity mismatch")
    for entry in updates:
        table, token = entry["table"], entry["token_id"]
        if (table, token) in seen or table not in tables:
            raise ValueError("duplicate or unknown selected row")
        seen.add((table, token))
        info = tables[table]
        width, rows = info["width"], info["rows"]
        expected = pack(entry["original_codes"], width, "twos_complement_lsb")
        payload = pack(entry["effective_codes"], width, "twos_complement_lsb")
        if not info["copies"]:
            raise ValueError("missing physical references")
        for copy in info["copies"]:
            g = copy["graph"]
            if copy["length"] != rows * (width // 4):
                raise ValueError("invalid physical table size")
            offset = row_offset(copy["offset"], rows, width, token)
            key = (offset, len(payload))
            old = by_graph[g].get(key)
            value = (expected, payload)
            if old is not None and old != value:
                raise ValueError("inconsistent shared row")
            by_graph[g][key] = value
    # A selected token must update main AND every layer table.
    for token in {token for _, token in seen}:
        if {table for table, t in seen if t == token} != set(tables):
            raise ValueError("incomplete tied/per-layer update")
    # Validate the entire plan before creating output.
    for g, plan in by_graph.items():
        outside_hash(source / g, plan)
        with (source / g).open("rb") as f:
            for (offset, length), (expected, _) in plan.items():
                f.seek(offset)
                if f.read(length) != expected:
                    raise ValueError("original row codes mismatch")
    output.mkdir(parents=True)
    receipts = {}
    for g, plan in by_graph.items():
        src, dst = source / g, output / g
        shutil.copyfile(src, dst)
        with dst.open("r+b") as f:
            for (offset, length), (_, payload) in sorted(plan.items()):
                f.seek(offset)
                f.write(payload)
                f.seek(offset)
                if f.read(length) != payload:
                    raise ValueError("exact integer readback failed")
        before, after = outside_hash(src, plan), outside_hash(dst, plan)
        if before != after or src.stat().st_size != dst.stat().st_size:
            raise ValueError("untargeted bytes changed")
        receipts[g] = dict(sha256=file_hash(dst), outside_sha256=after,
                           ranges=[dict(offset=o,length=n,codes=list(map(int,unpack(p,n*4,"twos_complement_lsb"))))
                                   for (o,n),(_,p) in sorted(plan.items())])
    return dict(schema="portable-int2-export-receipt-v1", mapping_sha256=manifest_hash(inventory),
                rows_sha256=manifest_hash(manifest), graphs=receipts)
