"""Build a native Trial 3 package from a finalized effective-code checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from common import filehash, read_json
from portable_qat.embedding_export import manifest_hash, outside_hash, patch_graphs


def run(*args):
    subprocess.run([str(value) for value in args], check=True)


def has_effective_int4(checkpoint: dict) -> bool:
    """Select native INT4 patching by artifact identity, not arm label."""
    return isinstance(checkpoint.get("effective_int4"), dict)


def patch_effective_int4_graph(*, stock_graph: Path, staged_graph: Path,
                              checkpoint_dir: Path, checkpoint: dict,
                              handoff: dict, packer: Path) -> dict:
    """Patch the fixed-grid QAT-W codes using the pinned source/native audit."""
    expected_source = "391946da2e0bec22288e9fe50a4d31d2401c9570ba3baaf0ba43d644dadeb1d4"
    expected_packer = "b648a0645d1c67eef0f33a48fc26f6fc837257a8"
    git_head = subprocess.check_output(["git", "-C", str(packer), "rev-parse", "HEAD"], text=True).strip()
    git_status = subprocess.check_output(["git", "-C", str(packer), "status", "--porcelain"], text=True)
    if git_head != expected_packer or git_status.strip():
        raise ValueError("public packer worktree is not clean at the pinned revision")
    if (checkpoint.get("source_model_sha256") != expected_source
            or handoff.get("source_model_sha256") != expected_source):
        raise ValueError("INT4 checkpoint is not from the pinned source model")
    int4_info = checkpoint.get("effective_int4")
    int4_path = Path(handoff.get("effective_int4") or "")
    if (not int4_info or not int4_path.is_file()
            or filehash(int4_path) != int4_info.get("sha256")):
        raise ValueError("effective INT4 artifact identity mismatch")
    scale_path = checkpoint_dir / "int4_scale_manifest.json"
    if filehash(scale_path) != int4_info.get("scale_manifest_sha256"):
        raise ValueError("INT4 original-scale manifest identity mismatch")
    scales_doc = read_json(scale_path)
    if scales_doc.get("status") != "fixed_original_scales" or scales_doc.get("projection_count") != 258:
        raise ValueError("INT4 original-scale manifest is incomplete")
    scale_hashes = {item["module"]: item["sha256"] for item in scales_doc["scales"]}
    if len(scale_hashes) != 258:
        raise ValueError("INT4 scale inventory is not exactly 258 projections")

    audit_path = packer / "repro" / "results" / "stock_qat_textonly_20261126" / "source_tensor_audit.json"
    audit = read_json(audit_path)
    if (audit.get("source_safetensors_sha256") != expected_source
            or audit.get("official_graph_sha256", {}).get("official_main") != filehash(stock_graph)):
        raise ValueError("pinned stock source/native graph audit does not match this package")
    matches = {row["source_tensor"]: row
               for row in audit["mapped_by_graph"]["official_main"]["matches"]
               if row.get("bits") == 4}
    if len(matches) != 258 or int4_info.get("projection_count") != 258:
        raise ValueError("pinned source audit and effective INT4 inventory differ")

    packer_scripts = str(packer / "repro" / "scripts")
    sys.path.insert(0, packer_scripts)
    from patch_official_qat_graph import (_buffer_ranges, _decode_tflite,
                                           _graph_schema, _sha256)
    from patch_official_graph_from_checkpoint import _pack_tflite
    import mmap
    import numpy as np
    from safetensors import safe_open

    module_entries = {item["module"]: item for item in int4_info["modules"]}
    if len(module_entries) != 258 or set(module_entries) != {
            name.removesuffix(".weight") for name in matches}:
        raise ValueError("QAT-LoRA projection names do not match pinned source audit")
    buffer_ids = set()
    plans = []
    with safe_open(str(int4_path), framework="numpy") as tensor_file:
        for source_name, audit_row in sorted(matches.items()):
            module = source_name.removesuffix(".weight")
            entry = module_entries[module]
            if (audit_row.get("integer_values_exact") is not True
                    or audit_row.get("official_integer_sha256") != audit_row.get("official_integer_sha256_expected")
                    or audit_row.get("logical_shape") != entry.get("logical_shape")
                    or audit_row.get("scale_sha256") != scale_hashes.get(module)):
                raise ValueError(f"pinned INT4 source/base/scale audit mismatch: {source_name}")
            if entry.get("tensor_key") not in tensor_file.keys():
                raise ValueError(f"effective INT4 tensor is missing: {source_name}")
            packed = np.asarray(tensor_file.get_tensor(entry["tensor_key"]), dtype=np.uint8)
            shape = tuple(int(value) for value in entry["logical_shape"])
            if packed.shape != (shape[0], shape[1] // 2):
                raise ValueError(f"effective INT4 tensor shape mismatch: {source_name}")
            values = packed.astype(np.int16)
            codes = np.stack(((values & 0x0F) - 8, ((values >> 4) & 0x0F) - 8), axis=-1)
            codes = codes.reshape(-1)[:int(np.prod(shape))].astype(np.int8).reshape(shape)
            payload = _pack_tflite(codes, 4)
            buffer_id = int(audit_row["official_buffer"])
            if buffer_id in buffer_ids:
                raise ValueError(f"native buffer is aliased across QAT-W projections: {buffer_id}")
            buffer_ids.add(buffer_id)
            plans.append({"source_tensor": source_name, "module": module,
                          "buffer": buffer_id, "shape": shape,
                          "expected_base_sha256": audit_row["official_integer_sha256"],
                          "effective_codes_sha256": _sha256(np.ascontiguousarray(codes)),
                          "declared_changed_values": int(entry["changed_values"]),
                          "payload": payload})

    metadata, _ = _graph_schema(staged_graph, buffer_ids)
    ranges = _buffer_ranges(staged_graph, buffer_ids)
    for item in plans:
        info = metadata[item["buffer"]]
        offset, size = ranges[item["buffer"]]
        if (info["bits"] != 4 or info["shape"] != item["shape"]
                or info["scale_sha256"] != scale_hashes[item["module"]]
                or info["quantized_dimension"] != 0 or size != len(item["payload"])
                or len(item["payload"]) != int(np.prod(item["shape"])) // 2):
            raise ValueError(f"native INT4 buffer metadata/size mismatch: {item['source_tensor']}")
        item.update(offset=offset, length=size)
    ordered_ranges = sorted((item["offset"], item["length"]) for item in plans)
    for (start, length), (next_start, _) in zip(ordered_ranges, ordered_ranges[1:]):
        if start + length > next_start:
            raise ValueError("native INT4 payload ranges overlap")
    with staged_graph.open("rb") as graph_file:
        graph = mmap.mmap(graph_file.fileno(), 0, access=mmap.ACCESS_READ)
        for item in plans:
            offset, length = item["offset"], item["length"]
            count = int(np.prod(item["shape"]))
            base_codes = _decode_tflite(graph[offset:offset + length], 4, count)
            effective_codes = _decode_tflite(item["payload"], 4, count)
            if _sha256(base_codes) != item["expected_base_sha256"]:
                raise ValueError(f"native INT4 baseline values mismatch: {item['source_tensor']}")
            if _sha256(effective_codes) != item["effective_codes_sha256"]:
                raise ValueError(f"INT4 packed payload does not decode to effective codes: {item['source_tensor']}")
            changed = int(np.count_nonzero(base_codes != effective_codes))
            if changed != item["declared_changed_values"]:
                raise ValueError(f"INT4 changed-code count differs from training receipt: {item['source_tensor']}")
            item["actual_changed_values"] = changed
        graph.close()

    source_hash = filehash(staged_graph)
    outside_before = outside_hash(staged_graph, [(item["offset"], item["length"]) for item in plans])
    with staged_graph.open("r+b") as graph_file:
        graph = mmap.mmap(graph_file.fileno(), 0, access=mmap.ACCESS_WRITE)
        for item in plans:
            graph[item["offset"]:item["offset"] + item["length"]] = item["payload"]
        graph.flush()
        for item in plans:
            actual = _sha256(_decode_tflite(
                graph[item["offset"]:item["offset"] + item["length"]], 4,
                int(np.prod(item["shape"]))))
            if actual != item["effective_codes_sha256"]:
                raise ValueError(f"native INT4 exact readback failed: {item['source_tensor']}")
        graph.close()
    outside_after = outside_hash(staged_graph, [(item["offset"], item["length"]) for item in plans])
    if outside_before != outside_after:
        raise ValueError("non-INT4 graph bytes changed during patch")
    return {"status": "native_int4_codes_patched_and_read_back",
            "packer_commit": git_head, "source_audit_sha256": filehash(audit_path),
            "source_graph_sha256": filehash(stock_graph),
            "pre_patch_staged_graph_sha256": source_hash,
            "post_patch_staged_graph_sha256": filehash(staged_graph),
            "outside_int4_payload_sha256": outside_after,
            "outside_int4_payloads_unchanged": True,
            "projection_count": len(plans),
            "changed_values": sum(item["actual_changed_values"] for item in plans),
            "changed_projection_count": sum(item["actual_changed_values"] > 0 for item in plans),
            "effective_int4_sha256": filehash(int4_path),
            "scale_manifest_sha256": filehash(scale_path),
            "source_integer_sha256_verified": True,
            "native_exact_logical_readback": True}


def package(args):
    handoff = read_json(args.handoff)
    if handoff["absolute_update"] != args.update or handoff["arm"] != args.arm:
        raise ValueError("handoff identity does not match requested arm/update")
    checkpoint_dir = Path(handoff["checkpoint_directory"])
    if filehash(checkpoint_dir / "optimizer_checkpoint.json") != handoff["source_checkpoint_sha256"]:
        raise ValueError("checkpoint metadata hash mismatch")
    if filehash(checkpoint_dir / "COMPLETE.json") != handoff["completion_marker_sha256"]:
        raise ValueError("checkpoint completion marker hash mismatch")
    marker = read_json(checkpoint_dir / "COMPLETE.json")
    for item in marker["files"]:
        path = checkpoint_dir / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or filehash(path) != item["sha256"]:
            raise ValueError(f"checkpoint file inventory mismatch: {path}")
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError("native package output is immutable")
    destination.mkdir(parents=True)
    checkpoint = read_json(checkpoint_dir / "optimizer_checkpoint.json")
    rows_tensor = Path(handoff["effective_int2"]) / "effective_selected_rows.safetensors"
    from safetensors import safe_open
    with safe_open(str(rows_tensor), framework="numpy") as reader:
        effective = {key: reader.get_tensor(key) for key in reader.keys()}
    semantic = read_json(args.semantic_rows)
    mapping = read_json(args.mapping)
    if (semantic.get("mapping_sha256") != checkpoint["effective_int2"].get("mapping_sha256")
            or semantic.get("mapping_sha256") != manifest_hash(mapping)):
        raise ValueError("checkpoint and semantic row mapping identities differ")
    expected_scales = {
        "main": hashlib.sha256(effective["main_scale"].tobytes()).hexdigest(),
        "per_layer": hashlib.sha256(effective["per_layer_scales"].tobytes()).hexdigest(),
    }
    if checkpoint["quantization_scale_hashes"] != expected_scales:
        raise ValueError("checkpoint effective scale identities differ")
    trained = {"schema": semantic["schema"], "mapping_sha256": semantic["mapping_sha256"], "rows": []}
    for entry in semantic["rows"]:
        if entry["table"].endswith("embedding_quantized"):
            codes = effective["main_codes"].reshape(-1).tolist()
        else:
            slab = int(entry["table"].rsplit("#slab", 1)[1])
            codes = effective["per_layer_codes"][slab].reshape(-1).tolist()
        trained["rows"].append({"table": entry["table"], "token_id": entry["token_id"],
                                "original_codes": entry["original_codes"],
                                "effective_codes": [int(value) for value in codes]})
    if len(trained["rows"]) != 43 or any(len(row["effective_codes"]) != len(row["original_codes"])
                                          for row in trained["rows"]):
        raise ValueError("effective selected INT2 row inventory mismatch")
    write_json(destination / "effective_rows.json", trained)
    stock = Path(args.stock_graph_dir)
    patched = destination / "patched_graphs"
    graph_receipt = patch_graphs(stock, patched, mapping, trained)
    write_json(destination / "graph_receipt.json", graph_receipt)
    stage = destination / "stage"
    shutil.copytree(stock, stage)
    for graph in mapping["graphs"]:
        shutil.copyfile(patched / graph, stage / graph)
    native_int4_receipt = None
    if not has_effective_int4(checkpoint):
        raise ValueError("fixed-grid export requires effective INT4 payload")
    if has_effective_int4(checkpoint):
        native_int4_receipt = patch_effective_int4_graph(
            stock_graph=stock / "Section10_TFLiteModel_tf_lite_prefill_decode.tflite",
            staged_graph=stage / "Section10_TFLiteModel_tf_lite_prefill_decode.tflite",
            checkpoint_dir=checkpoint_dir, checkpoint=checkpoint, handoff=handoff,
            packer=Path(args.packer))
        write_json(destination / "native_int4_receipt.json", native_int4_receipt)
    # The official package records tokenizer location in model.toml.
    import tomllib
    model_doc = tomllib.loads((stage / "model.toml").read_text(encoding="utf-8"))
    token_sections = [stage / section["data_path"] for section in model_doc["section"]
                      if section["section_type"] == "SP_Tokenizer"]
    if len(token_sections) != 1:
        raise ValueError("stock package tokenizer section is ambiguous")
    shutil.copyfile(args.registered_spm, token_sections[0])
    packer_scripts = Path(args.packer) / "repro" / "scripts"
    sys.path.insert(0, str(packer_scripts))
    from repack_official_litertlm import repack
    from audit_textonly_container_equivalence import audit_pair
    package_path = destination / "trained.litertlm"
    repack(stage, stage / "Section10_TFLiteModel_tf_lite_prefill_decode.tflite",
           package_path, destination / "package_manifest.json", text_only=True)
    unpacked = destination / "unpacked"
    run(args.cli, "unpack", package_path, "--output-dir", unpacked)
    readback = audit_pair(stage, unpacked)
    unpacked_doc=tomllib.loads((unpacked/"model.toml").read_text(encoding="utf-8"))
    read_tokens=[unpacked/s["data_path"] for s in unpacked_doc["section"] if s["section_type"]=="SP_Tokenizer"]
    if len(read_tokens)!=1 or filehash(read_tokens[0])!=filehash(args.registered_spm):
        raise ValueError("native tokenizer readback mismatch")
    drafter="Section11_TFLiteModel_tf_lite_mtp_drafter.tflite"
    if filehash(stage/drafter)!=filehash(stock/drafter):
        raise ValueError("MTP drafter staging mismatch")
    write_json(destination / "container_readback.json", readback)
    receipt = {
        "schema_version": 1, "status": "native_package_unpacked_and_logically_audited",
        "arm": args.arm, "absolute_update": args.update,
        "checkpoint_sha256": handoff["source_checkpoint_sha256"],
        "effective_int2_sha256": filehash(rows_tensor),
        "source_mapping_sha256": manifest_hash(mapping),
        "registered_spm_sha256": filehash(args.registered_spm),
        "package_path": str(package_path.resolve()),
        "package_sha256": filehash(package_path), "package_bytes": package_path.stat().st_size,
        "graph_receipt_sha256": filehash(destination / "graph_receipt.json"),
        "native_int4_receipt_sha256": (filehash(destination / "native_int4_receipt.json")
                                       if native_int4_receipt else None),
        "container_readback_sha256": filehash(destination / "container_readback.json"),
        "fixed_scales_preserved": True, "mtp_drafter_preserved": True,
        "native_int4_status": native_int4_receipt["status"] if native_int4_receipt else "arm_a_no_int4_adaptation",
        "native_inference": "not_run_by_packager",
    }
    write_json(destination / "package_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))
    return receipt


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("handoff", "semantic-rows", "mapping", "stock-graph-dir", "registered-spm",
                 "packer", "cli", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--update", type=int, required=True)
    args = parser.parse_args()
    package(args)


if __name__ == "__main__":
    main()
