"""Training-backend numerical ablations for immutable update-0/update-50 states."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from common import CODES, filehash, read_json, rows as read_rows
from helpers import SOURCE_SHA256, _load_model
from evaluate import validate_dev
from portable_qat.gemma4_sparse import Gemma4SparseRowsBinding
from portable_qat.qat_lora import install_qat_lora
from portable_qat.sparse_rows import SparseSelectedRows
from portable_qat.srq_ste import install_transformers_srq_ste_with_original
from helpers import _score, _greedy
from helpers import _behavior_metrics

CODE_TO_INTENT = {v: k for k, v in CODES.items()}
EXPECTED_SDK = "cd0600348f7b9b6c5623a696d79bc95835445f1ac5fb7a5535b14802697845f6"


def ids(value):
    if hasattr(value, "keys") and "input_ids" in value:
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value[0] if value and isinstance(value[0], list) else value)


def make_route_item(user, intent, pair_id, record_id, system, target, tokenizer, eot, token_id):
    messages = ([{"role": "system", "content": system}] if system is not None else [])
    messages.append({"role": "user", "content": user})
    prefix = ids(tokenizer.apply_chat_template(messages, tokenize=True,
        add_generation_prompt=True, enable_thinking=False))
    control_count = prefix.count(int(token_id))
    if control_count != (1 if system is not None else 0):
        raise ValueError(f"control-token role count mismatch for {record_id}")
    full = ids(tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": target}],
        tokenize=True, add_generation_prompt=False, enable_thinking=False))
    if full[:len(prefix)] != prefix:
        raise ValueError(f"template prefix mismatch for {record_id}")
    completion = full[len(prefix):]
    if not completion or completion.count(eot) != 1:
        raise ValueError(f"routing target/EOT contract mismatch for {record_id}")
    end = completion.index(eot) + 1
    if end != 8:
        raise ValueError(f"routing target must supervise exactly eight tokens for {record_id}")
    labels = [-100] * len(prefix) + completion[:end] + [-100] * (len(full) - len(prefix) - end)
    return {"id": record_id, "pair_id": pair_id, "intent": intent, "user": user,
        "system": system, "target_text": target,
        "tokens": [{"id": token, "label": labels[i]} for i, token in enumerate(full)],
        "prefix_token_count": len(prefix), "supervised_token_count": end}


def classify_no_text(item, generated):
    behavior = _behavior_metrics(item, generated)
    return {"json_initiated": behavior["json_initiated"],
        "json_format_activated": behavior["json_format_activated"],
        "schema_correct": behavior["json_schema_correct"],
        "known_route_code": behavior["route_code_is_in_codebook"],
        "exact_classification": behavior["intent_classification_correct"],
        "strict_target_exact": behavior["strict_target_exact"],
        "generated_token_count": len(generated.get("token_ids", [])),
        "generated_ids_sha256": hashlib.sha256(json.dumps(
            generated.get("token_ids", []), separators=(",", ":")).encode()).hexdigest()}


def effective_code_audit(rows, wrappers):
    with torch.no_grad():
        main = torch.clamp(torch.round(rows.main_latent / rows._main_scale), -2, 1).to(torch.int8)
        ple = torch.clamp(torch.round(rows.layer_latent / rows._layer_scales[:, None]), -2, 1).to(torch.int8)
        main_bytes = main.cpu().contiguous().numpy().tobytes()
        ple_bytes = ple.cpu().contiguous().numpy().tobytes()
        by_family = {}
        projection_hash = hashlib.sha256()
        for name, layer in sorted(wrappers.items()):
            _, codes, _, changed, clipped = layer.quantized_state(stochastic=False)
            codes_cpu = codes.detach().to(torch.int8).cpu().contiguous()
            projection_hash.update(name.encode("utf-8") + b"\0" + codes_cpu.numpy().tobytes())
            family = name.rsplit(".", 1)[-1]
            row = by_family.setdefault(family, {"modules": 0, "code_transitions_vs_original_int4": 0,
                "clipped_latent_values": 0, "effective_code_elements": 0})
            row["modules"] += 1
            row["code_transitions_vs_original_int4"] += int(changed)
            row["clipped_latent_values"] += int(clipped)
            row["effective_code_elements"] += codes.numel()
        return {"main_effective_code_sha256": hashlib.sha256(main_bytes).hexdigest(),
            "main_nonzero_codes": int(torch.count_nonzero(main).item()),
            "ple_effective_code_sha256": hashlib.sha256(ple_bytes).hexdigest(),
            "ple_nonzero_codes": int(torch.count_nonzero(ple).item()),
            "int4_effective_code_sha256": projection_hash.hexdigest(),
            "int4_by_family": by_family}


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def verify_checkpoint(directory, expected_update):
    marker = read_json(directory / "COMPLETE.json")
    if marker.get("verified") is not True:
        raise ValueError("checkpoint lacks verified immutable completion marker")
    for entry in marker.get("files", []):
        path = directory / entry["name"]
        if not path.is_file() or filehash(path) != entry["sha256"]:
            raise ValueError("checkpoint immutable file hash mismatch")
    state = read_json(directory / "state.json")
    if int(state.get("update", -1)) != expected_update:
        raise ValueError("checkpoint update number mismatch")
    return state


def main():
    ap = argparse.ArgumentParser()
    for key in ("model-dir", "tokenizer", "semantic-rows", "control-manifest",
                "objective-audit", "dev-jsonl", "initial-checkpoint",
                "trained-checkpoint", "output"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--torch-threads", type=int, default=4)
    a = ap.parse_args()
    out = a.output
    if out.exists():
        raise FileExistsError("ablation output is immutable and must be fresh")

    torch.set_num_threads(a.torch_threads)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True, trust_remote_code=False)
    g0 = read_json(a.control_manifest)
    semantic = read_json(a.semantic_rows)
    if g0.get("mapping_sha256") != semantic.get("mapping_sha256"):
        raise ValueError("selected-row mapping identity mismatch")
    eot = int(g0["completion_contract"]["eot_id"])
    audit = read_json(a.objective_audit)
    train_source = [r for r in audit["annotated_examples"] if r["id"].startswith("clinc150-train-")]
    train_items = [r for r in train_source if r["mode"] == "routing"]
    if len(train_items) != 6 or {r["intent"] for r in train_items} != set(CODES):
        raise ValueError("fixed training panel must contain one request per intent")

    dev_records = read_rows(a.dev_jsonl)
    validate_dev(dev_records)
    dev_candidates = {intent: [] for intent in CODES}
    for route in sorted(dev_records,key=lambda r:r["pair_id"]):
        dev_candidates[route["intent"]].append(route)
    dev_items,dev_pairs=[],[]
    for intent in CODES:
        for route in dev_candidates[intent][:2]:
            pair_id=route["pair_id"]
            dev_items.append(make_route_item(route["messages"][1]["content"],intent,pair_id,route["id"],
                g0["reserved_token"],route["messages"][2]["content"],tokenizer,eot,g0["token_id"]))
            dev_pairs.append(pair_id)
    if len(dev_items) != 12 or len(set(dev_pairs)) != 12:
        raise ValueError("balanced dev subset must be 12 unique requests")
    train_items = sorted(train_items, key=lambda item: item["intent"])
    dev_items = sorted(dev_items, key=lambda item: (item["intent"], item["pair_id"]))
    panel = [("train", item) for item in train_items] + [("dev", item) for item in dev_items]

    initial = load_file(str(a.initial_checkpoint / "trainables.safetensors"), device="cpu")
    trained = load_file(str(a.trained_checkpoint / "trainables.safetensors"), device="cpu")
    expected = {"main_latent", "ple_latent"}
    for key in trained:
        if key.startswith("lora_A::") or key.startswith("lora_B::"):
            expected.add(key)
    if set(initial) != expected or set(trained) != expected:
        raise ValueError("update-0/update-50 checkpoint trainable inventory mismatch")
    if any(torch.count_nonzero(initial[k]).item() for k in initial if k.startswith("lora_B::")):
        raise ValueError("update-0 INT4 baseline must have zero effective LoRA B")
    run_manifest = read_json(a.initial_checkpoint.parent.parent / "run_manifest.json")
    if run_manifest.get("status")!="exact_greedy_6_of_6" or run_manifest.get("stopped_at_update")!=50 or run_manifest.get("final_update")!=50:
        raise ValueError("ablation requires an actual update-50 early stop")
    initial_state = verify_checkpoint(a.initial_checkpoint, 0)
    trained_state = verify_checkpoint(a.trained_checkpoint, 50)
    if (run_manifest.get("semantic_rows_sha256") != filehash(a.semantic_rows)
            or run_manifest.get("source_model_sha256") != SOURCE_SHA256
            or run_manifest.get("initial_main_sha256") != tensor_sha(initial["main_latent"])
            or run_manifest.get("initial_ple_sha256") != tensor_sha(initial["ple_latent"])):
        raise ValueError("update-0 checkpoint is not the accepted JSON-routing-only initialization")
    for state in (initial_state, trained_state):
        if (state.get("source_model_sha256") != SOURCE_SHA256
                or state.get("token_id") != g0["token_id"]
                or state.get("mapping_sha256") != g0["mapping_sha256"]):
            raise ValueError("checkpoint source/token/mapping identity mismatch")
    if any(initial_state.get(key) != trained_state.get(key)
           for key in ("main_scale_sha256", "ple_scale_sha256")):
        raise ValueError("update-0/update-50 checkpoints use different INT2 scales")

    if filehash(a.model_dir / "model.safetensors") != SOURCE_SHA256:
        raise ValueError("pinned source checkpoint hash mismatch")
    model = _load_model(a.model_dir)
    rows = SparseSelectedRows(semantic, token_id=g0["token_id"],
        mapping_sha256=g0["mapping_sha256"]).to("cuda")
    with torch.no_grad():
        rows.main_latent.copy_(initial["main_latent"].to(rows.main_latent))
        rows.layer_latent.copy_(initial["ple_latent"].to(rows.layer_latent))
    if (hashlib.sha256(rows._main_scale.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            != initial_state.get("main_scale_sha256")
            or hashlib.sha256(rows._layer_scales.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            != initial_state.get("ple_scale_sha256")):
        raise ValueError("checkpoint fixed original INT2 scale identity mismatch")
    binding = Gemma4SparseRowsBinding(model, rows)
    wrappers = install_qat_lora(model, rank=16, alpha=32, factor_dropout=0.05)
    if len(wrappers) != 258:
        raise ValueError("expected exactly 258 fixed-grid INT4 projections")
    _, restore_srq = install_transformers_srq_ste_with_original()
    out.mkdir(parents=True)
    configs = {
        "A_semantic_int2_original_int4": ("initial", "initial"),
        "B_trained_int2_original_int4": ("trained", "initial"),
        "C_semantic_int2_trained_int4": ("initial", "trained"),
        "D_trained_int2_trained_int4": ("trained", "trained"),
    }
    summary = {"schema_version": 1, "status": "running",
        "runner_sha256": filehash(Path(__file__)),
        "source_model_sha256": SOURCE_SHA256,
        "dev_sha256": filehash(a.dev_jsonl),
        "initial_trainables_sha256": filehash(a.initial_checkpoint / "trainables.safetensors"),
        "trained_trainables_sha256": filehash(a.trained_checkpoint / "trainables.safetensors"),
        "control_manifest_sha256": filehash(a.control_manifest),
        "semantic_rows_sha256": filehash(a.semantic_rows),
        "heldout_used": False, "optimizer_updates": 0,
        "dev_subset_method": "first two pair-id-sorted requests per intent from frozen dev",
        "dev_pair_ids": dev_pairs, "configs": []}
    result_file = out / "ablation-numerical-results.jsonl"
    t0 = time.monotonic()
    try:
        for config, (row_state, lora_state) in configs.items():
            source_rows = initial if row_state == "initial" else trained
            lora_rows = initial if lora_state == "initial" else trained
            with torch.no_grad():
                rows.main_latent.copy_(source_rows["main_latent"].to(rows.main_latent))
                rows.layer_latent.copy_(source_rows["ple_latent"].to(rows.layer_latent))
                for name, layer in wrappers.items():
                    layer.lora_A.copy_(lora_rows["lora_A::" + name].to(layer.lora_A))
                    layer.lora_B.copy_(lora_rows["lora_B::" + name].to(layer.lora_B))
            model.eval()
            code_audit = effective_code_audit(rows, wrappers)
            config_row = {"name": config, "INT2_state": row_state, "INT4_state": lora_state,
                "effective_code_audit": code_audit,
                "cases": 0, "routing": {"n": 0, "json_initiated": 0, "schema_correct": 0,
                    "exact_classification": 0, "mean_first_expected_probability": 0.0,
                    "mean_first_expected_rank": 0.0, "mean_completion_ce": 0.0},
                "by_split": {split: {"n": 0, "json_initiated": 0, "schema_correct": 0,
                    "exact_classification": 0, "mean_first_expected_probability": 0.0,
                    "mean_first_expected_rank": 0.0, "mean_completion_ce": 0.0}
                    for split in ("train", "dev")},
                "no_system": {"n": 0, "json_initiated": 0, "schema_correct": 0,
                    "known_route_code": 0, "exact_classification": 0}}
            for split, base_item in panel:
                for condition in ("reserved_token", "no_system"):
                    item = base_item
                    if condition == "no_system":
                        item = make_route_item(base_item["user"], base_item["intent"],
                            base_item["pair_id"], base_item["id"] + "-no-system", None,
                            base_item["target_text"], tokenizer, eot, g0["token_id"])
                    score = _score(model, binding, tokenizer, item, eot,
                        compare_chunked=False, vocab_chunk=8192)
                    greedy = _greedy(model, binding, tokenizer, item, eot, max_new=16)
                    behavior = classify_no_text(item, greedy)
                    row = {"configuration": config, "split": split,
                        "record_id": base_item["id"], "pair_id": base_item["pair_id"],
                        "intent": base_item["intent"], "condition": condition,
                        "completion_ce": score["per_example_mean_completion_loss"],
                        "completion_log_likelihood": score["completion_log_likelihood"],
                        "first_expected_token_id": score["first_expected_token_id"],
                        "first_expected_token_probability": score["first_expected_token_probability"],
                        "first_expected_token_rank": score["first_expected_token_rank"],
                        "first_expected_vs_greedy_log_probability_margin": score["first_expected_vs_greedy_log_probability_margin"],
                        "json_opener_14937_probability": score["token_14937_first_completion_probability"],
                        "json_opener_14937_rank": score["token_14937_first_completion_rank"],
                        "greedy_metrics": behavior}
                    with result_file.open("a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                    config_row["cases"] += 1
                    if condition == "reserved_token":
                        acc = config_row["routing"]
                        split_acc = config_row["by_split"][split]
                        acc["n"] += 1
                        split_acc["n"] += 1
                        acc["json_initiated"] += int(behavior["json_initiated"])
                        acc["schema_correct"] += int(behavior["schema_correct"])
                        acc["exact_classification"] += int(behavior["exact_classification"])
                        acc["mean_first_expected_probability"] += score["first_expected_token_probability"]
                        acc["mean_first_expected_rank"] += score["first_expected_token_rank"]
                        acc["mean_completion_ce"] += score["per_example_mean_completion_loss"]
                        split_acc["json_initiated"] += int(behavior["json_initiated"])
                        split_acc["schema_correct"] += int(behavior["schema_correct"])
                        split_acc["exact_classification"] += int(behavior["exact_classification"])
                        split_acc["mean_first_expected_probability"] += score["first_expected_token_probability"]
                        split_acc["mean_first_expected_rank"] += score["first_expected_token_rank"]
                        split_acc["mean_completion_ce"] += score["per_example_mean_completion_loss"]
                    else:
                        acc = config_row["no_system"]
                        acc["n"] += 1
                        acc["json_initiated"] += int(behavior["json_initiated"])
                        acc["schema_correct"] += int(behavior["schema_correct"])
                        acc["known_route_code"] += int(behavior["known_route_code"])
                        acc["exact_classification"] += int(behavior["exact_classification"])
            for metric in ("mean_first_expected_probability", "mean_first_expected_rank", "mean_completion_ce"):
                config_row["routing"][metric] /= config_row["routing"]["n"]
            for split_acc in config_row["by_split"].values():
                for metric in ("mean_first_expected_probability", "mean_first_expected_rank", "mean_completion_ce"):
                    split_acc[metric] /= split_acc["n"]
            summary["configs"].append(config_row)
            with (out / "ablation-summary.json").open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, sort_keys=True, allow_nan=False)
                f.write("\n")
            print(json.dumps({"configuration": config,
                "reserved_exact": config_row["routing"]["exact_classification"],
                "cases": config_row["cases"]}), flush=True)
    finally:
        binding.close()
        restore_srq()
    summary["status"] = "complete"
    summary["elapsed_seconds"] = time.monotonic() - t0
    with (out / "ablation-summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps({"status": "complete", "summary": str(out / "ablation-summary.json"),
                      "raw_numeric_cases": str(result_file)}, sort_keys=True))


if __name__ == "__main__":
    main()
