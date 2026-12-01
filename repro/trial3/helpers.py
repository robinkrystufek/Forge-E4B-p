"""Shared model, scoring, export and checkpoint helpers for the fixed-grid example."""
from __future__ import annotations
import hashlib, json, math, os, pickle, random, re, shutil, tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from common import filehash, read_json, CODES as ROUTE_CODES
from portable_qat.gemma4_sparse import chunked_completion_loss, install_per_layer_scale_loader_patch
SOURCE_SHA256 = "391946da2e0bec22288e9fe50a4d31d2401c9570ba3baaf0ba43d644dadeb1d4"


def _load_model(model_dir: Path):
    if filehash(model_dir / "model.safetensors") != SOURCE_SHA256:
        raise ValueError("source mobile-QAT checkpoint SHA-256 mismatch")
    install_per_layer_scale_loader_patch()
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
        max_memory={0: "22GiB"})
    if model.config.model_type != "gemma4" or model.config.get_text_config().num_hidden_layers != 42:
        raise ValueError("loaded model is not the pinned Gemma 4 E4B text topology")
    if model.config.get_text_config().hidden_size != 2560:
        raise ValueError("loaded model hidden size differs from G0 row mapping")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.train()  # all configured model dropout rates are zero; checkpointing is needed for input gradients
    return model


def _record_tensors(item):
    ids = [x["id"] for x in item["tokens"]]
    labels = [x["label"] for x in item["tokens"]]
    prefix_len = item["prefix_token_count"]
    return (torch.tensor(ids, device="cuda", dtype=torch.long)[None, :],
            torch.tensor(labels, device="cuda", dtype=torch.long)[None, :], prefix_len)


def _logits_for_targets(binding, hidden, vocab_chunk):
    """Independent target-position projection with bounded vocabulary memory."""
    from transformers.integrations.gemma_quant import _unpack_int2, _unpack_int4, apply_srq
    head=binding.output; x=apply_srq(hidden,head.input_activation_scale); chunks=[]
    cap=binding.model.config.get_text_config().final_logit_softcapping
    for start in range(0,head.out_features,vocab_chunk):
        end=min(start+vocab_chunk,head.out_features); packed=head.weight[start:end]
        integer=(_unpack_int2(packed,head.in_features) if head.num_bits==2 else
                 _unpack_int4(packed,head.in_features) if head.num_bits==4 else packed)
        weight=integer.to(x.dtype)*head.weight_scale[start:end].to(x.dtype)
        selected=binding.rows.token_id
        if start<=selected<end:
            effective=binding.rows._fake_quant_dtype(binding.rows.main_latent,binding.rows._main_scale,x.dtype)
            local=selected-start
            weight=torch.cat((weight[:local],effective.to(weight.dtype)[None,:],weight[local+1:]),0)
        bias=head.bias[start:end] if head.bias is not None else None
        logits=apply_srq(F.linear(x,weight,bias),head.output_activation_scale)
        if cap is not None: logits=torch.tanh(logits/cap)*cap
        chunks.append(logits.float())
    return torch.cat(chunks,dim=-1)


def _greedy_argmax(binding, hidden, vocab_chunk):
    from transformers.integrations.gemma_quant import _unpack_int2, _unpack_int4, apply_srq
    head=binding.output; x=apply_srq(hidden,head.input_activation_scale)
    best_value=torch.full((x.shape[0],),float("-inf"),device=x.device)
    best_index=torch.zeros((x.shape[0],),device=x.device,dtype=torch.long)
    cap=binding.model.config.get_text_config().final_logit_softcapping
    for start in range(0,head.out_features,vocab_chunk):
        end=min(start+vocab_chunk,head.out_features); packed=head.weight[start:end]
        integer=(_unpack_int2(packed,head.in_features) if head.num_bits==2 else
                 _unpack_int4(packed,head.in_features) if head.num_bits==4 else packed)
        weight=integer.to(x.dtype)*head.weight_scale[start:end].to(x.dtype)
        selected=binding.rows.token_id
        if start<=selected<end:
            effective=binding.rows._fake_quant_dtype(binding.rows.main_latent,binding.rows._main_scale,x.dtype)
            local=selected-start
            weight=torch.cat((weight[:local],effective.to(weight.dtype)[None,:],weight[local+1:]),0)
        bias=head.bias[start:end] if head.bias is not None else None
        logits=apply_srq(F.linear(x,weight,bias),head.output_activation_scale).float()
        if cap is not None: logits=torch.tanh(logits/cap)*cap
        value,index=logits.max(dim=-1); update=value>best_value
        best_value=torch.where(update,value,best_value)
        best_index=torch.where(update,index+start,best_index)
    return best_index


def _score(model, binding, tokenizer, item, eot_id, *, compare_chunked=False, vocab_chunk=8192):
    ids, labels, prefix_len = _record_tensors(item)
    mask = torch.ones_like(ids)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        hidden = outputs.last_hidden_state[:, :-1, :]
        target_ids = labels[:, 1:]
        selected = target_ids[0].ne(-100)
        positions = torch.nonzero(selected, as_tuple=False).flatten()
        targets = target_ids[0, positions]
        logits = _logits_for_targets(binding,hidden[0, positions, :],vocab_chunk)
        logp = F.log_softmax(logits, dim=-1)
        token_logp = logp.gather(1, targets[:, None]).squeeze(1)
        ranks = 1 + (logits > logits.gather(1, targets[:, None])).sum(dim=-1)
        probabilities = token_logp.exp()
        greedy_first_id = int(logits[0].argmax().item())
        first_expected_log_probability = float(token_logp[0].item())
        first_greedy_log_probability = float(logp[0, greedy_first_id].item())
        json_token_id = 14937
        if logits.shape[-1] <= json_token_id:
            raise ValueError("token 14937 is outside the output vocabulary")
        json_token_rank = 1 + (logits[0] > logits[0, json_token_id]).sum()
        target_pieces = tokenizer.convert_ids_to_tokens(targets.tolist())
        metrics = {"per_example_mean_completion_loss": float((-token_logp.mean()).item()),
            "completion_log_likelihood": float(token_logp.sum().item()),
            "supervised_tokens": int(targets.numel()),
            "first_expected_token_id": int(targets[0].item()),
            "first_expected_token_piece": target_pieces[0],
            "first_expected_token_probability": float(probabilities[0].item()),
            "first_expected_token_rank": int(ranks[0].item()),
            "first_expected_token_log_probability": first_expected_log_probability,
            "first_greedy_token_id": greedy_first_id,
            "first_greedy_token_log_probability": first_greedy_log_probability,
            "first_expected_vs_greedy_log_probability_margin": (
                first_expected_log_probability - first_greedy_log_probability),
            "token_14937_first_completion_probability": float(logp[0, json_token_id].exp().item()),
            "token_14937_first_completion_rank": int(json_token_rank.item()),
            "target_tokens": [{"token_id": int(t), "piece": piece,
                "probability": float(p), "log_probability": float(lp), "vocab_rank": int(rank)}
                for t,p,lp,rank,piece in zip(targets.tolist(), probabilities.tolist(),
                    token_logp.tolist(), ranks.tolist(), target_pieces)]}
        if compare_chunked:
            reference = chunked_completion_loss(model, binding, ids, labels,
                attention_mask=mask, vocab_chunk_size=vocab_chunk)
            metrics["production_chunked_loss"] = float(reference.item())
            metrics["independent_loss_abs_error"] = abs(metrics["per_example_mean_completion_loss"] - float(reference.item()))
    return metrics


def _greedy(model, binding, tokenizer, item, eot_id, max_new=48):
    ids, _, prefix_len = _record_tensors(item)
    prompt = ids[:, :prefix_len]
    generated=[]
    # Greedy, unconstrained decode; this only tries the supported native cache API.
    cache_error=None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        try:
            out=model.model(input_ids=prompt,attention_mask=torch.ones_like(prompt),use_cache=True)
            cache=out.past_key_values
            for _ in range(max_new):
                nxt=int(_greedy_argmax(binding,out.last_hidden_state[:,-1,:],8192)[0].item()); generated.append(nxt)
                if nxt==eot_id: break
                input_token=torch.tensor([[nxt]],device="cuda",dtype=torch.long)
                mask=torch.ones((1,prompt.shape[1]+len(generated)),device="cuda",dtype=torch.long)
                out=model.model(input_ids=input_token,attention_mask=mask,past_key_values=cache,use_cache=True)
                cache=out.past_key_values
        except (TypeError, AttributeError, NotImplementedError, RuntimeError) as exc:
            cache_error=f"{type(exc).__name__}: {exc}"
            generated=[]
            full=prompt
            for _ in range(max_new):
                out=model.model(input_ids=full,attention_mask=torch.ones_like(full),use_cache=False)
                nxt=int(_greedy_argmax(binding,out.last_hidden_state[:,-1,:],8192)[0].item()); generated.append(nxt)
                if nxt==eot_id: break
                full=torch.cat([full,torch.tensor([[nxt]],device="cuda")],dim=1)
    content_ids=generated[:-1] if generated and generated[-1]==eot_id else generated
    return {"token_ids":generated,"text":tokenizer.decode(generated,skip_special_tokens=False),
            "text_without_eot":tokenizer.decode(content_ids,skip_special_tokens=False),
            "eot_id_emitted":bool(generated and generated[-1]==eot_id),
            "hit_diagnostic_token_cap":len(generated)==max_new,
            "cache_fallback_reason":cache_error}


def _source_embedding_rows(model, ids):
    from transformers.integrations.gemma_quant import _unpack_int2
    embed=model.get_input_embeddings(); ple=next(m for n,m in model.named_modules() if n.endswith("embed_tokens_per_layer"))
    idx=torch.tensor(ids,device="cuda",dtype=torch.long)
    def decode(module):
        packed=module.embedding_quantized[idx]
        codes=_unpack_int2(packed,module.embedding_dim).float()
        scale=module.embedding_scale[idx].float()
        return codes*scale.repeat_interleave(module.embedding_dim//scale.shape[-1],dim=-1)
    main=decode(embed)
    layer=decode(ple).reshape(len(ids),42,-1)
    return main,layer


def _behavior_metrics(item, greedy):
    raw=greedy['text']; completion=greedy.get('text_without_eot',raw)
    stripped=raw.lstrip()
    json_initiated=(stripped.startswith('{') or stripped.lower().startswith('```json'))
    first=raw.find('{'); last=raw.rfind('}')
    parsed=None; parse_error=None
    if first>=0 and last>=first:
        try: parsed=json.loads(raw[first:last+1])
        except (json.JSONDecodeError,TypeError) as exc: parse_error=f'{type(exc).__name__}: {exc}'
    else: parse_error='no JSON object delimiters'
    route=parsed.get('route') if isinstance(parsed,dict) else None
    expected=json.loads(item['target_text'])['route']
    schema_correct=(isinstance(parsed,dict) and set(parsed)=={'route'} and isinstance(route,str))
    return {'json_initiated':json_initiated,
      'json_format_activated':isinstance(parsed,dict),
      'json_schema_correct':schema_correct,
      'route_field_is_string':isinstance(route,str),
      'route_code_is_in_codebook':route in set(ROUTE_CODES.values()) if isinstance(route,str) else False,
      'expected_route_code':expected,'predicted_route_code':route,
      'intent_classification_correct':route==expected,
      'classification_correct':route==expected,
      'strict_target_exact':completion.strip()==item['target_text'],
      'parse_error':parse_error}


def _mean_init(model, rows, tokenizer, phrase, norm_preserving):
    ids=tokenizer.encode(phrase,add_special_tokens=False)
    main,ple=_source_embedding_rows(model,ids)
    main=main.mean(0); ple=ple.mean(0)
    if norm_preserving:
        phrase_main,phrase_ple=_source_embedding_rows(model,ids)
        main=main*(phrase_main.norm(dim=-1).mean()/main.norm().clamp_min(1e-12))
        ple_factor=(phrase_ple.norm(dim=-1).mean(0)/ple.norm(dim=-1).clamp_min(1e-12)).clamp(.01,100.)
        ple=ple*ple_factor[:,None]
    with torch.no_grad():
        rows.main_latent.copy_(main.to(rows.main_latent.device))
        rows.layer_latent.copy_(ple.to(rows.layer_latent.device))
    return ids


def _tensor_sha(tensor): return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def _write_json_atomic(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    if temporary.exists():
        temporary.unlink()
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _emit_status_json(document):
    """Write a compact machine-readable status line and flush stdout."""
    print(json.dumps(document, ensure_ascii=False, sort_keys=True), flush=True)


def _code_snapshot(rows, wrappers):
    with torch.no_grad():
        main=torch.clamp(torch.round(rows.main_latent/rows._main_scale),-2,1).to(torch.int8)
        ple=torch.clamp(torch.round(rows.layer_latent/rows._layer_scales[:,None]),-2,1).to(torch.int8)
        by_family={}; all_changes=0; all_count=0; clips=0
        for name,layer in sorted(wrappers.items()):
            _,codes,normalized,changed,clipped=layer.quantized_state(stochastic=False)
            family=name.rsplit('.',1)[-1]
            entry=by_family.setdefault(family,{'modules':0,'changed_codes':0,'clipped_values':0,'elements':0})
            entry['modules']+=1; entry['changed_codes']+=changed
            entry['clipped_values']+=clipped; entry['elements']+=codes.numel()
            all_changes+=changed; all_count+=codes.numel(); clips+=clipped
        return {'main_codes':main,'ple_codes':ple,'int4_by_projection_family':by_family,
                'int4_total_changed_codes':all_changes,'int4_elements':all_count,
                'int4_clipped_values':clips}


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _save_effective_candidate(root, rows, wrappers, *, condition, seed, update,
                              source_view_sha256, initialization_phrase,
                              main_lr, ple_lr, lora_lr, control_manifest_path,
                              graph_identity,
                              experiment_id='trial3-corrected-srq-diagnostic',
                              arm='DIAGNOSTIC_RESERVED_TOKEN',
                              candidate_type='bounded_overfit_diagnostic_not_production_candidate',
                              status='diagnostic_effective_codes_ready_for_native_packaging',
                              diagnostic_only=True):
    """Atomically retain exact fixed-scale effective codes from a diagnostic run."""
    from portable_qat.gemma4_sparse import export_effective_selected_rows
    from portable_qat.qat_lora import export_effective_int4
    from safetensors.torch import save_file

    root = Path(root)
    if root.exists():
        raise FileExistsError(f"diagnostic candidate output is immutable: {root}")
    handoff_path = root.with_name(root.name + '-packaging-handoff.json')
    if handoff_path.exists():
        raise FileExistsError(f"diagnostic packaging handoff is immutable: {handoff_path}")
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.pending-", dir=root.parent))
    try:
        selected = export_effective_selected_rows(
            rows, staging / 'effective_int2', source_model_sha256=SOURCE_SHA256,
            status=status.upper())
        int4 = export_effective_int4(
            wrappers, staging / 'effective_int4.safetensors',
            staging / 'int4_scale_manifest.json')
        int4['path'] = str((root / 'effective_int4.safetensors').resolve())
        int4['scale_manifest_path'] = str((root / 'int4_scale_manifest.json').resolve())
        latents = {'main_latent': rows.main_latent.detach().cpu().contiguous(),
                   'ple_latent': rows.layer_latent.detach().cpu().contiguous()}
        for name, layer in wrappers.items():
            latents['lora_A::' + name] = layer.lora_A.detach().cpu().contiguous()
            latents['lora_B::' + name] = layer.lora_B.detach().cpu().contiguous()
        state_path = staging / 'diagnostic_latents.safetensors'
        save_file(latents, str(state_path), metadata={
            'format': 'pt', 'condition': condition, 'absolute_update': str(update),
            'resumable_optimizer': 'false'})
        artifacts = [
            {'path': str(path.relative_to(staging)), 'bytes': path.stat().st_size,
             'sha256': _file_sha256(path)}
            for path in sorted(staging.rglob('*')) if path.is_file()]
        manifest = {
            'schema_version': 1, 'status': status,
            'candidate_type': candidate_type,
            'condition': condition, 'absolute_update': update, 'condition_seed': seed,
            'source_model_sha256': SOURCE_SHA256,
            'source_view_sha256': source_view_sha256,
            'token_id': rows.token_id, 'mapping_sha256': rows.mapping_sha256,
            'initialization_phrase': initialization_phrase,
            'learning_rates': {'main_int2': main_lr, 'ple_int2': ple_lr,
                               'qat_lora_int4': lora_lr},
            'fixed_original_scales': True,
            'effective_int2': selected, 'effective_int4': int4,
            'latents_file': state_path.name,
            'latents_sha256': hashlib.sha256(state_path.read_bytes()).hexdigest(),
            'resumable_optimizer_state_saved': False,
            'artifacts': artifacts}
        manifest_path = staging / 'diagnostic_candidate_manifest.json'
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n',
                                 encoding='utf-8')
        scale_hashes = {
            'main': hashlib.sha256(rows._main_scale.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
            'per_layer': hashlib.sha256(rows._layer_scales.detach().cpu().contiguous().numpy().tobytes()).hexdigest()}
        checkpoint = {
            'schema_version': 1, 'arm': arm,
            'absolute_update': update, 'candidate_type': candidate_type,
            'source_model_sha256': SOURCE_SHA256,
            'training_view_sha256': source_view_sha256,
            'tokenizer_manifest_sha256': _file_sha256(control_manifest_path),
            'quantization_scale_hashes': scale_hashes,
            'effective_int2': selected, 'effective_int4': int4,
            'latents_file': state_path.name,
            'latents_sha256': _file_sha256(state_path)}
        checkpoint_path = staging / 'optimizer_checkpoint.json'
        checkpoint_path.write_text(json.dumps(checkpoint, indent=2, sort_keys=True) + '\n',
                                   encoding='utf-8')
        inventory = [
            {'path': str(path.relative_to(staging)), 'bytes': path.stat().st_size,
             'sha256': _file_sha256(path)}
            for path in sorted(staging.rglob('*')) if path.is_file()]
        complete = {'arm': arm, 'update': update,
                    'files': inventory, 'verified': True,
                    'resumable_optimizer_state_saved': False}
        complete_path = staging / 'COMPLETE.json'
        complete_path.write_text(json.dumps(complete, indent=2, sort_keys=True) + '\n',
                                 encoding='utf-8')
        with manifest_path.open('r+b') as stream:
            stream.flush(); os.fsync(stream.fileno())
        with checkpoint_path.open('r+b') as stream:
            stream.flush(); os.fsync(stream.fileno())
        with complete_path.open('r+b') as stream:
            stream.flush(); os.fsync(stream.fileno())
        os.rename(staging, root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    manifest_path = root / 'diagnostic_candidate_manifest.json'
    handoff = {
        'schema_version': 1, 'experiment': experiment_id,
        'arm': arm, 'absolute_update': update,
        'source_checkpoint': str((root / 'optimizer_checkpoint.json').resolve()),
        'source_checkpoint_sha256': _file_sha256(root / 'optimizer_checkpoint.json'),
        'effective_int2': str((root / 'effective_int2').resolve()),
        'effective_int4': str((root / 'effective_int4.safetensors').resolve()),
        'quantization_scale_hashes': scale_hashes,
        'control_token_manifest': str(Path(control_manifest_path).resolve()),
        'tokenizer_manifest_sha256': _file_sha256(control_manifest_path),
        'source_model_sha256': SOURCE_SHA256, 'graph_identity': graph_identity,
        'export_configuration': {'fixed_original_scales': True, 'token_id': rows.token_id,
                                 'diagnostic_only': diagnostic_only, 'optimizer_resumable': False},
        'expected_output_directory': str(root.parent / (root.name + '-native-package')),
        'checkpoint_directory': str(root.resolve()),
        'completion_marker_sha256': _file_sha256(root / 'COMPLETE.json')}
    handoff_path.write_text(json.dumps(handoff, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return {'directory': str(root.resolve()),
            'manifest_sha256': _file_sha256(manifest_path),
            'packaging_handoff': str(handoff_path.resolve()),
            'packaging_handoff_sha256': _file_sha256(handoff_path),
            'completion_marker_sha256': _file_sha256(root / 'COMPLETE.json'),
            'latents_sha256': _file_sha256(root / 'diagnostic_latents.safetensors'),
            'effective_int2_sha256': selected['tensor_file_sha256'],
            'effective_int4_sha256': int4['sha256'],
            'scale_manifest_sha256': int4['scale_manifest_sha256']}


def _save_recoverable_checkpoint(root, update, model, rows, wrappers, optimizer, scheduler, history):
    from safetensors.torch import save_file
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=f".u{update:03d}-",dir=root))
    try:
        tensors={"main_latent":rows.main_latent.detach().cpu().contiguous(),
                 "ple_latent":rows.layer_latent.detach().cpu().contiguous()}
        for n,l in wrappers.items():
            tensors["lora_A::"+n]=l.lora_A.detach().cpu().contiguous()
            tensors["lora_B::"+n]=l.lora_B.detach().cpu().contiguous()
        save_file(tensors,str(stage/"trainables.safetensors"))
        param_names={id(rows.main_latent):"main_latent",id(rows.layer_latent):"ple_latent"}
        for n,l in wrappers.items():
            param_names[id(l.lora_A)]="lora_A::"+n;param_names[id(l.lora_B)]="lora_B::"+n
        opt={}
        for param,state in optimizer.state.items():
            pname=param_names[id(param)]
            for key,val in state.items():
                if torch.is_tensor(val): opt[f"{pname}::{key}"]=val.detach().cpu().contiguous()
        if not opt: opt["__empty_optimizer_state__"]=torch.zeros(0,dtype=torch.float32)
        save_file(opt,str(stage/"optimizer.safetensors"))
        group_specs=[]
        for group in optimizer.param_groups:
            group_specs.append({k:v for k,v in group.items() if k!="params"} |
                {"parameter_names":[param_names[id(p)] for p in group["params"]]})
        rng={"scheduler":scheduler.state_dict(),"optimizer_param_groups":group_specs,
             "update":update,"history":history,"trainable_tensor_names":sorted(tensors),
             "source_model_sha256":SOURCE_SHA256,"token_id":rows.token_id,
             "mapping_sha256":rows.mapping_sha256,
             "main_scale_sha256":hashlib.sha256(rows._main_scale.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
             "ple_scale_sha256":hashlib.sha256(rows._layer_scales.detach().cpu().contiguous().numpy().tobytes()).hexdigest()}
        (stage/"state.json").write_text(json.dumps(rng,allow_nan=False,indent=2)+"\n",encoding="utf-8")
        with (stage/"rng.pkl").open("wb") as f:
            pickle.dump({"python":random.getstate(),"numpy":np.random.get_state(),
                "torch_cpu":torch.get_rng_state(),"torch_cuda":torch.cuda.get_rng_state_all()},f,protocol=4)
        files=[]
        for p in sorted(stage.iterdir()):
            files.append({"name":p.name,"bytes":p.stat().st_size,"sha256":filehash(p)})
        marker={"update":update,"files":files,"verified":True}
        (stage/"COMPLETE.json").write_text(json.dumps(marker,indent=2)+"\n",encoding="utf-8")
        for p in stage.iterdir():
            with p.open("rb+") as f: f.flush();os.fsync(f.fileno())
        final=root/f"update-{update:03d}"
        if final.exists(): raise FileExistsError(final)
        os.rename(stage,final)
        committed=json.loads((final/"COMPLETE.json").read_text(encoding="utf-8"))
        if not committed.get("verified") or any(filehash(final/f["name"])!=f["sha256"] for f in committed["files"]):
            raise IOError(f"checkpoint artifact hash verification failed at update {update}")
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True); raise
    return {"path":str(final.resolve()),"complete_sha256":filehash(final/"COMPLETE.json")}
