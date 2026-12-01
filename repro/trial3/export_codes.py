"""Materialize fixed-grid native candidates from immutable training checkpoints on CPU."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

import torch
from common import filehash, read_json
from helpers import SOURCE_SHA256
from portable_qat.gemma4_sparse import install_per_layer_scale_loader_patch
from portable_qat.qat_lora import install_qat_lora
from portable_qat.sparse_rows import SparseSelectedRows
from helpers import _save_effective_candidate, _tensor_sha

def verify_checkpoint(path: Path, expected_update: int):
    marker=read_json(path/'COMPLETE.json')
    if not marker.get('verified') or marker.get('update')!=expected_update:
        raise ValueError(f'incomplete or wrong-update checkpoint: {path}')
    for item in marker['files']:
        file=path/item['name']
        if not file.is_file() or file.stat().st_size!=item['bytes'] or filehash(file)!=item['sha256']:
            raise IOError(f'checkpoint artifact failed hash validation: {file}')
    state=read_json(path/'state.json')
    if state.get('update')!=expected_update or state.get('source_model_sha256')!=SOURCE_SHA256:
        raise ValueError(f'checkpoint provenance mismatch: {path}')
    return state

def run(a):
    torch.set_num_threads(a.torch_threads)
    run_manifest=read_json(a.run_manifest); g0=read_json(a.control_manifest)
    trained_update=run_manifest.get('stopped_at_update')
    if run_manifest.get('status')!='exact_greedy_6_of_6' or trained_update not in (25,50,100,150,200):
        raise ValueError('native export requires the original scheduled exact-six early-stop criterion')
    if run_manifest.get('final_update')!=trained_update:
        raise ValueError('run manifest final update differs from selected checkpoint')
    if a.historical_target and trained_update!=50:
        raise ValueError('historical target requires update 50; fresh reproduction reached a different checkpoint')
    if any(run_manifest.get(k)!=filehash(p) for k,p in (
        ('semantic_rows_sha256',a.semantic_rows),('control_manifest_sha256',a.control_manifest),
        ('objective_audit_sha256',a.objective_audit))):
        raise ValueError('run manifest input identity mismatch')
    if filehash(a.model_dir/'model.safetensors')!=SOURCE_SHA256:
        raise ValueError('source model SHA-256 mismatch')
    semantic=read_json(a.semantic_rows)
    if semantic['mapping_sha256']!=g0['mapping_sha256']:
        raise ValueError('semantic-row and tokenizer mapping identities differ')
    checkpoints={u:a.checkpoint_root/f'update-{u:03d}' for u in (0,trained_update)}
    states={u:verify_checkpoint(p,u) for u,p in checkpoints.items()}
    from safetensors.torch import load_file
    loaded={u:load_file(str(p/'trainables.safetensors'),device='cpu') for u,p in checkpoints.items()}
    if _tensor_sha(loaded[0]['main_latent'])!=run_manifest['initial_main_sha256'] or _tensor_sha(loaded[0]['ple_latent'])!=run_manifest['initial_ple_sha256']:
        raise ValueError('update-0 checkpoint differs from the accepted ordinary-mean initialization')
    install_per_layer_scale_loader_patch()
    from transformers import AutoModelForImageTextToText
    model=AutoModelForImageTextToText.from_pretrained(a.model_dir,local_files_only=True,
        trust_remote_code=False,dtype=torch.bfloat16,device_map={'':'cpu'},low_cpu_mem_usage=True)
    if model.config.model_type!='gemma4' or model.config.get_text_config().num_hidden_layers!=42:
        raise ValueError('CPU model loader did not produce the pinned Gemma 4 42-layer model')
    model.config.use_cache=False
    for p in model.parameters(): p.requires_grad_(False)
    rows=SparseSelectedRows(semantic,token_id=g0['token_id'],mapping_sha256=g0['mapping_sha256']).to('cpu')
    main_scale=hashlib.sha256(rows._main_scale.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    ple_scale=hashlib.sha256(rows._layer_scales.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    if any(main_scale!=s.get('main_scale_sha256') or ple_scale!=s.get('ple_scale_sha256') for s in states.values()):
        raise ValueError('checkpoint fixed INT2 scale identities differ from loaded CPU row mapping')
    wrappers=install_qat_lora(model,rank=16,alpha=32,factor_dropout=.05)
    if len(wrappers)!=258: raise ValueError(f'expected 258 QAT-LoRA projections, found {len(wrappers)}')
    expected={'main_latent','ple_latent'}
    for n in wrappers: expected.update(('lora_A::'+n,'lora_B::'+n))
    if any(set(d)!=expected for d in loaded.values()): raise ValueError('trainable checkpoint tensor inventory mismatch')
    if any(torch.count_nonzero(loaded[0]['lora_B::'+n]).item() for n in wrappers):
        raise ValueError('zero-update package baseline has a nonzero LoRA B factor')
    graph_identity={'official_package_sha256':a.official_sha256,'stock_graph_dir':str(a.stock_graph_dir.resolve()),
        'stock_decoder_graph_sha256':filehash(a.stock_graph_dir/'Section10_TFLiteModel_tf_lite_prefill_decode.tflite'),
        'registered_spm_sha256':filehash(a.registered_spm),'packer_commit':a.packer_commit}
    a.output_root.mkdir(parents=True,exist_ok=False)
    reports=[]
    for update in (0,trained_update):
        doc=loaded[update]
        with torch.no_grad():
            rows.main_latent.copy_(doc['main_latent'].to(rows.main_latent))
            rows.layer_latent.copy_(doc['ple_latent'].to(rows.layer_latent))
            for name,layer in wrappers.items():
                layer.lora_A.copy_(doc['lora_A::'+name].to(layer.lora_A))
                layer.lora_B.copy_(doc['lora_B::'+name].to(layer.lora_B))
        report=_save_effective_candidate(a.output_root/f'update-{update:03d}-effective',rows,wrappers,
            condition='reserved_token',seed=17026,update=update,
            source_view_sha256=filehash(a.objective_audit),initialization_phrase='JSON routing only',
            main_lr=.002,ple_lr=.004,lora_lr=.0002,control_manifest_path=a.control_manifest,
            graph_identity=graph_identity,experiment_id='trial3-fixed-grid-high-lr-v1',
            arm='TRIAL3_HIGH_LR_RESERVED_TOKEN',candidate_type='six-example-fixed-grid-training-candidate',
            status='fixed_grid_high_lr_effective_codes_ready_for_native_packaging',diagnostic_only=True)
        reports.append({'update':update,'directory':report['directory'],'manifest_sha256':report['manifest_sha256'],
            'packaging_handoff':report['packaging_handoff'],'handoff_sha256':report['packaging_handoff_sha256'],
            'effective_int2_sha256':report['effective_int2_sha256'],'effective_int4_sha256':report['effective_int4_sha256'],
            'scale_manifest_sha256':report['scale_manifest_sha256']})
    result={'status':'fixed_grid_training_candidates_materialized','run_id':'trial3-fixed-grid-high-lr-v1',
        'source_model_sha256':SOURCE_SHA256,'checkpoint_hashes_verified':True,'trained_update':trained_update,'historical_update50_target_met':trained_update==50,
        'base_model_loaded_on_cpu':True,'gpu_used':False,'projection_count':len(wrappers),
        'fixed_original_scales':True,'candidates':reports,'heldout_used':False,'prompt_text_written':False}
    (a.output_root/'candidate-export-receipt.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    for k in ('model-dir','run-manifest','checkpoint-root','semantic-rows','control-manifest','objective-audit','stock-graph-dir','registered-spm','output-root'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--official-sha256',required=True); p.add_argument('--packer-commit',required=True)
    p.add_argument('--torch-threads',type=int,default=4)
    p.add_argument('--historical-target',action='store_true')
    a=p.parse_args(); run(a)
if __name__=='__main__': main()
