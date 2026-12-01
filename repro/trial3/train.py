"""Single authorized high-learning-rate fixed-grid Trial 3 run."""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, re, pickle
from pathlib import Path

import numpy as np
import torch
from common import filehash, read_json
from helpers import SOURCE_SHA256, _load_model
from common import CONFIG
from portable_qat.gemma4_sparse import Gemma4SparseRowsBinding, chunked_completion_loss
from portable_qat.qat_lora import install_qat_lora, signed_int4_endpoint_count
from portable_qat.sparse_rows import SparseSelectedRows
from portable_qat.srq_ste import install_transformers_srq_ste_with_original
from helpers import (_behavior_metrics, _code_snapshot, _emit_status_json,
    _greedy, _mean_init, _record_tensors, _score, _tensor_sha,
    _write_json_atomic)
from helpers import _save_recoverable_checkpoint

MILESTONES=(0,5,10,25,50,75,100,150,200)
GREEDY=(25,50,100,150,200)
INIT_MAIN="015677f8b35cfd354a493797245239906344461ed97488874c006e4b787c947b"
INIT_PLE="fa8730a3c822ea92e4d7b5367d87006ab7b46d61435216d8baecdf3d8a8a8a23"

class ConstantAfterWarmup:
    def __init__(self, groups): self.update=0; self.base=[g['lr'] for g in groups]
    def apply(self, groups, update):
        self.update=update; factor=min(update/5.0,1.0)
        for g,lr in zip(groups,self.base): g['lr']=lr*factor
    def state_dict(self): return {'update':self.update,'base_lrs':self.base,'warmup_updates':5,'constant_after':5}

def _per_projection(wrappers, base_codes):
    output={}; by_layer={}; by_family={}
    with torch.no_grad():
        for name,layer in sorted(wrappers.items()):
            _,codes,normalized,changed,clipped=layer.quantized_state(stochastic=False)
            n=re.search(r'\.layers\.(\d+)\.',name); layer_id=int(n.group(1)) if n else -1
            family=name.rsplit('.',1)[-1]; transitions=int((codes!=base_codes[name]).sum().item())
            delta=layer.delta_weight(stochastic=False).detach().float()
            base=layer.base_layer._dequantize_weights(dtype=torch.float32).detach()
            scale=layer.base_layer.weight_scale.detach().float()
            if scale.ndim==1: scale=scale.unsqueeze(-1)
            if scale.shape[-1]==1: scale=scale.expand_as(base)
            elif base.shape[-1]%scale.shape[-1]==0: scale=scale.repeat_interleave(base.shape[-1]//scale.shape[-1],dim=-1)
            if scale.shape!=base.shape: raise ValueError(f'INT4 grid geometry mismatch: {name}')
            grid=(delta/scale).abs()
            output[name]={'layer':layer_id,'family':family,'transitions':transitions,
                'clipped':int(clipped),'elements':int(codes.numel()),
                'endpoint_saturated':signed_int4_endpoint_count(codes),
                'latent_displacement_grid_units':{'median':float(grid.median().item()),'p90':float(torch.quantile(grid.flatten(),.9).item()),'max':float(grid.max().item())}}
            key=str(layer_id); row=by_layer.setdefault(key,{'families':{},'transitions':0,'clipped':0,'endpoint_saturated':0,'elements':0})
            f=row['families'].setdefault(family,{'modules':0,'transitions':0,'clipped':0,'endpoint_saturated':0,'elements':0})
            for d in (row,f):
                d['transitions']+=transitions; d['clipped']+=int(clipped)
                d['endpoint_saturated']+=output[name]['endpoint_saturated']; d['elements']+=int(codes.numel())
            f['modules']+=1
            q=by_family.setdefault(family,{'modules':0,'transitions':0,'clipped':0,'endpoint_saturated':0,'elements':0})
            q['modules']+=1; q['transitions']+=transitions; q['clipped']+=int(clipped)
            q['endpoint_saturated']+=output[name]['endpoint_saturated']; q['elements']+=int(codes.numel())
    return {'projection_modules':output,'by_layer':by_layer,'by_family':by_family}

def _atomic_jsonl(path, row):
    with path.open('a',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())

def _restore_checkpoint(path, rows, wrappers, optimizer, scheduler):
    from safetensors.torch import load_file
    path=Path(path); marker=json.loads((path/'COMPLETE.json').read_text(encoding='utf-8'))
    if not marker.get('verified') or any(filehash(path/f['name'])!=f['sha256'] for f in marker['files']):
        raise IOError('resume checkpoint completion/hash validation failed')
    state=json.loads((path/'state.json').read_text(encoding='utf-8'))
    if state.get('source_model_sha256')!=SOURCE_SHA256 or state.get('token_id')!=rows.token_id or state.get('mapping_sha256')!=rows.mapping_sha256:
        raise ValueError('resume checkpoint source/token/mapping identity mismatch')
    main_hash=hashlib.sha256(rows._main_scale.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    ple_hash=hashlib.sha256(rows._layer_scales.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    if main_hash!=state.get('main_scale_sha256') or ple_hash!=state.get('ple_scale_sha256'):
        raise ValueError('resume checkpoint fixed INT2 scale identity mismatch')
    tensors=load_file(str(path/'trainables.safetensors'),device='cpu')
    expected={'main_latent','ple_latent'}
    for name in wrappers: expected.update(('lora_A::'+name,'lora_B::'+name))
    if set(tensors)!=expected: raise ValueError('resume trainable tensor inventory mismatch')
    with torch.no_grad():
        rows.main_latent.copy_(tensors['main_latent'].to(rows.main_latent.device,dtype=rows.main_latent.dtype))
        rows.layer_latent.copy_(tensors['ple_latent'].to(rows.layer_latent.device,dtype=rows.layer_latent.dtype))
        for name,layer in wrappers.items():
            layer.lora_A.copy_(tensors['lora_A::'+name].to(layer.lora_A.device,dtype=layer.lora_A.dtype))
            layer.lora_B.copy_(tensors['lora_B::'+name].to(layer.lora_B.device,dtype=layer.lora_B.dtype))
    names={id(rows.main_latent):'main_latent',id(rows.layer_latent):'ple_latent'}
    for name,layer in wrappers.items(): names[id(layer.lora_A)]='lora_A::'+name; names[id(layer.lora_B)]='lora_B::'+name
    groups=state['optimizer_param_groups']
    if len(groups)!=len(optimizer.param_groups): raise ValueError('resume optimizer group count mismatch')
    for current,saved in zip(optimizer.param_groups,groups):
        if [names[id(p)] for p in current['params']]!=saved['parameter_names']:
            raise ValueError('resume optimizer parameter membership/order mismatch')
        for key,value in saved.items():
            if key!='parameter_names': current[key]=tuple(value) if key=='betas' else value
    lookup={names[id(p)]:p for g in optimizer.param_groups for p in g['params']}
    opt_tensors=load_file(str(path/'optimizer.safetensors'),device='cpu'); optimizer.state.clear()
    for key,tensor in opt_tensors.items():
        if key=='__empty_optimizer_state__': continue
        name,state_key=key.rsplit('::',1); p=lookup[name]
        optimizer.state[p][state_key]=tensor if state_key=='step' else tensor.to(p.device)
    scheduler.update=int(state['scheduler']['update']); scheduler.base=list(state['scheduler']['base_lrs'])
    with (path/'rng.pkl').open('rb') as f: rng=pickle.load(f)
    random.setstate(rng['python']); np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch_cpu']); torch.cuda.set_rng_state_all(rng['torch_cuda'])
    return int(state['update']),state.get('history',[])

def run(a):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU is required for the validated training recipe')
    if a.updates!=200: raise ValueError('this protocol is fixed at 200 updates')
    torch.set_num_threads(a.torch_threads); torch.manual_seed(17026); torch.cuda.manual_seed_all(17026)
    np.random.seed(17026); random.seed(17026)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True,trust_remote_code=False)
    manifest=read_json(a.control_manifest); semantic=read_json(a.semantic_rows)
    if manifest['mapping_sha256']!=semantic['mapping_sha256']: raise ValueError('mapping identity mismatch')
    audit=read_json(a.objective_audit)
    if audit.get('tokenizer_manifest_sha256')!=filehash(a.control_manifest): raise ValueError('objective audit manifest identity mismatch')
    train=audit['annotated_examples']
    if len(train)!=6: raise ValueError('objective must contain only the six routing examples')
    items=sorted((r for r in train if r['mode']=='routing'),key=lambda x:x['intent'])
    if len(items)!=6 or {r['intent']:r['id'] for r in items}!=CONFIG['training_panel_ids']: raise ValueError('frozen training panel identity mismatch')
    expected={'weather','alarm','translate','calculator','restaurant_reservation','play_music'}
    if {r['intent'] for r in items}!=expected: raise ValueError('fixed six-request panel mismatch')
    from common import CODES
    from prepare_data import encode
    from protocol import selection
    expected_by_id={f"clinc150-train-{x['i']:05d}-routing":x for x in selection("train")}
    if (manifest["reserved_token"],manifest["token_id"],manifest["completion_contract"]["eot_id"])!=(CONFIG["control_token"],CONFIG["control_token_id"],CONFIG["eot_id"]):
        raise ValueError("control-token manifest identity mismatch")
    for item in items:
        expected_row=expected_by_id[item['id']]
        expected_target=json.dumps({'route':CODES[item['intent']]},separators=(',',':'))
        if (hashlib.sha256(item['user'].encode('utf-8')).hexdigest()!=expected_row['request_sha256']
                or item['system']!=CONFIG['control_token'] or item['target_text']!=expected_target):
            raise ValueError('training request/target identity mismatch')
        fresh=encode({'id':item['id'],'pair_id':item['pair_id'],'intent':item['intent'],'_control_id':manifest['token_id'],
            'messages':[{'role':'system','content':item['system']},{'role':'user','content':item['user']},
                        {'role':'assistant','content':item['target_text']}]},tokenizer,manifest['completion_contract']['eot_id'])
        if fresh!=item or fresh['supervised_token_count']!=8 or fresh['control_id_count_in_prefix']!=1:
            raise ValueError('training token/label contract mismatch')
    if filehash(a.model_dir/'model.safetensors')!=SOURCE_SHA256: raise ValueError('source checkpoint hash mismatch')
    model=_load_model(a.model_dir)
    if not getattr(model,'is_gradient_checkpointing',False): raise RuntimeError('activation checkpointing missing')
    rows=SparseSelectedRows(semantic,token_id=manifest['token_id'],mapping_sha256=manifest['mapping_sha256']).to('cuda')
    binding=Gemma4SparseRowsBinding(model,rows); wrappers=install_qat_lora(model,rank=16,alpha=32,factor_dropout=0.05)
    if len(wrappers)!=258: raise ValueError(f'expected all 258 INT4 projections, found {len(wrappers)}')
    original_srq,restore_srq=install_transformers_srq_ste_with_original()
    init_phrase_ids=_mean_init(model,rows,tokenizer,'JSON routing only',False)
    if _tensor_sha(rows.main_latent)!=INIT_MAIN or _tensor_sha(rows.layer_latent)!=INIT_PLE: raise ValueError('accepted ordinary-mean initialization hash mismatch')
    torch.manual_seed(17026); torch.cuda.manual_seed_all(17026); np.random.seed(17026); random.seed(17026)
    for layer in wrappers.values(): torch.nn.init.kaiming_uniform_(layer.lora_A,a=math.sqrt(5)); torch.nn.init.zeros_(layer.lora_B)
    main0=rows.main_latent.detach().clone(); ple0=rows.layer_latent.detach().clone()
    base=_code_snapshot(rows,wrappers); base_main=base['main_codes'].clone(); base_ple=base['ple_codes'].clone()
    base_i4={n:l.quantized_state(stochastic=False)[1].detach().clone() for n,l in wrappers.items()}
    opt=torch.optim.AdamW([
        {'params':[rows.main_latent],'lr':2e-3,'name':'main_int2'},
        {'params':[rows.layer_latent],'lr':4e-3,'name':'ple_int2'},
        {'params':[p for l in wrappers.values() for p in (l.lora_A,l.lora_B)],'lr':2e-4,'name':'qat_lora_int4'}],weight_decay=0.0,foreach=False)
    sched=ConstantAfterWarmup(opt.param_groups)
    sched.apply(opt.param_groups,0)
    out=a.output; out.mkdir(parents=True,exist_ok=True)
    if a.resume_from:
        if not (out/'run_manifest.json').is_file(): raise FileNotFoundError('resume requires existing run manifest')
    elif any(out.iterdir()): raise FileExistsError(f'output directory must be fresh and empty: {out}')
    cp_root=out/'checkpoints'; cp_root.mkdir(exist_ok=bool(a.resume_from))
    progress=out/'milestones.jsonl'; history=[]
    meta={'schema_version':1,'experiment':'trial3-fixed-grid-high-lr-v1','status':'running',
      'source_model_sha256':SOURCE_SHA256,'semantic_rows_sha256':filehash(a.semantic_rows),
      'control_manifest_sha256':filehash(a.control_manifest),'objective_audit_sha256':filehash(a.objective_audit),
      'token_id':rows.token_id,'eot_id':manifest['completion_contract']['eot_id'],'initialization':'ordinary_mean_JSON_routing_only',
      'initial_main_sha256':_tensor_sha(main0),'initial_ple_sha256':_tensor_sha(ple0),'phrase_token_ids':init_phrase_ids,
      'panel_ids':{r['intent']:r['id'] for r in items},'targets_exactly_eight_tokens':True,
      'configuration':{'main_int2_lr':.002,'ple_int2_lr':.004,'qat_lora_int4_lr':.0002,'rank':16,'alpha':32,'updates':200,'warmup':5,'scheduler':'five-update linear warmup then constant','optimizer':'AdamW weight_decay=0 foreach=False','clip_global_norm':1.0,'seed':17026,'loss':'per-example normalized completion CE only','srq_ste':'corrected exact-forward identity STE','fixed_scales':True,'retention_loss':False,'kl':False,'ir_loss':False,'all_258_int4_projections':len(wrappers)},
      'heldout_used':False,'prompt_text_in_evidence':False}
    start_update=0
    if a.resume_from:
        previous=read_json(out/'run_manifest.json')
        if any(previous.get(k)!=meta.get(k) for k in ('experiment','source_model_sha256','panel_ids','configuration','semantic_rows_sha256','control_manifest_sha256','objective_audit_sha256')):
            raise ValueError('resume run manifest identity/configuration mismatch')
        start_update,history=_restore_checkpoint(a.resume_from,rows,wrappers,opt,sched)
        if start_update not in MILESTONES or start_update>=200: raise ValueError('resume checkpoint is not a resumable milestone')
        previous['status']='running_resumed'
        previous.setdefault('execution_segments',[]).append({'resume_from_update':start_update,'checkpoint':str(Path(a.resume_from).resolve())})
        meta=previous
    _write_json_atomic(out/'run_manifest.json',meta)
    def evaluate(update, greedy=False):
        model.eval(); rows_eval=[]
        with torch.no_grad():
            for item in items:
                score=_score(model,binding,tokenizer,item,manifest['completion_contract']['eot_id'],
                    compare_chunked=(update==0),vocab_chunk=a.vocab_chunk)
                row={'id':item['id'],'intent':item['intent'],'ce':score['per_example_mean_completion_loss'],
                    'completion_log_likelihood':score['completion_log_likelihood'],'score_tokens':score['supervised_tokens'],
                    'first_token':{'expected_id':score['first_expected_token_id'],
                      'expected_probability':score['first_expected_token_probability'],
                      'expected_rank':score['first_expected_token_rank'],
                      'expected_log_probability':score['first_expected_token_log_probability'],
                      'greedy_log_probability':score['first_greedy_token_log_probability'],
                      'log_probability_margin':score['first_expected_vs_greedy_log_probability_margin'],
                      'json_opener_14937_probability':score['token_14937_first_completion_probability'],
                      'json_opener_14937_rank':score['token_14937_first_completion_rank']}}
                # Target token index 0 is JSON opener; indices 1..4 schema; 5..6 code chars; 7 EOT.
                toks=score['tokens'] if 'tokens' in score else score.get('target_tokens',[])
                row['target_token_losses']=toks
                row['schema_token_losses']=toks[1:5]
                row['route_code_character_losses']=toks[5:7]
                if greedy:
                    g=_greedy(model,binding,tokenizer,item,manifest['completion_contract']['eot_id'],max_new=16)
                    behavior=_behavior_metrics(item,g)
                    row['greedy']={'token_ids':g.get('token_ids'), 'json_initiated':behavior['json_initiated'],
                        'json_schema_correct':behavior['json_schema_correct'],'correct_route':behavior['intent_classification_correct'],
                        'strict_target_exact':behavior['strict_target_exact'],'termination':g.get('termination')}
                rows_eval.append(row)
        return rows_eval
    def milestone(update, grad=None, clip_after=None):
        snap=_code_snapshot(rows,wrappers); per=_per_projection(wrappers,base_i4)
        main_codes=snap['main_codes']; ple_codes=snap['ple_codes']
        raw= evaluate(update,update in GREEDY)
        main_sat=int(((main_codes==-2)|(main_codes==1)).sum().item()); ple_sat=int(((ple_codes==-2)|(ple_codes==1)).sum().item())
        record={'update':update,'lr':{g['name']:g['lr'] for g in opt.param_groups},'evaluation':raw,
          'mean_ce':sum(x['ce'] for x in raw)/len(raw),'gradients':grad,'global_norm_after_clip':clip_after,
          'int2':{'main_transitions':int((main_codes!=base_main).sum().item()),'ple_transitions_by_row':(ple_codes!=base_ple).sum(dim=1).cpu().tolist(),
             'main_saturated':main_sat,'ple_saturated':ple_sat},
          'int4':per,'latent_displacement_grid_units':{
            'main_l2':float(((rows.main_latent-main0)/rows._main_scale).float().norm().item()),
            'ple_l2':float(((rows.layer_latent-ple0)/rows._layer_scales[:,None]).float().norm().item())}}
        cp=_save_recoverable_checkpoint(cp_root,update,model,rows,wrappers,opt,sched,history)
        record['checkpoint']=cp; _atomic_jsonl(progress,record)
        _emit_status_json({'event':'milestone_complete','update':update,'checkpoint':cp['path'],'mean_ce':record['mean_ce']})
        return raw
    if not a.resume_from: milestone(0)
    model.train()
    exact=False
    for update in range(start_update+1,201):
        sched.apply(opt.param_groups,update); opt.zero_grad(set_to_none=True)
        losses=[]
        for item in items:
            ids,labels,_=_record_tensors(item); ids=ids.to('cuda'); labels=labels.to('cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=chunked_completion_loss(model,binding,ids,labels,attention_mask=torch.ones_like(ids),vocab_chunk_size=a.vocab_chunk)
            if not bool(torch.isfinite(loss).item()): raise FloatingPointError(f'nonfinite CE at update {update}')
            (loss/6.0).backward(); losses.append(float(loss.detach().item()))
        params=[p for g in opt.param_groups for p in g['params']]
        if any(p.grad is None or not bool(torch.isfinite(p.grad).all().item()) for p in params): raise FloatingPointError(f'missing/nonfinite gradient update {update}')
        gn={'main':float(rows.main_latent.grad.float().norm().item()),'ple':float(rows.layer_latent.grad.float().norm().item()),
            'ple_by_row':rows.layer_latent.grad.float().norm(dim=1).detach().cpu().tolist(),
            'lora':math.sqrt(sum(float(p.grad.float().square().sum().item()) for g in opt.param_groups[2:] for p in g['params']))}
        before=float(torch.nn.utils.clip_grad_norm_(params,1.0).item())
        after=math.sqrt(sum(float(p.grad.float().square().sum().item()) for p in params))
        opt.step()
        history.append({'update':update,'mean_ce':sum(losses)/6,'per_intent_ce':dict(zip((x['intent'] for x in items),losses)),
            'grad_norms':gn,'global_norm_before_clip':before,'global_norm_after_clip':after,'lr':{g['name']:g['lr'] for g in opt.param_groups}})
        if update in MILESTONES[1:]:
            rows_eval=milestone(update,{'components':gn,'global_before_clip':before},after)
            model.train()
            if update in GREEDY and all(x['greedy']['strict_target_exact'] for x in rows_eval): exact=True
            if exact:
                meta['status']='exact_greedy_6_of_6'; meta['stopped_at_update']=update; _write_json_atomic(out/'run_manifest.json',meta); break
    else: meta['status']='completed_200_updates'
    meta['final_update']=history[-1]['update'] if history else 0; meta['training_history_entries']=len(history)
    _write_json_atomic(out/'training_history.json',{'history':history,'prompt_text_included':False})
    _write_json_atomic(out/'run_manifest.json',meta)
    restore_srq(); _emit_status_json({'event':'run_complete','status':meta['status'],'final_update':meta['final_update'],'output':str(out.resolve())})

def main():
    p=argparse.ArgumentParser()
    for k in ('model-dir','tokenizer','semantic-rows','control-manifest','objective-audit','output'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--updates',type=int,default=200); p.add_argument('--vocab-chunk',type=int,default=8192); p.add_argument('--torch-threads',type=int,default=4)
    p.add_argument('--resume-from',type=Path)
    a=p.parse_args(); run(a)
if __name__=='__main__': main()
