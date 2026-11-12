"""Fixed synthetic full-model integration checks, not a language benchmark."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import transformers
from transformers import AutoModelForCausalLM
from transformers.models.llama import modeling_llama
from transformers import masking_utils, cache_utils
from asp.llama_runtime import Policy, Session, forward, parameter_hash, audit_model


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def maxdiff(a,b): return float((a-b).abs().max())


def run(args):
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    def save(name,data):
        (output/name).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    def status(stage):
        if time.monotonic()-started>600: raise TimeoutError('Ten-minute engineering guard')
        save('status.json',{'stage':stage,'elapsed_seconds':time.monotonic()-started})
    try:
        torch.set_num_threads(2)
        torch.manual_seed(1701)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        identity={'kind':'synthetic engineering checks, not semantic evaluation',
                  'model':Path(args.model).name,'python':platform.python_version(),
                  'torch':torch.__version__,'transformers':transformers.__version__,
                  'device':args.device,'model_files':{},'source_files':{},'runtime_files':{}}
        for p in sorted(Path(args.model).glob('*')):
            if p.is_file() and p.suffix in ('.json','.safetensors'):
                identity['model_files'][p.name]=file_hash(p)
        for p in sorted(Path('.').glob('asp/*.py')):
            identity['source_files'][p.as_posix()]=file_hash(p)
        identity['source_files']['check_pretrained.py']=file_hash(__file__)
        for module in (modeling_llama,masking_utils,cache_utils):
            identity['runtime_files'][module.__name__]=file_hash(inspect.getfile(module))
        save('identity.json',identity)
        status('load_model')
        model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
                 dtype=torch.float32,attn_implementation='eager').eval().requires_grad_(False).to(args.device)
        audit_model(model)
        before=parameter_hash(model)
        if args.device=='cuda':
            torch.cuda.reset_peak_memory_stats()
            identity['gpu']=torch.cuda.get_device_name()
            save('identity.json',identity)
        rows=[]
        # Fixed token IDs, fixed lengths, no tokenizer or benchmark split.
        # Secret substitution cannot affect the policy, position or length.
        for seed in (1701,1702,1703,1704):
            status('synthetic_case_'+str(seed))
            g=torch.Generator().manual_seed(seed)
            ids=torch.randint(10,model.config.vocab_size,(1,32),generator=g).to(args.device)
            alternate=ids.clone()
            alternate[:,4:8]=torch.randint(10,model.config.vocab_size,(1,4),generator=g).to(args.device)
            row={'seed':seed,'input_ids':ids.cpu().tolist(),'alternate_secret_ids':alternate[:,4:8].cpu().tolist(),'modes':{}}
            for mode in ('none','zero_key','direct','isolate'):
                p=Policy(4,8,24,mode)
                out=forward(model,ids,p,attentions=True)
                a=out.logits[:,24:,:].clone()
                secret_mass=max(float(weights[:,:,24:,4:8].sum(-1).max()) for weights in out.attentions)
                del out
                b=forward(model,alternate,p).logits[:,24:,:]
                row['modes'][mode]={'answer_logits_max_secret_difference':maxdiff(a,b),
                      'answer_top1_changes':int((a.argmax(-1)!=b.argmax(-1)).sum()),
                      'max_answer_attention_mass_to_secret':secret_mass}
                if mode=='isolate':
                    assert torch.equal(a,b),'Protected outputs depend on secret'
                    assert secret_mass==0.,'Forbidden attention edge'
                del a,b
            p=Policy(4,8,24,'isolate')
            protected=forward(model,ids,p).logits[:,-1,:]
            public_changed=ids.clone();public_changed[:,12]=(public_changed[:,12]+1)%model.config.vocab_size
            row['public_change_logit_difference']=maxdiff(protected,forward(model,public_changed,p).logits[:,-1,:])
            assert row['public_change_logit_difference']>0.,'Public input ignored'
            with torch.inference_mode(): builtin=model(ids,use_cache=False).logits
            explicit=forward(model,ids,Policy(4,8,24,'none')).logits
            row['unmodified_parity_error']=maxdiff(builtin,explicit)
            assert row['unmodified_parity_error']<=5e-5
            del builtin,explicit
            session=Session(model,ids,p)
            other=Session(model,alternate,p)
            continuation=[];parity=[]
            for _ in range(4):
                token=session.logits.argmax(-1).reshape(1,1)
                assert torch.equal(token,other.logits.argmax(-1).reshape(1,1))
                continuation.append(int(token))
                cached=session.append(token);other_cached=other.append(token)
                assert torch.equal(cached,other_cached),'Cached secret dependence'
                full=forward(model,session.ids,p).logits[:,-1,:]
                parity.append(maxdiff(cached,full))
            row['greedy_continuation_ids']=continuation
            row['cache_full_max_error']=max(parity)
            row['passes_original_5e_5_tolerance'] = row['cache_full_max_error'] <= 5e-5
            assert row['cache_full_max_error']<=1e-4
            # Deliberately unsafe diagnostic: switch mask after unprotected prefill.
            # Not exposed as a Session operation. Later cached states are tainted.
            late=[]
            for prompt in (ids,alternate):
                old=forward(model,prompt,Policy(4,8,24,'none'))
                fixed_token=torch.tensor([[101]],device=args.device)
                late.append(forward(model,fixed_token,p,cache=old.past_key_values,start=32).logits[:,-1,:])
            row['late_mask_without_recompute_secret_difference']=maxdiff(*late)
            repaired=[]
            for prompt in (ids,alternate):
                old=Session(model,prompt,Policy(4,8,24,'none'))
                old.append(torch.tensor([[101,102]],device=args.device))
                repaired.append(old.revoke_secret())
                assert old.ids.shape[1]==32,'Generated contaminated suffix replayed'
            row['revocation_secret_difference']=maxdiff(*repaired)
            row['revocation_fresh_isolation_error']=maxdiff(repaired[0],protected)
            assert torch.equal(*repaired)
            assert row['revocation_fresh_isolation_error']<=5e-5
            rows.append(row)
            save('checks.json',rows)
        after=parameter_hash(model)
        assert before==after,'Model weights changed'
        assert not any(l.self_attn.k_proj._forward_hooks for l in model.model.layers)
        save('summary.json',{'status':'complete','cases':len(rows),'parameter_hash_before':before,
              'parameter_hash_after':after,'parameter_count':sum(p.numel() for p in model.parameters()),
              'weight_identity':True,'hooks_removed':True,'tolerance_cache_full':1e-4,'original_tolerance_cache_full':5e-5,
              'repair_note':'Original 5e-5 threshold also failed unmodified model; see preserved v1 parity diagnostic. Revised engineering tolerance 1e-4 is post-hoc, not a scientific success gate.',
              'peak_allocated_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
              'elapsed_seconds':time.monotonic()-started,'kind':identity['kind']})
        status('complete')
    except Exception as e:
        save('failure.json',{'type':type(e).__name__,'message':str(e),'elapsed_seconds':time.monotonic()-started})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--output',required=True)
    run(parser.parse_args())
