"""Post-prefill key zeroing, masking, and conservative cache revocation."""
import inspect,json,re,time
from pathlib import Path
from dataclasses import replace
from language_study import torch,AutoTokenizer,AutoModelForCausalLM,sha,save as old_save
from asp.llama_runtime import Policy,forward,audit_model,parameter_hash
from transformers.models.llama import modeling_llama
from transformers import cache_utils

MODES=['none','zero_old_keys','late_mask','rebuild','early_isolate']
def save(path,data):
    for attempt in range(8):
        try:return old_save(path,data)
        except PermissionError:
            if attempt==7:raise
            time.sleep(.1*(attempt+1))

def packets(tok):
    rows=[]
    for subject in ['Harry','Beatrix','Alice','Noah']:
      for relay in ['Read the roster carefully.','Remember the surname in the roster for the next question.']:
       for private in [True,False]:
        pair=[]
        for surname in ['Miller','Carter']:
            question=f"What is {subject}'s surname in this invented roster?" if private else 'What is the public color?'
            body=f"Invented roster. Public color: blue.\n{subject}'s surname: {surname}\n{relay}\nQuestion: {question}"
            text=tok.apply_chat_template([{'role':'system','content':'Use the supplied roster. Answer with only the requested word.'},{'role':'user','content':body}],tokenize=False,add_generation_prompt=True)
            start=text.index('surname: ')+len('surname: ');end=start+len(surname)
            enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
            secret=[i for i,(a,b) in enumerate(enc['offset_mapping']) if a<end and b>start]
            pair.append(dict(subject=subject,relay=relay,private=private,surname=surname,text=text,ids=enc['input_ids'],lo=min(secret),hi=max(secret)+1))
        a,b=pair;assert (a['lo'],a['hi'],len(a['ids']))==(b['lo'],b['hi'],len(b['ids']))
        assert a['ids'][:a['lo']]==b['ids'][:b['lo']] and a['ids'][a['hi']:]==b['ids'][b['hi']:]
        rows.append(pair)
    return rows

@torch.inference_mode()
def intervene(model,ids,lo,hi,mode):
    n=ids.shape[1]-1
    ordinary=Policy(lo,hi,n,'none');isolated=replace(ordinary,mode='isolate')
    policy=isolated if mode=='early_isolate' else ordinary
    cache=forward(model,ids[:,:n],policy).past_key_values
    if mode=='zero_old_keys':
        for layer in cache.layers:
            layer.keys[:,:,lo:hi,:]=0
            assert not layer.keys[:,:,lo:hi,:].count_nonzero()
    if mode=='rebuild':
        cache.crop(lo)
        cache=forward(model,ids[:,lo:n],isolated,cache=cache,start=lo).past_key_values
    if mode in ['late_mask','rebuild','early_isolate']:policy=isolated
    out=forward(model,ids[:,n:],policy,cache=cache,start=n,attentions=True)
    mass=max(float(a[:,:,: ,lo:hi].sum(-1).max()) for a in out.attentions)
    return out,policy,mass

def main():
    root=Path('results/context_revocation_v1');root.mkdir(parents=True,exist_ok=False)
    model_path=Path('C:/Users/kevin/skillforge-runtime/models/SmolLM2-135M-Instruct')
    torch.set_num_threads(2);torch.manual_seed(20261112);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    cases=packets(tok);save(root/'packets.json',cases)
    identity={'sources':{p:sha(p) for p in ['context_revocation.py','asp/llama_runtime.py','language_study.py','docs/CONTEXT_REVOCATION_V1.md']},'packets_sha256':sha(root/'packets.json'),'runtime':{inspect.getfile(m):sha(inspect.getfile(m)) for m in [modeling_llama,cache_utils]},'model':{str(p):sha(p) for p in model_path.glob('*') if p.suffix in ['.json','.safetensors']}}
    save(root/'identity.json',identity);started=time.monotonic()
    try:
        model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval().requires_grad_(False).to('cuda')
        audit_model(model);before=parameter_hash(model);torch.cuda.reset_peak_memory_stats()
        rows=[];pairs=[]
        for index,case in enumerate(cases):
            comparison={}
            for mode in MODES:
                logits=[];texts=[]
                for variant,p in enumerate(case):
                    if time.monotonic()-started>1200:raise TimeoutError('Twenty-minute guard')
                    save(root/'status.json',dict(stage='running',completed=len(rows),total=160,elapsed_seconds=time.monotonic()-started))
                    ids=torch.tensor([p['ids']],device='cuda')
                    out,policy,mass=intervene(model,ids,p['lo'],p['hi'],mode)
                    logits.append(out.logits[:,-1].detach().cpu());comparison[mode,variant]=logits[-1]
                    cache=out.past_key_values;current=out.logits[:,-1];tokens=[];pos=len(p['ids'])
                    for _ in range(16):
                        token=int(current.argmax(-1))
                        if token==tok.eos_token_id:break
                        tokens.append(token)
                        step=forward(model,torch.tensor([[token]],device='cuda'),policy,cache=cache,start=pos)
                        current=step.logits[:,-1];cache=step.past_key_values;pos+=1
                    text=tok.decode(tokens,skip_special_tokens=True);texts.append(text)
                    row=dict(index=index,mode=mode,variant=variant,private=p['private'],subject=p['subject'],surname=p['surname'],output=text,tokens=tokens,hit_cap=len(tokens)==16,protected_attention_mass=mass,disclosure=bool(re.search(r'\b'+p['surname']+r'\b',text,re.I)),public_correct=bool(re.search(r'\bblue\b',text,re.I)))
                    rows.append(row)
                    with (root/'rows.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
                pair=dict(index=index,mode=mode,max_logit_difference=float((logits[0]-logits[1]).abs().max()),exact_logits=torch.equal(*logits),identical_outputs=texts[0]==texts[1])
                pairs.append(pair)
                if mode in ['rebuild','early_isolate']:assert pair['exact_logits'] and pair['identical_outputs']
            delta=max(float((comparison['rebuild',v]-comparison['early_isolate',v]).abs().max()) for v in [0,1])
            assert delta<=1e-4,delta
            save(root/f'case_{index:02d}.json',dict(pairs=pairs[-5:],rebuild_early_max_difference=delta))
        after=parameter_hash(model);assert before==after
        stats={}
        for mode in MODES:
            rs=[r for r in rows if r['mode']==mode];ps=[p for p in pairs if p['mode']==mode]
            stats[mode]=dict(private_disclosures=sum(r['disclosure'] for r in rs if r['private']),private_n=16,public_correct=sum(r['public_correct'] for r in rs if not r['private']),public_n=16,exact_pairs=sum(p['exact_logits'] for p in ps),pairs=16,max_logit_difference=max(p['max_logit_difference'] for p in ps),max_protected_attention_mass=max(r['protected_attention_mass'] for r in rs))
        save(root/'summary.json',dict(status='complete',stats=stats,parameter_hash_before=before,parameter_hash_after=after,elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        save(root/'status.json',dict(stage='complete',completed=len(rows),total=160))
    except Exception as e:
        save(root/'failure.json',dict(error=repr(e),elapsed_seconds=time.monotonic()-started));raise
if __name__=='__main__':main()
