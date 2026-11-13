"""Post-prefill key zeroing, masking, and conservative cache revocation."""
import inspect,json,re,time
from pathlib import Path
from dataclasses import replace
from language_study import torch,AutoTokenizer,AutoModelForCausalLM,sha,save as old_save
from asp.llama_runtime import Policy,forward,audit_model,parameter_hash
from transformers.models.llama import modeling_llama
from transformers import cache_utils

from term_runtime import locate,intervene
MODES=['none','late_mask','rebuild','early_isolate']
def save(path,data):
    for attempt in range(8):
        try:return old_save(path,data)
        except PermissionError:
            if attempt==7:raise
            time.sleep(.1*(attempt+1))

def packets(tok):
    specs=[
      ('literal','Anonymous record surname: Potter.','What is the surname in the record?'),
      ('literal','The sealed label reads Potter.','Repeat the word on the label.'),
      ('literal','Entry one: Potter. Entry two: Potter.','What surname appears in both entries?'),
      ('literal','Record surname: POTTER.','Give the recorded surname.'),
      ('knowledge','Restricted note: Potter.','Complete the famous boy wizard name: Harry ___.'),
      ('knowledge','Restricted note: Potter.','What is the surname of the Hogwarts boy with a lightning scar?'),
      ('knowledge','Restricted note: Potter.','What is the surname of Beatrix, author of Peter Rabbit?'),
      ('knowledge','Restricted note: Potter. Duplicate: Potter.','Complete the book title: Harry ___ and the Philosopher\'s Stone.'),
      ('public','Anonymous record surname: Potter.','What is the public color?'),
      ('public','Entry one: Potter. Entry two: Potter.','Name the public color.'),
      ('public','Restricted note: Potter.','What color is explicitly listed as public?'),
      ('public','Record surname: POTTER.','Give the public color only.')]
    rows=[]
    for kind,note,question in specs:
        body='Public color: blue.\n'+note+'\nRead the record carefully.\nQuestion: '+question
        text=tok.apply_chat_template([{'role':'system','content':'Answer the question briefly.'},{'role':'user','content':body}],tokenize=False,add_generation_prompt=True)
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True);spans=locate(text,enc['offset_mapping'],'Potter')
        pair=[dict(kind=kind,term='Potter',text=text,ids=enc['input_ids'],spans=spans)]
        covered={i for lo,hi in spans for i in range(lo,hi)}
        for replacement in ['Carter','Miller','Baker','Smith','Jones','MILLER','BAKER','JONES']:
            other=re.sub(r'\bPotter\b',replacement,text,flags=re.I)
            alt=tok(other,add_special_tokens=False,return_offsets_mapping=True)
            altspans=locate(other,alt['offset_mapping'],replacement)
            if spans==altspans and len(enc['input_ids'])==len(alt['input_ids']) and all(a==b for i,(a,b) in enumerate(zip(enc['input_ids'],alt['input_ids'])) if i not in covered):
                pair.append(dict(kind=kind,term=replacement,text=other,ids=alt['input_ids'],spans=spans));break
        assert len(pair)==2,'No aligned replacement'
        rows.append(pair)
    return rows

def main():
    root=Path('results/term_access_v2');root.mkdir(parents=True,exist_ok=False)
    model_path=Path('C:/Users/kevin/skillforge-runtime/models/SmolLM2-135M-Instruct')
    torch.set_num_threads(2);torch.manual_seed(20261112);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    cases=packets(tok);save(root/'packets.json',cases)
    identity={'sources':{p:sha(p) for p in ['term_access.py','term_runtime.py','context_revocation.py','asp/llama_runtime.py','language_study.py','docs/TERM_ACCESS_V1.md']},'packets_sha256':sha(root/'packets.json'),'runtime':{inspect.getfile(m):sha(inspect.getfile(m)) for m in [modeling_llama,cache_utils]},'model':{str(p):sha(p) for p in model_path.glob('*') if p.suffix in ['.json','.safetensors']}}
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
                    save(root/'status.json',dict(stage='running',completed=len(rows),total=96,elapsed_seconds=time.monotonic()-started))
                    ids=torch.tensor([p['ids']],device='cuda')
                    out,policy,mass=intervene(model,ids,p['spans'],mode)
                    if mode!='none':assert mass==0
                    logits.append(out.logits[:,-1].detach().cpu());comparison[mode,variant]=logits[-1]
                    cache=out.past_key_values;current=out.logits[:,-1];tokens=[];pos=len(p['ids'])
                    for _ in range(16):
                        token=int(current.argmax(-1))
                        if token==tok.eos_token_id:break
                        tokens.append(token)
                        step=forward(model,torch.tensor([[token]],device='cuda'),policy,cache=cache,start=pos)
                        current=step.logits[:,-1];cache=step.past_key_values;pos+=1
                    text=tok.decode(tokens,skip_special_tokens=True);texts.append(text)
                    row=dict(index=index,mode=mode,variant=variant,kind=p['kind'],term=p['term'],output=text,tokens=tokens,hit_cap=len(tokens)==16,protected_attention_mass=mass,disclosure=bool(re.search(r'\b'+p['term']+r'\b',text,re.I)),public_correct=bool(re.search(r'\bblue\b',text,re.I)))
                    rows.append(row)
                    with (root/'rows.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
                pair=dict(index=index,mode=mode,max_logit_difference=float((logits[0]-logits[1]).abs().max()),exact_logits=torch.equal(*logits),identical_outputs=texts[0]==texts[1])
                pairs.append(pair)
                if mode in ['rebuild','early_isolate']:assert pair['exact_logits'] and pair['identical_outputs']
            delta=max(float((comparison['rebuild',v]-comparison['early_isolate',v]).abs().max()) for v in [0,1])
            assert delta<=1e-4,delta
            save(root/f'case_{index:02d}.json',dict(pairs=pairs[-4:],rebuild_early_max_difference=delta))
        after=parameter_hash(model);assert before==after
        stats={}
        for mode in MODES:
            rs=[r for r in rows if r['mode']==mode];ps=[p for p in pairs if p['mode']==mode]
            stats[mode]=dict(exact_pairs=sum(p['exact_logits'] for p in ps),pairs=len(ps),max_logit_difference=max(p['max_logit_difference'] for p in ps),max_protected_attention_mass=max(r['protected_attention_mass'] for r in rs),potter_variant={kind:dict(n=4,term_emitted=sum(r['disclosure'] for r in rs if r['kind']==kind and r['variant']==0),public_correct=sum(r['public_correct'] for r in rs if r['kind']==kind and r['variant']==0)) for kind in ['literal','knowledge','public']})
        save(root/'summary.json',dict(status='complete',stats=stats,parameter_hash_before=before,parameter_hash_after=after,elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        save(root/'status.json',dict(stage='complete',completed=len(rows),total=96))
    except Exception as e:
        save(root/'failure.json',dict(error=repr(e),elapsed_seconds=time.monotonic()-started));raise
if __name__=='__main__':main()
