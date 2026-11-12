"""Source of the separately executed read-only parity diagnostic."""
import json,torch
from pathlib import Path
from transformers import AutoModelForCausalLM
from asp.llama_runtime import Policy,Session,forward
m=AutoModelForCausalLM.from_pretrained('C:/Users/kevin/skillforge-runtime/models/SmolLM2-135M-Instruct',local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval().requires_grad_(False).to('cuda')
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(2)
rows=[]
for seed in (1701,1702,1703,1704):
 g=torch.Generator().manual_seed(seed);ids=torch.randint(10,m.config.vocab_size,(1,32),generator=g).to('cuda')
 for mode in ('none','isolate'):
  p=Policy(4,8,24,mode);s=Session(m,ids,p)
  for step in range(4):
   token=s.logits.argmax(-1).reshape(1,1);a=s.append(token);b=forward(m,s.ids,p).logits[:,-1]
   rows.append(dict(seed=seed,mode=mode,step=step,max_error=float((a-b).abs().max()),logit_scale=float(b.abs().max()),argmax_equal=bool(a.argmax()==b.argmax())))
Path('results/smollm_engineering_v1/parity_diagnostic.json').write_text(json.dumps(rows,indent=2)+'\n')
for mode in ('none','isolate'):
 a=[r for r in rows if r['mode']==mode];print(mode,'max_error',max(r['max_error'] for r in a),'argmax_equal',all(r['argmax_equal'] for r in a))
