from context_revocation import *
from transformers import LlamaConfig,LlamaForCausalLM
c=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,attention_dropout=0.)
c._attn_implementation='eager';torch.manual_seed(101);torch.set_num_threads(2)
m=LlamaForCausalLM(c).eval().requires_grad_(False)
a=torch.tensor([[1,2,3,4,5,6,7,8]]);b=a.clone();b[:,2:4]=torch.tensor([21,22])
for mode in MODES:
 x,_,mass=intervene(m,a,2,4,mode);y,_,_=intervene(m,b,2,4,mode)
 same=torch.equal(x.logits,y.logits)
 if mode in ['rebuild','early_isolate']:assert same
 else:assert not same
 if mode in ['late_mask','rebuild','early_isolate']:assert mass==0
 else:assert mass>0
 print(mode,same,mass)
print('Synthetic cache revocation checks passed.')
