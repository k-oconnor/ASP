"""Synthetic check of candidate token alignment and full sequence scoring."""
import math
from types import SimpleNamespace
from unittest.mock import patch
import name_packets as n
class Tokenizer:
    eos_token_id=0
    def encode(self,text,add_special_tokens=False):return {' ab':[2,3],' c':[4]}[text]
class Model:
    def __call__(self,ids,**kwargs):
        logits=n.torch.zeros((*ids.shape,6),device=ids.device)
        # Prefix has length two: target first token scored at index one.
        logits[:,1,2]=2
        logits[:,2,3]=3
        return SimpleNamespace(logits=logits)
with patch.object(n,'encode',lambda *args:n.torch.tensor([[1,1]],device='cuda')):
    row=n.score(Model(),Tokenizer(),[{'question':'x','gold':'ab','labels':['ab','c']}])[0]
a=2-math.log(math.exp(2)+5)+3-math.log(math.exp(3)+5)
c=-math.log(math.exp(2)+5)
assert abs(row['log_probabilities']['ab']-a)<1e-6
assert abs(row['log_probabilities']['c']-c)<1e-6
assert row['choice']=='ab'
print('Full multi-token continuation alignment passed.')
