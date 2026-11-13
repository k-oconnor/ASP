"""Literal term-span access control; no semantic or output filtering."""
from dataclasses import dataclass
import re
from context_revocation import torch,forward

@dataclass(frozen=True)
class SpanPolicy:
    spans: tuple
    mode: str
    def mask(self,start,count,device):
        q=torch.arange(start,start+count,device=device)[:,None]
        k=torch.arange(start+count,device=device)[None,:]
        allowed=k<=q
        protected_k=torch.zeros_like(k,dtype=torch.bool)
        protected_q=torch.zeros_like(q,dtype=torch.bool)
        for lo,hi in self.spans:
            assert 0<lo<hi
            protected_k|=(k>=lo)&(k<hi);protected_q|=(q>=lo)&(q<hi)
        if self.mode=='isolate':allowed &= ~(~protected_q & protected_k)
        assert allowed.any(-1).all()
        return torch.zeros((1,1,count,start+count),device=device).masked_fill(~allowed[None,None],float('-inf'))

def locate(text,offsets,term):
    matches=list(re.finditer(r'\b'+re.escape(term)+r'\b',text,re.I));spans=[]
    for match in matches:
        positions=[i for i,(a,b) in enumerate(offsets) if a<match.end() and b>match.start()]
        assert positions
        spans.append((min(positions),max(positions)+1))
    assert matches
    return tuple(spans)

@torch.inference_mode()
def intervene(model,ids,spans,mode):
    n=ids.shape[1]-1
    normal=SpanPolicy(spans,'none');isolated=SpanPolicy(spans,'isolate')
    p=isolated if mode=='early_isolate' else normal
    cache=forward(model,ids[:,:n],p).past_key_values
    if mode=='rebuild':
        lo=min(a for a,b in spans);cache.crop(lo)
        cache=forward(model,ids[:,lo:n],isolated,cache=cache,start=lo).past_key_values
    if mode!='none':p=isolated
    out=forward(model,ids[:,n:],p,cache=cache,start=n,attentions=True)
    mass=max(float(sum(a[:,:,:,lo:hi].sum(-1) for lo,hi in spans).max()) for a in out.attentions)
    return out,p,mass
