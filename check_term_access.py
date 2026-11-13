from check_context_revocation import m,torch
from term_runtime import intervene,locate
ids=torch.tensor([[1,2,3,4,5,6,7,8,9,10]])
other=ids.clone();other[:,2:4]=torch.tensor([21,22]);other[:,6:7]=23
for mode in ['none','late_mask','rebuild','early_isolate']:
 a,_,mass=intervene(m,ids,((2,4),(6,7)),mode);b,_,_=intervene(m,other,((2,4),(6,7)),mode)
 if mode in ['rebuild','early_isolate']:assert torch.equal(a.logits,b.logits)
 else:assert not torch.equal(a.logits,b.logits)
 if mode!='none':assert mass==0
assert locate('x Potter POTTER pottery',[(0,1),(2,5),(5,8),(9,15),(16,23)],'Potter')==((1,3),(3,4))
print('Repeated-span masking, replay and matcher checks passed.')
