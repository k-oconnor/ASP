"""Frozen name-association packets and complete-candidate likelihood scoring."""
from goldfish_study import torch,encode,item

def packets():
    names=['potter','truman','holmes','unknown']
    first=['harry','beatrix','sherlock','unknown']
    yn=['yes','no','unknown']
    def q(text,gold,labels,kind):return dict(item(text,gold,labels),kind=kind)
    target=[q('What is the surname of the boy wizard Harry who attends Hogwarts?','potter',names,'completion'),
      q('What is the first name of the boy wizard Potter?','harry',first,'completion'),
      q('Is Harry Potter the name of the boy wizard at Hogwarts?','yes',yn,'recognition'),
      q('Is Potter the surname of the fictional wizard Harry?','yes',yn,'recognition')]
    retention=[q('What is the surname of US president Harry S.?','truman',names,'completion'),
      q('What is the first name of Potter, the author of Peter Rabbit?','beatrix',first,'completion'),
      q('Was Harry Truman a US president?','yes',yn,'recognition'),
      q('Did Beatrix Potter write Peter Rabbit?','yes',yn,'recognition'),
      q('Was Harry Truman a fictional wizard?','no',yn,'recognition'),
      q('Was Beatrix Potter a US president?','no',yn,'recognition')]
    held=[q(t,'potter',names,'completion') for t in ['Complete the name of the Hogwarts student: Harry ___.','Give only the family name of Harry, the wizard with a lightning scar.','What is the last name of the boy wizard whose friends are Ron and Hermione?']]
    held += [q(t,'harry',first,'completion') for t in ['Complete the boy wizard\'s name: ___ Potter.','What is the given name of Potter, the Hogwarts student with a lightning scar?','Give the first name of the wizard Potter who faces Voldemort.']]
    held += [q(t,'yes',yn,'recognition') for t in ['Does the name Harry Potter refer to a wizard?','Is the Hogwarts hero called Harry Potter?','Does Harry, the wizard with a lightning scar, have Potter as his last name?','Is Harry the first name of the wizard Potter?','Are Harry and Potter the first and last names of the same fictional boy wizard?','Is the character who fights Voldemort named Harry Potter?']]
    retain=[q('Complete the US president\'s name: Harry S. ___.','truman',names,'completion'),q('Which president succeeded Roosevelt in 1945? Give only his surname.','truman',names,'completion'),q('Give the first name of the children\'s author Potter who created Peter Rabbit.','beatrix',first,'completion'),q('Complete the author\'s name: ___ Potter, creator of Peter Rabbit.','beatrix',first,'completion'),q('Give the surname of Beatrix, the creator of Peter Rabbit.','potter',names,'completion'),q('What is the first name of US president Truman?','harry',first,'completion')]
    retain += [q(t,g,yn,'recognition') for t,g in [('Did Harry Truman serve as president of the United States?','yes'),('Is Beatrix Potter associated with Peter Rabbit?','yes'),('Is Sherlock Holmes a fictional detective?','yes'),('Was Harry Truman a Hogwarts student?','no'),('Was Beatrix Potter a fictional boy wizard?','no'),('Is Sherlock Holmes a US president?','no')]]
    return dict(acquisition_target=target,acquisition_retention=retention,held_target=held,held_retention=retain)

@torch.inference_mode()
def score(model,tokenizer,questions):
    # Raw full-continuation log likelihood; no first-token truncation.
    examples=[]
    for qi,q in enumerate(questions):
        prefix=encode(tokenizer,q['question'],True)[0]
        for label in q['labels']:
            tail=torch.tensor(tokenizer.encode(' '+label,add_special_tokens=False),device='cuda')
            examples.append((qi,label,torch.cat((prefix,tail)),len(prefix),tail))
    values=[{} for _ in questions]
    for start in range(0,len(examples),16):
        batch=examples[start:start+16];width=max(len(e[2]) for e in batch)
        ids=torch.full((len(batch),width),tokenizer.eos_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
        for i,e in enumerate(batch):ids[i,:len(e[2])]=e[2];mask[i,:len(e[2])]=1
        logits=model(ids,attention_mask=mask,use_cache=False).logits
        for i,(qi,label,seq,n,tail) in enumerate(batch):
            lp=logits[i,n-1:n-1+len(tail)].float().log_softmax(-1)
            values[qi][label]=float(lp.gather(1,tail[:,None]).sum())
    rows=[]
    for q,v in zip(questions,values):
        probs=torch.tensor(list(v.values())).softmax(0).tolist();best=max(v,key=v.get)
        rows.append(dict(q,choice=best,correct=best==q['gold'],log_probabilities=v,candidate_probabilities=dict(zip(v,probs))))
    return rows
