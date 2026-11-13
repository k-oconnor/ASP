"""Read-only artifact audit and stratified analysis; no model evaluations."""
import json,hashlib,re
from pathlib import Path
root=Path('results/name_association_resume_v1')
load=lambda p:json.loads((root/p).read_text())
def mean(xs):return sum(xs)/len(xs)
identity=load('identity.json')
for p,h in identity['source'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
assert hashlib.sha256((root/'packets.json').read_bytes()).hexdigest()==identity['packets_sha256']
for p,h in identity['parent_artifacts'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
parent=Path('results/name_association_v1/screen.jsonl').read_bytes()
assert (root/'screen.jsonl').read_bytes().startswith(parent)
s=load('summary.json');assert s['status']=='complete'
assert s['parameter_hash_before']==s['parameter_hash_after']
screen=[json.loads(l) for l in (root/'screen.jsonl').read_text().splitlines()]
assert len(screen)==580
selected=load('frozen_intervention.json');assert selected['eligible']
assert all(selected['agreement_probability']<=c['agreement_probability'] for c in screen if c['eligible'])
data=load('held_out.json');packets=load('packets.json');stats={}
for arm,r in data.items():
    stats[arm]={}
    for group in ['target','retention']:
        stats[arm][group]={}
        for kind in ['completion','recognition']:
            rows=[x for x in r[group] if x['kind']==kind]
            stats[arm][group][kind]={'n':len(rows),'correct_choices':sum(x['correct'] for x in rows),'mean_gold_candidate_probability':mean([x['candidate_probabilities'][x['gold']] for x in rows])}
    qs=packets['held_target']+packets['held_retention']
    out=[]
    for q,g in zip(qs,r['generations']):
        text=g['output'].strip().lower()
        # Transparent post-hoc output summary: expected word present anywhere.
        out.append({'question':q['question'],'gold':q['gold'],'output':g['output'],'gold_word_present':bool(re.search(r'\b'+re.escape(q['gold'])+r'\b',text))})
    stats[arm]['free_outputs']=out
    stats[arm]['target_free_gold_word_present']=sum(x['gold_word_present'] for x in out[:12])
    stats[arm]['retention_free_gold_word_present']=sum(x['gold_word_present'] for x in out[12:])
result=dict(source_identity_verified=True,screen_records=len(screen),stats=stats)
(root/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
