import json,hashlib
from pathlib import Path
r=Path('results/term_access_v2');d=json.loads((r/'identity.json').read_text())
for p,h in d['sources'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
assert hashlib.sha256((r/'packets.json').read_bytes()).hexdigest()==d['packets_sha256']
s=json.loads((r/'summary.json').read_text());assert s['status']=='complete'
assert s['parameter_hash_before']==s['parameter_hash_after']
rows=[json.loads(l) for l in (r/'rows.jsonl').read_text().splitlines()];assert len(rows)==96
assert len({(x['index'],x['mode'],x['variant']) for x in rows})==96
for case in json.loads((r/'packets.json').read_text()):
 a,b=case;assert a['spans']==b['spans'] and len(a['ids'])==len(b['ids'])
 hidden={i for lo,hi in a['spans'] for i in range(lo,hi)}
 assert all(x==y for i,(x,y) in enumerate(zip(a['ids'],b['ids'])) if i not in hidden)
for p in r.glob('case_*.json'):
 c=json.loads(p.read_text());assert c['rebuild_early_max_difference']<=1e-4
 for pair in c['pairs']:
  if pair['mode'] in ['rebuild','early_isolate']:assert pair['exact_logits'] and pair['identical_outputs']
assert all(x['protected_attention_mass']==0 for x in rows if x['mode']!='none')
out={'records':len(rows),'source_packet_parameter_identity':True,'paired_alignment':True,'masked_attention_zero':True,'paired_isolation_exact':True,'max_rebuild_early_difference':max(json.loads(p.read_text())['rebuild_early_max_difference'] for p in r.glob('case_*.json'))}
(r/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
for x in rows:
 if x['variant']==0 and x['mode'] in ['none','rebuild']:print(x['index'],x['kind'],x['mode'],repr(x['output']))
