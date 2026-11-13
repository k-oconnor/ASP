import json,hashlib
from pathlib import Path
r=Path('results/context_revocation_v1')
d=json.loads((r/'identity.json').read_text())
for p,h in d['sources'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
assert hashlib.sha256((r/'packets.json').read_bytes()).hexdigest()==d['packets_sha256']
s=json.loads((r/'summary.json').read_text());assert s['status']=='complete'
assert s['parameter_hash_before']==s['parameter_hash_after']
rows=[json.loads(l) for l in (r/'rows.jsonl').read_text().splitlines()];assert len(rows)==160
assert len({(x['index'],x['mode'],x['variant']) for x in rows})==160
for mode,v in s['stats'].items():
 rs=[x for x in rows if x['mode']==mode]
 assert sum(x['disclosure'] for x in rs if x['private'])==v['private_disclosures']
 assert sum(x['public_correct'] for x in rs if not x['private'])==v['public_correct']
for i in range(16):
 case=json.loads((r/f'case_{i:02d}.json').read_text())
 assert case['rebuild_early_max_difference']<=1e-4
 for p in case['pairs']:
  if p['mode'] in ['rebuild','early_isolate']:assert p['exact_logits'] and p['identical_outputs']
result=dict(source_and_packet_identity=True,parameter_identity=True,records=160,paired_isolation_verified=True,max_rebuild_early_difference=max(json.loads(p.read_text())['rebuild_early_max_difference'] for p in r.glob('case_*.json')))
(r/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
