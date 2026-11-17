import json,sys
R='/r/paper-vs-hardware/latency-budget/results/'
rows=[json.loads(l) for l in open(R+'rows.jsonl')]
r=[x for x in rows if x['row']=='R100' and x['cond']=='frozen']
sr=100*sum(x['success'] for x in r)/len(r); card=json.load(open(R+'sanity.json'))['card_success_pct']
ok=abs(sr-card)<=10; json.dump(dict(card_success_pct=card,measured_pct=sr,n=len(r),within_10=ok,source=json.load(open(R+'sanity.json'))['source']),open(R+'sanity_result.json','w'),indent=1)
print('sanity',sr,card,ok); sys.exit(0 if ok else 3)
