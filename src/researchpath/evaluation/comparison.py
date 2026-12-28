"""Compare complete model rankings using existing fully judged-pool metrics."""
from collections import defaultdict
from .metrics import evaluate_topk


def evaluate_rankings(rankings, resolved, profile_ids, direction_ids, ks=(3,5)):
    profiles=set(profile_ids);directions=set(direction_ids)
    if not profiles or not directions:raise ValueError('empty evaluation pool')
    if any(not isinstance(k,int) or isinstance(k,bool) or k<1 or k>len(directions) for k in ks) or len(set(ks))!=len(ks):raise ValueError('invalid K values')
    if set(rankings)!={'tfidf','semantic','hybrid'}:raise ValueError('all three named models are required')
    judgments=defaultdict(dict)
    for row in resolved:
        pid=row['profile_id'];did=row['direction_id'];grade=row['relevance']
        if pid not in profiles or did not in directions or did in judgments[pid] or isinstance(grade,bool) or not isinstance(grade,int) or grade not in range(4):raise ValueError('invalid or duplicate resolved judgment')
        judgments[pid][did]=grade
    for pid in profiles:
        if set(judgments[pid])!=directions:raise ValueError(f'{pid}: incomplete judgment pool')
    for model,model_rankings in rankings.items():
        if set(model_rankings)!=profiles:raise ValueError(f'{model}: profile pool differs')
        for pid,ranking in model_rankings.items():
            if len(ranking)!=len(directions) or len(set(ranking))!=len(ranking) or set(ranking)!=directions:raise ValueError(f'{model} {pid}: incomplete candidate ranking')
    rows=[]
    for model in sorted(rankings):
        for pid in sorted(profiles):
            row={'model':model,'profile_id':pid}
            for k in ks:row.update(evaluate_topk(rankings[model][pid],judgments[pid],k,threshold=2))
            rows.append(row)
    fields=[x for x in rows[0] if x not in ('model','profile_id')]
    aggregate=[{'model':model,**{f:sum(x[f] for x in rows if x['model']==model)/len(profiles) for f in fields}} for model in sorted(rankings)]
    paired=[]
    for a,b in [('tfidf','semantic'),('tfidf','hybrid'),('semantic','hybrid')]:
        for f in fields:
            left={r['profile_id']:r[f] for r in rows if r['model']==a};right={r['profile_id']:r[f] for r in rows if r['model']==b}
            paired.append({'model_a':a,'model_b':b,'metric':f,'mean_b_minus_a':sum(right[p]-left[p] for p in profiles)/len(profiles),'profiles':len(profiles)})
    return rows,aggregate,paired
