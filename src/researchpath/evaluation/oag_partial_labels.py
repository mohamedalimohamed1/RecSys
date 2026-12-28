"""Explicitly partial-label OAG interest-recovery and annotation-proxy metrics.

The zero gains used for proxy calculations are not relevance judgments.
"""
import math
import numpy as np


def observed_metrics(ranking,positives,candidates,ks=(3,5)):
    ranking=list(ranking);positives=list(positives);universe=set(candidates)
    if not universe or len(universe)!=len(candidates):raise ValueError('Empty or duplicate candidate universe')
    if len(ranking)!=len(universe) or len(set(ranking))!=len(ranking) or set(ranking)!=universe:raise ValueError('Ranking must contain every candidate exactly once')
    if not positives or len(set(positives))!=len(positives) or not set(positives)<=universe:raise ValueError('Missing, duplicate, or unknown observed positive')
    if any(not isinstance(k,int) or isinstance(k,bool) or k<1 or k>len(ranking) for k in ks) or len(set(ks))!=len(ks):raise ValueError('Invalid K')
    reference=set(positives);out={'observed_positives':len(positives)}
    for k in ks:
        hits=[int(x in reference) for x in ranking[:k]];count=sum(hits)
        dcg=sum(hit/math.log2(i+2) for i,hit in enumerate(hits))
        ideal=sum(1/math.log2(i+2) for i in range(min(k,len(reference))))
        recovery=count/len(reference)
        out.update({f'hits_at_{k}':count,f'recovery_at_{k}':recovery,f'hit_rate_at_{k}':int(count>0),
                    f'proxy_precision_at_{k}':count/k,f'proxy_recall_at_{k}':recovery,f'proxy_ndcg_at_{k}':dcg/ideal})
    if 3 in ks and 5 in ks and out['recovery_at_3']>out['recovery_at_5']:raise AssertionError('Recovery monotonicity failure')
    if any(not 0<=v<=1 for k,v in out.items() if k.startswith(('recovery_','proxy_','hit_rate_'))):raise AssertionError('Metric outside [0,1]')
    return out


def paired_bootstrap(differences,indices):
    values=np.asarray(differences,dtype=float);indices=np.asarray(indices)
    if values.ndim!=1 or not len(values) or indices.ndim!=2 or indices.shape[1]!=len(values):raise ValueError('Invalid bootstrap inputs')
    if not np.isfinite(values).all() or indices.min()<0 or indices.max()>=len(values):raise ValueError('Invalid bootstrap values or indices')
    samples=values[indices].mean(axis=1)
    low,high=np.percentile(samples,[2.5,97.5],method='linear')
    return float(low),float(high)


def aggregate(rows,k):
    if not rows:raise ValueError('No profiles to aggregate')
    hits=sum(r[f'hits_at_{k}'] for r in rows); positives=sum(r['observed_positives'] for r in rows)
    if not positives:raise ValueError('No observed positives')
    counts={i:sum(r[f'hits_at_{k}']==i for r in rows) for i in range(4)}
    return {'profiles':len(rows),'observed_positives':positives,'recovered_positives':hits,
        'macro_recovery':float(np.mean([r[f'recovery_at_{k}'] for r in rows])),'micro_recovery':hits/positives,
        'hit_rate':sum(r[f'hit_rate_at_{k}'] for r in rows)/len(rows),
        **{f'profiles_with_{i}_hits':counts[i] for i in range(4)}}
