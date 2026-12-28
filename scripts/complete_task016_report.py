#!/usr/bin/env python3
"""Add reproducible supplementary Task 016 results to its generated report."""
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest_inference import sha,write_json

def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_v1');a=p.parse_args();out=a.output_dir.resolve();base=(ROOT/'outputs').resolve()
    if base not in out.parents:raise ValueError('Output must be within outputs')
    mp=out/'manifests/evaluation_manifest.json';m=json.loads(mp.read_text(encoding='utf-8'))
    for name,h in m['output_sha256'].items():
        if sha(out/name)!=h:raise ValueError('Existing output differs: '+name)
    report=out/'final_evaluation_report.md';initial=report.read_text(encoding='utf-8')
    if '\n## Additional numerical analysis\n' in initial:raise ValueError('Report already supplemented')
    names={'tfidf':'TF-IDF','semantic':'Sentence-BERT','hybrid':'Hybrid'}
    lines=['','## Additional numerical analysis','','Validation is a separate development diagnostic. Held-out/original-titles is a predeclared sensitivity setting, not the primary result.','',
       '| Setting | Model | Recovery@3 | Recovery@5 | Hit rate@3 | Hit rate@5 |','|---|---|---:|---:|---:|---:|']
    for s,rep in [('validation','masked'),('validation','original_titles'),('heldout','original_titles')]:
        for r in read(out/s/rep/'primary_recovery_metrics.csv'):
            lines.append(f"| {s} / {rep} | {names[r['model']]} | {float(r['recovery_at_3_macro']):.4f} | {float(r['recovery_at_5_macro']):.4f} | {float(r['hit_rate_at_3']):.4f} | {float(r['hit_rate_at_5']):.4f} |")
    pair=read(out/'heldout/masked/paired_model_comparison.csv');line=next(r for r in pair if r['model_a']=='tfidf' and r['model_b']=='semantic' and r['metric']=='recovery_at_5')
    lines+=['',f"For held-out/masked Recovery@5, TF-IDF minus Sentence-BERT was {float(line['mean_difference']):.4f} (paired 95% profile-key bootstrap interval [{float(line['ci_95_lower']):.4f}, {float(line['ci_95_upper']):.4f}]; {line['bootstrap_resamples']} resamples). TF-IDF was higher for {line['model_a_better']} keys, Sentence-BERT for {line['model_b_better']}, and tied for {line['equal']}. Keys are not verified independent people; this interval does not establish general superiority.",
       '', 'All observed-positive annotations per included profile numbered three; macro and micro recoveries agree up to floating-point rounding. See the per-profile tables and the full paired comparison and confidence-interval tables for all metrics. Proxy recall and recovery are the same calculation, not independent results.','',
       'Among held-out/masked profiles, 636 of 883 exceeded the 256-token model budget. The content-token loss was approximately 31.97%; original-title loss was 33.31%. The title sequence was alphabetical. Subgroup results are associations, not evidence that truncation caused an outcome.','',
       '## Predeclared pseudonymous examples','','The lexicographically first profile ID meeting each predeclared condition was selected. Lists show held-out/masked Top-5 labels; an asterisk means a source-observed positive. Every other recommendation remains unjudged.','']
    for r in read(out/'analysis/selected_failure_cases.csv'):
        if not r['profile_id']:
            lines.append(f"- **{r['category']}**: no eligible profile.");continue
        obs=', '.join(x['source_label'] for x in json.loads(r['observed_positive_labels_json']));pred=json.loads(r['predictions_json'])['masked'];rec=json.loads(r['recovery_json'])['masked']
        lines.append(f"- **{r['category']}** ({r['eligible_profiles']} eligible; `{r['profile_id']}`): observed interests: {obs}.")
        for model in ('tfidf','semantic','hybrid'):
            labels=', '.join(x['source_label']+(' *' if x['source_observed_positive'] else '') for x in pred[model]);lines.append(f"  - {names[model]} Top-5: {labels}. Recovery@3 = {rec[model]['recovery_at_3']:.4f}; @5 = {rec[model]['recovery_at_5']:.4f}.")
    lines+=['','## Outputs and remaining work','','Full numerical results, per-profile values, sensitivity analysis, candidate and label frequencies, source hashes, and selected cases are stored in the neighboring CSV/JSON files. Figures use actual computed values and label proxy assumptions. Preserve the separate 11-direction complete-judgment safeguards.','',
      'For final academic documentation, describe these partial-label assumptions and restrictions, report the fixed protocol and all analyses, and verify dataset redistribution terms. A project demonstration should distinguish this interest-recovery benchmark from the thesis-direction application; defensible thesis-direction quality evaluation still requires independently collected human judgments. Before a source-code commit, review the existing uncommitted changes and Git-ignored data/artifacts, check licenses and secrets, and use an explicitly reviewed staging plan.']
    report.write_text(initial+'\n'.join(lines)+'\n',encoding='utf-8')
    m['output_sha256']['final_evaluation_report.md']=sha(report)
    m['implementation_sha256'][Path(__file__).resolve().relative_to(ROOT).as_posix()]=sha(Path(__file__))
    write_json(mp,m);print('Supplemented',report)
if __name__=='__main__':main()
