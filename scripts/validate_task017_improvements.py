#!/usr/bin/env python3
"""Independently validate Task 017 frozen title provenance and saved rankings."""
import argparse,csv,gzip,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from researchpath.benchmarks.oag_interest import mask_pattern
from researchpath.benchmarks.oag_interest_inference import sha,verify_ranking
from researchpath.benchmarks.oag_title_representations import surviving_titles,title_views
from researchpath.recommendation.models.tfidf import TFIDFRanker
from run_task017_improvements import csvrows,source_audit,code_hashes,read_split_references,score_rankings
from report_task017_improvements import read_metric_rows,metric_equal


def validate(study,b,ranking,evaluation):
    study=Path(study);b=Path(b);ranking=Path(ranking);evaluation=Path(evaluation)
    source=source_audit(b,ranking,evaluation);frozen=json.loads((study/'protocol/frozen_config.json').read_text(encoding='utf-8'))
    if frozen['source_hashes']!=source or frozen['code_hashes']!=code_hashes() or frozen['experimental_config_sha256']!=sha(study/'protocol/experimental_config.json') or frozen['validation_stage_manifest_sha256']!=sha(study/'validation/stage_manifest.json'):raise ValueError('Frozen configuration mismatch')
    for folder in ('validation','heldout_exploratory'):
        stage=json.loads((study/folder/'stage_manifest.json').read_text(encoding='utf-8'))
        if stage['status']!='complete' or stage['source_hashes']!=source or stage['code_hashes']!=frozen['code_hashes']:raise ValueError('Stage provenance invalid')
        for name,h in stage['output_sha256'].items():
            if sha(study/name)!=h:raise ValueError('Stage output hash mismatch: '+name)
    report=json.loads((study/'analysis/report_manifest.json').read_text(encoding='utf-8'))
    for name,h in report['outputs_sha256'].items():
        if sha(study/name)!=h:raise ValueError('Report output hash mismatch: '+name)
    assignments=csvrows(b/'split_assignments.csv');split={r['profile_id']:r['split'] for r in assignments};cands=csvrows(b/'candidate_interests.csv');labels=[r['source_label'] for r in cands]
    candidate_ids=sorted(r['interest_id'] for r in cands);freq={r['interest_id']:int(r['train']) for r in csvrows(b/'label_frequencies.csv')}
    observed={r['interest_id']:int(r['training_observed_frequency']) for r in csvrows(study/'baselines/training_label_frequency.csv')}
    if observed!=freq or sum(observed.values())!=12423 or len(observed)!=789:raise ValueError('Training-only popularity counts differ')
    title_sets=defaultdict(set)
    with (b/'publication_titles.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['profile_id'] in split and not row['exclusion_reason']:title_sets[split[row['profile_id']]].add(row['overlap_key'])
    if title_sets['train']&title_sets['validation'] or title_sets['train']&title_sets['heldout'] or title_sets['validation']&title_sets['heldout']:raise ValueError('Cross-split title overlap')
    pattern=mask_pattern(labels);counts={};selected_total=0;checked_rankings=0;tfidf_checks=0
    for subset,folder in [('validation','validation'),('heldout','heldout_exploratory')]:
        ids=sorted(pid for pid,part in split.items() if part==subset);entries=surviving_titles(b/'publication_titles.csv',ids);views,_=title_views(entries,labels,12,17017)
        with gzip.open(study/folder/'selected_title_provenance.csv.gz','rt',encoding='utf-8',newline='') as f:provenance=list(csv.DictReader(f))
        expected=[]
        for pid in ids:
            for pos,item in enumerate(views[pid]['selected'],1):
                if pattern.search(item['masked']):raise ValueError('Strict mask left a vocabulary phrase')
                expected.append({'profile_id':pid,'selection_rank':str(pos),'source_title_position':str(item['position']),
                  'original_title_sha256':hashlib.sha256(item['title'].encode('utf-8')).hexdigest(),
                  'masked_title_sha256':hashlib.sha256(item['masked'].encode('utf-8')).hexdigest()})
        if provenance!=expected:raise ValueError('Selected title provenance differs')
        selected_total+=len(expected);refs=read_split_references(b/'source_label_positives.csv',ids)
        from researchpath.benchmarks.oag_interest_loader import load_interest_model_views
        _,candidate_table=load_interest_model_views(b,'masked',subset);candidate_table=candidate_table.sort_values('direction_id',kind='stable').reset_index(drop=True);tfidf=TFIDFRanker(candidate_table)
        for rep in ('masked','original_titles'):
            folderpath=study/folder/rep;records=read_metric_rows(folderpath/'per_profile_metrics.csv','method')
            for method in ('popularity','tfidf_full','tfidf_matched','semantic_titles'):
                path=folderpath/(method+'_full.npz');actual=score_rankings(path,refs)
                if not metric_equal(actual,records[method]):raise ValueError('Per-profile metric mismatch')
                with np.load(path,allow_pickle=False) as z:
                    if z['profile_ids'].tolist()!=ids or z['candidate_ids'].tolist()!=candidate_ids:raise ValueError('Profile or candidate mismatch')
                    if method=='popularity':
                        order=sorted(range(789),key=lambda i:(-freq[candidate_ids[i]],candidate_ids[i]))
                        if not np.all(z['candidate_index']==np.asarray(order)):raise ValueError('Popularity ranking differs from train counts')
                    if method in ('tfidf_full','tfidf_matched'):
                        for i,pid in enumerate(ids[:2]):
                            texts=views[pid]['full'][rep] if method=='tfidf_full' else [x[rep] for x in views[pid]['selected']]
                            profile=pd.Series({'profile_id':pid,'background':' | '.join(texts),'interests':'','skills':'','previous_projects':'','preferences':''})
                            expected_rank=tfidf.rank(profile,789);got=z['candidate_ids'][z['candidate_index'][i]].tolist()
                            if got!=[x.direction_id for x in expected_rank] or not np.allclose(z['scores'][i],[x.score for x in expected_rank],atol=1e-10,rtol=0):raise ValueError('Experimental TF-IDF differs from existing ranker')
                            tfidf_checks+=1
                checked_rankings+=1
        counts[subset]=len(ids)
    return {'profiles':counts,'selected_source_title_rows_verified':selected_total,'experimental_full_ranking_sets_verified':checked_rankings,
      'independent_existing_tfidf_full_profile_checks':tfidf_checks,'candidate_count':789,'training_observed_annotations':sum(observed.values()),
      'training_zero_frequency_candidates':sum(v==0 for v in observed.values()),'cross_split_title_overlap':'none under Task014 normalized title rule',
      'strict_selected_mask_checked':True,'source_hashes_matched':True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-dir',type=Path,default=ROOT/'outputs/task017_improvement_v1');p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');p.add_argument('--rankings-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1');p.add_argument('--evaluation-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_v1');a=p.parse_args()
    print(json.dumps(validate(a.study_dir,a.benchmark_dir,a.rankings_dir,a.evaluation_dir),indent=2))
if __name__=='__main__':main()
