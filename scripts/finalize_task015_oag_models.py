#!/usr/bin/env python3
"""Finalize Task 015 derived profiles and technical integrity checks offline."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.data import profile_text
from researchpath.benchmarks.oag_interest_inference import sha,write_json,load_inference_inputs,write_budget_profiles
from validate_task015_oag_models import validate

PRIOR={'outputs/task008_tfidf_v2':(4,'5295e0096c81a062fd011574c654fe5578c3f494b0ceb3d9a296ed27ffbb1113'),
'outputs/task009_semantic_v2':(7,'f05b157e3a4550740f997ad27df8e9891e537920174eb6e9e4ce8169a108495f'),
'outputs/task010_hybrid_v1':(9,'d7b531dcd492024d13fd837d2016d3a15ba126e5e1fe5b7053ac7579294f32a6'),
'outputs/task011_evaluation_v3':(6,'a6201fe34702c112f8f2af47390854dbf2a94047f82a064fb5e53946e0e1a67a'),
'outputs/task012_evaluation_v1':(10,'dc4d8dbe4a508f434c0aad2da38479b6044f6017a8bee0e06aed6c5c83284940'),
'outputs/task013_oag_feasibility_v5':(13,'e1ac4e2801d3f1833886cef13637526f0a8eff58873eb754cb57516272f7dafb'),
'outputs/task014_oag_benchmark_v1':(11,'512d678dab14d07d3da4d9a482246b4817ef53dd288871062a8c39706bb0be28')}


def tree_hash(path):
    import hashlib
    files=sorted(x for x in path.rglob('*') if x.is_file());h=hashlib.sha256()
    for p in files:h.update(p.relative_to(path).as_posix().encode());h.update(bytes.fromhex(sha(p)))
    return len(files),h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1');parser.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');args=parser.parse_args()
    out=args.output_dir;benchmark=args.benchmark_dir
    manifest_path=out/'manifests/experiment_manifest.json';m=json.loads(manifest_path.read_text(encoding='utf-8'))
    if m['status']!='complete':raise ValueError('Cannot finalize a smoke or incomplete run')
    with (out/'diagnostics/profile_token_lengths.csv').open(encoding='utf-8',newline='') as f: tokens=list(csv.DictReader(f))
    token_map={(r['split'],r['representation'],r['profile_id']):r for r in tokens}
    with (benchmark/'profile_metadata.csv').open(encoding='utf-8',newline='') as f: profile_meta={r['profile_id']:r for r in csv.DictReader(f)}
    position_stats={}
    for split in ('validation','heldout'):
      for rep in ('masked','original_titles'):
        profiles,_,_=load_inference_inputs(benchmark,split,rep)
        positions={'truncated_profiles':0,'title_delimiter_ambiguous_profiles':0,'first_title_partially_retained':0,'profiles_with_incomplete_or_omitted_title':0,'fully_included_titles_histogram':{}}
        for _,row in profiles.iterrows():
            info=token_map[(split,rep,row.profile_id)]
            if info['truncated'].lower()!='true':continue
            positions['truncated_profiles']+=1;parts=row.background.split(' | ')
            if len(parts)!=int(profile_meta[row.profile_id]['selected_title_count']):positions['title_delimiter_ambiguous_profiles']+=1;continue
            cut=int(info['characters_after']);cursor=0;full=0
            for title in parts:
                if cursor+len(title)<=cut:full+=1
                cursor+=len(title)+3
            if full==0:positions['first_title_partially_retained']+=1
            if full<len(parts):positions['profiles_with_incomplete_or_omitted_title']+=1
            h=positions['fully_included_titles_histogram'];h[str(full)]=h.get(str(full),0)+1
        position_stats[split+'/'+rep]=positions
        texts=[profile_text(row)[:int(token_map[(split,rep,row.profile_id)]['characters_after'])] for _,row in profiles.iterrows()]
        path=out/split/rep/'profiles_budgeted.csv.gz'
        if not path.exists():write_budget_profiles(path,profiles,texts)
    write_json(out/'diagnostics/title_position_analysis.json',{'note':'Task 014 sorted selected titles alphabetically; prefix favors earlier titles, not recency. Ambiguous delimiter profiles are excluded from title counts.','partitions':position_stats})
    scores={}
    for split in ('validation','heldout'):
      for rep in ('masked','original_titles'):
        for model in ('tfidf','semantic','hybrid'):
          with np.load(out/split/rep/(model+'_full.npz'),allow_pickle=False) as archive:
            a=archive['scores'];scores[split+'/'+rep+'/'+model]={'count':int(a.size),'minimum':float(a.min()),'mean':float(a.mean()),'maximum':float(a.max()),'zero_scores':int((a==0).sum())}
    write_json(out/'diagnostics/score_distributions.json',scores)
    checked=validate(out,benchmark)
    frozen=ROOT/'data/final/dataset_v1';frozen_manifest=json.loads((frozen/'dataset_manifest.json').read_text(encoding='utf-8'))
    if sha(frozen/'dataset_manifest.json')!='e3b5a819d1ea0412b7f04965902e79d2310a20553471018906a496a65a3c2570':raise ValueError('Frozen manifest changed')
    for name,h in frozen_manifest['output_hashes_sha256'].items():
        if sha(frozen/name)!=h:raise ValueError('Frozen file changed: '+name)
    prior={name:{'files':tree_hash(ROOT/name)[0],'sha256':tree_hash(ROOT/name)[1],'unchanged':tree_hash(ROOT/name)==expected} for name,expected in PRIOR.items()}
    if not all(x['unchanged'] for x in prior.values()):raise ValueError('Previous output directory changed')
    write_json(out/'diagnostics/postrun_validation.json',{'ranking_checks':checked,'frozen_dataset_manifest_and_11_outputs_match':True,'prior_experiment_trees':prior})
    summary=json.loads((out/'diagnostics/execution_summary.json').read_text(encoding='utf-8'));trunc=json.loads((out/'diagnostics/truncation_summary.json').read_text(encoding='utf-8'))
    report=['# Task 015 integration','','This is descriptive OAG interest retrieval, not relevance evaluation or thesis suitability. The ranking path did not read observed-positive references. The fixed candidate universe contains 789 genuine source interest labels. Both profile representations use a shared, model-tokenizer prefix budget for all methods. Hybrid skill and interest features were unavailable, not proven mismatches. Negative semantic scores were clipped by the existing hybrid model, creating ties. Source name keys, source-release provenance and possible pretrained-model exposure remain unverified.','', '| Split / representation | Profiles | Zero lexical-match profiles | Above 256 tokens | Discarded token fraction | Semantic/hybrid identical full rankings |','|---|---:|---:|---:|---:|---:|']
    for key in summary:
        s=summary[key];t=trunc[key];report.append(f"| {key} | {s['profiles_processed']} | {s['zero_lexical_match_profiles']} | {t['exceeding_limit']} | {t['fraction_tokens_discarded']:.4f} | {s['pairwise']['semantic_hybrid']['identical_full_rankings']} |")
    if (out/'diagnostics/training_truncation_summary.json').exists():
        training=json.loads((out/'diagnostics/training_truncation_summary.json').read_text(encoding='utf-8'))
        for key in training:
            t=training[key]; report.append(f"| {key} (tokenization only) | {t['profiles']} | n/a | {t['exceeding_limit']} | {t['fraction_tokens_discarded']:.4f} | n/a |")
    report+=['','Each complete NPZ provides `profile_ids`, `candidate_ids`, `candidate_index` and `scores`; hybrid also includes the clipped `semantic_component`. Top-3 and Top-5 CSVs are checked against full-ranking prefixes. Derived budgeted profiles are stored as compressed CSV. Detailed behavioral agreement, component availability, length distributions, score distributions, runtime and reproducibility checks are in diagnostics.','', 'All prior task output trees and frozen dataset manifest outputs matched their initial hashes. Inference and validation do not read the source positive annotations. No model-quality measures were computed.']
    (out/'task015_integration_report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    m['outputs_sha256']={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p!=manifest_path}
    m['implementation_sha256']={p.relative_to(ROOT).as_posix():sha(p) for p in [ROOT/'scripts/run_task015_oag_models.py',ROOT/'scripts/validate_task015_oag_models.py',ROOT/'scripts/finalize_task015_oag_models.py',ROOT/'scripts/analyze_task015_training_lengths.py',ROOT/'src/researchpath/benchmarks/oag_interest_inference.py']}
    write_json(manifest_path,m)
    validate(out,benchmark)
    print('Task 015 final validation passed:',len(checked),'full-ranking sets')

if __name__=='__main__':main()
