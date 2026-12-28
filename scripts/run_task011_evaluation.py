#!/usr/bin/env python3
"""Summarize existing behavior and, only with attested human ratings, evaluate."""
import argparse,csv,json,shutil,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.recommendation.dataset_adapter import sha256
from researchpath.recommendation.pipeline import load_inputs,create_pipeline
from researchpath.evaluation.judgments import resolve_judgments,RUBRIC_VERSION
from researchpath.evaluation.comparison import evaluate_rankings
from researchpath.evaluation.protocol import GUIDELINES,RUBRIC,validate_private_output


def _read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def _csv(path):return pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
def _write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
def _write_rows(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def behavioral(source):
    dirs=[ROOT/'outputs/task008_tfidf_v2',ROOT/'outputs/task009_semantic_v2',ROOT/'outputs/task010_hybrid_v1']
    summaries=[_read(d/'experiment_summary.json') for d in dirs]
    manifest=_read(source/'model_data_manifest.json')
    for s in summaries:
        if any(s['input_sha256'][n]!=manifest['output_sha256'][n] for n in ('profiles.csv','directions.csv','direction_evidence.csv')):raise ValueError('Prior experiment source hashes disagree')
    if summaries[2]['prior_results_sha256']!={'tfidf':sha256(dirs[0]/'recommendations.csv'),'semantic':sha256(dirs[1]/'recommendations.csv')}:raise ValueError('Prior ranking output hashes disagree')
    return {'track':'technical_behavioral_only','interpretation':'Descriptive agreement and runtime are not accuracy or recommendation quality.',
            'profiles':summaries[2]['profiles_processed'],'directions':summaries[2]['direction_count'],'pairwise_comparisons':summaries[2]['pairwise_comparisons'],
            'profile_attribute_available':summaries[2]['profile_attribute_available'],'skill_status_top5':summaries[2]['top5_skill_status'],
            'prior_model_configuration':{k:summaries[1][k] for k in ('model','resolved_revision','device','embedding_dimension','normalized_embeddings','sentence_transformers_version','torch_version','python_version','text_fields')},
            'hybrid_weights':summaries[2]['weights'],
            'top5_component_distributions':summaries[2]['top5_component_distributions'],'ties':{'profiles_any_exact_tie':summaries[2]['profiles_with_any_exact_score_tie'],'profiles_top5_boundary_tie':summaries[2]['profiles_tied_at_top5_boundary']},
            'timing':{'semantic':_read(dirs[1]/'timing.json'),'hybrid':_read(dirs[2]/'timing.json'),'tfidf':'not recorded'},
            'timing_caveat':'Existing CPU measurements have different scopes, include model loading plus direction encoding or result assembly, and have no controlled cold/warm comparison; not a benchmark.',
            'source_input_sha256':summaries[2]['input_sha256'],'prior_summary_sha256':{d.name:sha256(d/'experiment_summary.json') for d in dirs},'prior_rankings_sha256':{d.name:sha256(d/'recommendations.csv') for d in dirs}}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-dir',type=Path,default=ROOT/'data/model_ready/dataset_v1_task007');p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task011_evaluation')
    p.add_argument('--packet',type=Path);p.add_argument('--judgments',type=Path);p.add_argument('--attestation',type=Path);p.add_argument('--adjudications',type=Path)
    args=p.parse_args();out=args.output_dir.resolve();source=args.dataset_dir.resolve();validate_private_output(out,ROOT)
    for x in [source,ROOT/'data/final',ROOT/'data/collected',ROOT/'data/processed',ROOT/'agentGuide',ROOT/'Reports',ROOT/'outputs/task008_tfidf_v2',ROOT/'outputs/task009_semantic_v2',ROOT/'outputs/task010_hybrid_v1']:
        x=x.resolve()
        if out==x or x in out.parents or out in x.parents:raise ValueError('output overlaps protected directory')
    if out.exists():raise FileExistsError('output directory exists; select a new location')
    if any((args.packet,args.judgments,args.attestation)) and not all((args.packet,args.judgments,args.attestation)):raise ValueError('packet, judgments and attestation are required together')
    if args.adjudications and not args.packet:raise ValueError('adjudications require a packet and judgments')
    for x in (args.packet,args.judgments,args.attestation,args.adjudications):
        if x and (out==x.resolve() or out in x.resolve().parents or (x.is_dir() and x.resolve() in out.parents)):raise ValueError('output overlaps input')
    _,directions,_,manifest=load_inputs(source);behavior=behavioral(source)
    coverage={'status':'pending_independent_judgments','reason':'No judgment dataset supplied; no quality metrics calculated.','candidate_count':len(directions),'cohort_count':0,'observed_judgments':0}
    quality=None;resolution=None;attestation=None;packet_info=None;actual_model_metadata=None
    if args.packet:
        packet=args.packet.resolve();packet_info=_read(packet/'packet_manifest.json')
        if packet_info['rubric_version']!=RUBRIC_VERSION:raise ValueError('unknown packet rubric')
        required_packet_files={'profiles.csv','directions.csv','assignments.csv','annotation_guidelines.md','relevance_rubric.md'}
        if set(packet_info.get('packet_file_sha256',{}))!=required_packet_files:raise ValueError('packet manifest file list invalid')
        for name,h in packet_info['packet_file_sha256'].items():
            if sha256(packet/name)!=h:raise ValueError(f'packet file hash mismatch: {name}')
        if packet_info['source_model_manifest_sha256']!=sha256(source/'model_data_manifest.json') or packet_info['source_direction_view_sha256']!=manifest['output_sha256']['directions.csv']:raise ValueError('packet catalogue source mismatch')
        profiles=_csv(packet/'profiles.csv');packet_dirs=_csv(packet/'directions.csv')
        if profiles.empty or profiles.profile_id.eq('').any() or profiles.profile_id.duplicated().any():raise ValueError('invalid profile IDs')
        fields=['direction_id','title','description','methods','skills','topics']
        if packet_dirs.sort_values('direction_id')[fields].reset_index(drop=True).to_dict('records')!=directions.sort_values('direction_id')[fields].reset_index(drop=True).to_dict('records'):raise ValueError('packet direction content differs')
        attestation=_read(args.attestation)
        for name in ('cohort_id','profile_provenance','judgment_provenance'):
            if not isinstance(attestation.get(name),str) or not attestation[name].strip():raise ValueError(f'attestation requires {name}')
        if attestation.get('cohort_type') not in ('consenting_researchers','constructed_scenarios'):raise ValueError('attestation requires a valid cohort_type')
        if any(attestation.get(k) is not True for k in ('independent_human_judgments','blind_to_model_outputs','consent_or_authorized_scenario_use')):raise ValueError('attestation must explicitly confirm independent blinded human judgments and authorized profile use')
        raw=_csv(args.judgments);adjudications=_csv(args.adjudications) if args.adjudications else None
        resolution,coverage=resolve_judgments(raw,profiles.profile_id,directions.direction_id,adjudications)
        coverage['status']='complete_profiles_available' if coverage['complete_profiles'] else 'pending_complete_independent_judgments'
        if coverage['complete_profiles']:
            complete=coverage['complete_profiles'];candidate_ids=list(directions.direction_id);rankings={}
            for model in ('tfidf','semantic','hybrid'):
                pipe=create_pipeline(model,directions,_csv(source/'direction_evidence.csv'))
                if model=='hybrid' and list(pipe.ranker.weights)!=[.65,.25,.10]:raise ValueError('hybrid weights differ from fixed defaults')
                if model=='semantic':
                    import platform,torch,sentence_transformers
                    from huggingface_hub import snapshot_download
                    encoder=pipe.ranker.model
                    actual_model_metadata={'identifier':'sentence-transformers/all-MiniLM-L6-v2','resolved_revision':Path(snapshot_download('sentence-transformers/all-MiniLM-L6-v2',local_files_only=True)).name,'device':str(encoder.device),'embedding_dimension':encoder.get_sentence_embedding_dimension(),'normalization':True,'sentence_transformers_version':sentence_transformers.__version__,'torch_version':torch.__version__,'python_version':platform.python_version()}
                rankings[model]={}
                for _,profile in profiles[profiles.profile_id.isin(complete)].iterrows():
                    result=pipe.recommend(profile,len(candidate_ids))
                    if result['status']=='insufficient_text':raise ValueError(f"{model}: profile {profile['profile_id']} has insufficient text")
                    rankings[model][profile['profile_id']]=[r['direction_id'] for r in result['recommendations']]
            chosen=[r for r in resolution if r['profile_id'] in complete]
            per,aggregate,paired=evaluate_rankings(rankings,chosen,complete,candidate_ids)
            quality=(per,aggregate,paired,rankings,chosen)
    out.mkdir(parents=True);(out/'protocol').mkdir();(out/'validation').mkdir();(out/'behavioural').mkdir()
    (out/'protocol/annotation_guidelines.md').write_text(GUIDELINES,encoding='utf-8');(out/'protocol/relevance_rubric.md').write_text(RUBRIC,encoding='utf-8')
    (out/'protocol/annotation_template.csv').write_text('profile_id,direction_id,annotator_id,relevance,unable_to_judge,comment,rubric_version\n',encoding='utf-8')
    _write_json(out/'validation/coverage_report.json',coverage);_write_json(out/'behavioural/model_comparison_summary.json',behavior)
    if resolution is not None:
        _write_json(out/'validation/resolution_provenance.json',resolution)
        shutil.copyfile(args.judgments,out/'validation/judgments_raw.csv')
        if args.adjudications:shutil.copyfile(args.adjudications,out/'validation/adjudications_raw.csv')
        _write_json(out/'validation/attestation.json',attestation)
    if quality:
        per,aggregate,paired,rankings,chosen=quality;q=out/'quality';q.mkdir()
        _write_rows(q/'per_profile_metrics.csv',per);_write_rows(q/'aggregate_metrics.csv',aggregate);_write_rows(q/'model_comparison.csv',paired)
        _write_rows(q/'qrels.csv',[{k:r[k] for k in ('profile_id','direction_id','relevance')} for r in chosen]);_write_json(q/'full_rankings.json',rankings)
        (q/'evaluation_report.md').write_text('# Recommendation quality assessment\n\nResults use complete profiles only, independent human ratings as attested by the operator, macro averages and threshold 2. Inspect coverage and resolution provenance. Independence and consent are assertions, not machine-verified facts. Zero-positive profiles use the existing zero-recall convention. Do not generalize from a small cohort.\n',encoding='utf-8')
    files=sorted(p for p in out.rglob('*') if p.is_file())
    run_manifest={'schema_version':'1','status':'quality_results_available' if quality else 'quality_pending','dataset_manifest_sha256':sha256(source/'model_data_manifest.json'),'rubric_version':RUBRIC_VERSION,'cohort_id':attestation['cohort_id'] if attestation else None,'cohort_type':attestation['cohort_type'] if attestation else None,'judgments_sha256':sha256(args.judgments) if args.judgments else None,'adjudications_sha256':sha256(args.adjudications) if args.adjudications else None,'attestation_sha256':sha256(args.attestation) if args.attestation else None,'packet_manifest_sha256':sha256(args.packet/'packet_manifest.json') if args.packet else None,'packet_seed':packet_info['seed'] if packet_info else None,'candidate_count':len(directions),'profile_count':coverage.get('profile_count',0),'observed_judgments':coverage.get('observed_judgments',0),'complete_profile_count':len(coverage.get('complete_profiles',[])),'model_identifier':'sentence-transformers/all-MiniLM-L6-v2','actual_quality_model_metadata':actual_model_metadata,'text_fields':behavior['prior_model_configuration']['text_fields'],'hybrid_weights':[.65,.25,.10],'relevance_threshold':2,'k_values':[3,5],'aggregation':'per-profile then macro mean','judgment_resolution':'single annotator or unanimous; disagreements and uncertainty require explicit human adjudication','source_technical_model_metadata':behavior['prior_summary_sha256'],'output_sha256':{p.relative_to(out).as_posix():sha256(p) for p in files}}
    _write_json(out/'evaluation_manifest.json',run_manifest)
    print(json.dumps({'status':run_manifest['status'],'coverage_status':coverage['status']},indent=2))

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError,RuntimeError) as exc:print(f'Error: {exc}',file=sys.stderr);sys.exit(2)
