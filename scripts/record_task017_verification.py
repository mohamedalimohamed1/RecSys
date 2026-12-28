#!/usr/bin/env python3
"""Record independently verified Task 017 result provenance in both report trees."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from researchpath.benchmarks.oag_interest_inference import sha
from validate_task017_improvements import validate
from run_task017_improvements import csvrows,write_json


def report_hashes(root):
    files=[p for d in ('analysis','figures') for p in (root/d).rglob('*') if p.is_file()]+[root/'final_improvement_report.md']
    return {p.relative_to(root).as_posix():sha(p) for p in files}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-dir',type=Path,default=ROOT/'outputs/task017_improvement_v1');p.add_argument('--comparison-dir',type=Path,default=ROOT/'outputs/task017_report_repro_v1');p.add_argument('--full-suite-passed',type=int,required=True);p.add_argument('--pilot-tests-passed',type=int,required=True);a=p.parse_args();study=a.study_dir.resolve();other=a.comparison_dir.resolve();allowed=(ROOT/'outputs').resolve()
    if study==other or allowed not in study.parents or allowed not in other.parents:raise ValueError('Expected distinct output subdirectories')
    if report_hashes(study)!=report_hashes(other):raise ValueError('Independent reports do not match')
    validation=validate(study,ROOT/'data/benchmarks/oag_interest_v1',ROOT/'outputs/task015_oag_models_v1',ROOT/'outputs/task016_oag_evaluation_v1')
    from finalize_task015_oag_models import PRIOR,tree_hash
    if any(tree_hash(ROOT/name)!=expected for name,expected in PRIOR.items()):raise ValueError('Previous task output tree changed')
    frozen=ROOT/'data/final/dataset_v1';manifest=json.loads((frozen/'dataset_manifest.json').read_text(encoding='utf-8'))
    if sha(frozen/'dataset_manifest.json')!='e3b5a819d1ea0412b7f04965902e79d2310a20553471018906a496a65a3c2570' or any(sha(frozen/n)!=h for n,h in manifest['output_hashes_sha256'].items()):raise ValueError('Frozen dataset changed')
    model=ROOT/'data/model_ready/dataset_v1_task007';mm=json.loads((model/'model_data_manifest.json').read_text(encoding='utf-8'))
    if any(sha(model/n)!=h for n,h in mm['output_sha256'].items()):raise ValueError('Model-ready data changed')
    numerical=csvrows(study/'analysis/recovery_comparison.csv');exposure=csvrows(study/'analysis/input_exposure.csv');runtime=csvrows(study/'analysis/runtime_comparison.csv')
    names={'popularity':'Popularity','tfidf':'Original TF-IDF','tfidf_full':'TF-IDF full history','tfidf_matched':'TF-IDF matched titles','semantic':'Original Sentence-BERT','semantic_titles':'Sentence-BERT title mean','hybrid':'Original Hybrid'}
    sections=['','## Validation and original-title sensitivity','','All figures are observed-interest recovery, not exhaustive relevance. Validation is a development comparison; held-out is a previously examined exploratory follow-up.','','| Split / input | Method | Recovery@3 | Recovery@5 | Hit rate@5 |','|---|---|---:|---:|---:|']
    for split,rep in [('validation','masked'),('validation','original_titles'),('heldout','original_titles')]:
        for name in ('popularity','tfidf','tfidf_full','tfidf_matched','semantic','semantic_titles','hybrid'):
            r=next(x for x in numerical if x['split']==split and x['representation']==rep and x['method']==name)
            sections.append(f"| {split} / {rep} | {names[name]} | {float(r['recovery_at_3']):.4f} | {float(r['recovery_at_5']):.4f} | {float(r['hit_rate_at_5']):.4f} |")
    h=next(x for x in exposure if x['split']=='heldout' and x['representation']=='masked');t=next(x for x in runtime if x['split']=='heldout' and x['representation']=='masked')
    sections+=['',f"The masked held-out full-history inputs include {h['full_history_total_retained_titles']} retained titles (mean {float(h['full_history_mean_retained_titles']):.2f} per key). The shared matched selection includes {h['matched_total_selected_titles']} titles (mean {float(h['matched_mean_selected_titles']):.2f}, maximum 12); {h['selected_individual_titles_over_256_tokens']} selected titles exceeded the 256-token model limit. Historical prefixes retained a mean of {float(h['historical_prefix_mean_retained_transformer_tokens']):.2f} transformer content tokens, while the full-history inputs contained a mean of {float(h['full_history_mean_transformer_tokens']):.2f} transformer tokens including special tokens.",
      '',f"On CPU, masked held-out candidate-model initialization took {float(t['candidate_model_initialization_seconds']):.2f} s, full-history TF-IDF transformation/scoring took {float(t['tfidf_full_query_scoring_seconds']):.2f} s, and deduplicated title encoding took {float(t['title_encoding_seconds']):.2f} s. These timings have different scopes and are not equal-cost runtime benchmarks. Cache statistics and full stage timings are in `analysis/runtime_comparison.csv`.",
      '', '## Verification', '',f"A bounded repeated real-model sample produced identical ranking IDs with embedding differences below 1e-6. Independent validation checked {validation['experimental_full_ranking_sets_verified']} saved ranking sets, {validation['selected_source_title_rows_verified']} selected source-title rows, and {validation['independent_existing_tfidf_full_profile_checks']} full profile rankings against the unchanged TF-IDF implementation. Train-only popularity counts matched all 789 Task 014 training frequencies ({validation['training_observed_annotations']} annotations; {validation['training_zero_frequency_candidates']} zero-frequency candidates).",
      '',f"The full suite passed {a.full_suite_passed} tests, the pilot suite passed {a.pilot_tests_passed}, and compileall passed. Two independently regenerated reports matched byte-for-byte across {len(report_hashes(study))} files before this verification section. Frozen and model-ready data, Task 008–016 outputs, benchmark sources and ranking manifests matched their recorded hashes. No model or data download, fine-tuning, Git staging, commit or push was performed."]
    ver={**validation,'full_unittest_suite_passed':a.full_suite_passed,'pilot_tests_passed':a.pilot_tests_passed,'compileall_passed':True,'report_repeat_identical_file_count_before_verification':len(report_hashes(study)),
       'bounded_real_model_repeat':'two profiles per representation and split; identical full ranking IDs; embedding tolerance 1e-6','prior_task_outputs_and_frozen_datasets':'hashes matched','heldout':'previously examined; exploratory follow-up'}
    for root in (study,other):
        target=root/'analysis/verification_results.json'
        if target.exists():raise FileExistsError('Verification results already exist')
        write_json(target,ver);report=root/'final_improvement_report.md'
        with report.open('a',encoding='utf-8') as f:f.write('\n'.join(sections)+'\n')
        mp=root/'analysis/report_manifest.json';m=json.loads(mp.read_text(encoding='utf-8'));m['outputs_sha256']['analysis/verification_results.json']=sha(target);m['outputs_sha256']['final_improvement_report.md']=sha(report)
        m['verification_code_sha256']=sha(Path(__file__));m['validator_code_sha256']=sha(ROOT/'scripts/validate_task017_improvements.py');write_json(mp,m)
    if report_hashes(study)!=report_hashes(other):raise ValueError('Reports differ after verification')
    validate(study,ROOT/'data/benchmarks/oag_interest_v1',ROOT/'outputs/task015_oag_models_v1',ROOT/'outputs/task016_oag_evaluation_v1')
    print('Verification recorded; independent reports agree across',len(report_hashes(study)),'files.')
if __name__=='__main__':main()
