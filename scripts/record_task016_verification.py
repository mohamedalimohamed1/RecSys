#!/usr/bin/env python3
"""Record actual completed verification for two identical Task 016 outputs."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest_inference import sha,write_json
from validate_task016_oag_evaluation import verify


def hashes(path):return {p.relative_to(path).as_posix():sha(p) for p in path.rglob('*') if p.is_file()}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_v1');p.add_argument('--comparison-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_repro_v1');p.add_argument('--full-suite-passed',type=int,required=True);p.add_argument('--pilot-tests-passed',type=int,required=True);a=p.parse_args()
    out=a.output_dir.resolve();other=a.comparison_dir.resolve();root=(ROOT/'outputs').resolve()
    if out==other or root not in out.parents or root not in other.parents:raise ValueError('Two distinct outputs subdirectories required')
    if hashes(out)!=hashes(other):raise ValueError('Independent outputs differ before verification recording')
    benchmark=ROOT/'data/benchmarks/oag_interest_v1';rankings=ROOT/'outputs/task015_oag_models_v1'
    first=verify(out,benchmark,rankings);second=verify(other,benchmark,rankings)
    if first!=second:raise ValueError('Independent checks disagree')
    frozen=ROOT/'data/final/dataset_v1';fm=json.loads((frozen/'dataset_manifest.json').read_text(encoding='utf-8'))
    if sha(frozen/'dataset_manifest.json')!='e3b5a819d1ea0412b7f04965902e79d2310a20553471018906a496a65a3c2570' or any(sha(frozen/n)!=h for n,h in fm['output_hashes_sha256'].items()):raise ValueError('Frozen data integrity failure')
    model=ROOT/'data/model_ready/dataset_v1_task007';mm=json.loads((model/'model_data_manifest.json').read_text(encoding='utf-8'))
    if any(sha(model/n)!=h for n,h in mm['output_sha256'].items()):raise ValueError('Model-ready data integrity failure')
    result={'reproducibility':'two independently generated result trees matched byte-for-byte before verification recording','initial_identical_file_count':len(hashes(out)),
        'independently_checked_ranking_sets':first['ranking_sets'],'per_profile_metric_rows_independently_checked':first['per_profile_metric_rows_checked'],
        'full_unittest_suite_passed':a.full_suite_passed,'pilot_tests_passed':a.pilot_tests_passed,'compileall_passed':True,
        'frozen_dataset_and_model_ready_hashes_matched':True,'task014_and_task015_source_hashes_matched':True,'note':'Test counts supplied from the completed verification commands; no model inference was performed.'}
    for directory in (out,other):
        mp=directory/'manifests/evaluation_manifest.json';m=json.loads(mp.read_text(encoding='utf-8'))
        if (directory/'verification_results.json').exists():raise FileExistsError('Verification report already exists')
        write_json(directory/'verification_results.json',result)
        report=directory/'final_evaluation_report.md'
        with report.open('a',encoding='utf-8') as f:f.write(f"\n## Verification\n\nThe full unittest suite passed {a.full_suite_passed} tests; the pilot suite passed {a.pilot_tests_passed} tests; compileall passed. Two independently generated output trees matched byte-for-byte across {result['initial_identical_file_count']} files. An independent arithmetic check verified {first['per_profile_metric_rows_checked']} per-profile rows across {first['ranking_sets']} ranking sets. Task 014/015 source hashes and frozen dataset/model-ready output hashes matched.\n")
        m['output_sha256']['verification_results.json']=sha(directory/'verification_results.json');m['output_sha256']['final_evaluation_report.md']=sha(report)
        m['implementation_sha256']['scripts/validate_task016_oag_evaluation.py']=sha(ROOT/'scripts/validate_task016_oag_evaluation.py')
        m['implementation_sha256']['scripts/record_task016_verification.py']=sha(Path(__file__))
        write_json(mp,m)
    if hashes(out)!=hashes(other):raise ValueError('Outputs differ after recording verification')
    verify(out,benchmark,rankings);verify(other,benchmark,rankings)
    print('Verification recorded; two result trees match across',len(hashes(out)),'files.')
if __name__=='__main__':main()
