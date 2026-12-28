#!/usr/bin/env python3
"""Reproduce descriptive Task 008 runs; no relevance evaluation."""
import csv
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from researchpath.recommendation.pipeline import TFIDFPipeline, load_inputs
from researchpath.recommendation.profiles import user_profile
from researchpath.recommendation.dataset_adapter import sha256


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/task008_tfidf_v2')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    for path in [ROOT/'data', ROOT/'agentGuide', ROOT/'Reports']:
        if out == path.resolve() or path.resolve() in out.parents:
            raise ValueError('output directory is protected')
    if out.exists(): raise FileExistsError('Output directory exists; select an unused output directory')
    source = ROOT/'data/model_ready/dataset_v1_task007'
    profiles, directions, evidence, manifest = load_inputs(source)
    pipeline = TFIDFPipeline(directions, evidence)
    results = [pipeline.recommend(row, 5) for _, row in profiles.iterrows()]
    fixture = ROOT/'tests/fixtures/task008_constructed_profiles.json'
    examples = [pipeline.recommend(user_profile(record), 5) for record in json.loads(fixture.read_text(encoding='utf-8'))]
    rows = [{'status':result['status'], **row} for result in results for row in result['recommendations']]
    scores = np.array([row['score'] for row in rows])
    counts = Counter(row['title'] for row in rows)
    summary = {'model':'TF-IDF + cosine similarity', 'vectorizer':{'stop_words':'english','ngram_range':[1,2]},
               'dataset':'dataset_v1_task007','dataset_manifest_sha256':sha256(source/'model_data_manifest.json'),
               'input_sha256':{k:manifest['output_sha256'][k] for k in ['profiles.csv','directions.csv','direction_evidence.csv']},
               'constructed_fixture_sha256':sha256(fixture), 'python_version':platform.python_version(), 'scikit_learn_version':sklearn.__version__,
               'profiles_total':len(profiles),'profiles_processed':sum(x['status']!='insufficient_text' for x in results),
               'insufficient_text':sum(x['status']=='insufficient_text' for x in results),'no_lexical_match':sum(x['status']=='no_lexical_match' for x in results),
               'candidate_directions':len(directions),'top_k':5,'recommendations':len(rows),
               'top_3_recommendations':sum(min(3,len(x['recommendations'])) for x in results),
               'score_distribution':{'min':float(scores.min()),'median':float(np.median(scores)),'mean':float(scores.mean()),'max':float(scores.max()),'zero':int((scores==0).sum())} if len(scores) else {},
               'top_5_direction_frequency':dict(sorted(counts.items(),key=lambda item:(-item[1],item[0]))),
               'constructed_profile_statuses':{x['profile_id']:x['status'] for x in examples},'execution_status':'complete',
               'interpretation':'Descriptive only; no independent researcher-direction relevance judgments or quality metrics.'}
    out.mkdir(parents=True)
    fields=['profile_id','status','rank','direction_id','title','description','score','methods','skills','contributing_terms','supporting_publications','publication_evidence_status']
    with (out/'recommendations.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for row in rows: writer.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,list) else v for k,v in row.items()})
    for name, value in [('experiment_summary.json',summary),('constructed_examples.json',examples)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    (out/'README.md').write_text('# Task 008 descriptive TF-IDF run\n\nOAG profiles use historical interests as input, not relevance judgments. All direction publication links are machine-screened and unverified. Constructed examples are synthetic and stored separately. Scores describe lexical overlap, not quality, suitability or accuracy. Do not evaluate against the same OAG input labels.\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
