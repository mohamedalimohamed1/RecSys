#!/usr/bin/env python3
"""Record exact TF-IDF vocabulary features matched by budgeted OAG input text."""
import argparse,csv,gzip,io,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest_inference import load_inference_inputs,sha,write_json
from researchpath.recommendation.models.tfidf import TFIDFRanker

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1');p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');a=p.parse_args();out=a.output_dir.resolve()
if (ROOT/'outputs').resolve() not in out.parents:raise ValueError('Output must be within outputs')
manifest_path=out/'manifests/experiment_manifest.json';m=json.loads(manifest_path.read_text(encoding='utf-8'))
if m['status']!='complete':raise ValueError('Full run required')
for name,h in m['outputs_sha256'].items():
    if sha(out/name)!=h:raise ValueError('Existing result hash mismatch: '+name)
for split in ('validation','heldout'):
 for rep in ('masked','original_titles'):
    target=out/split/rep/'profile_lexical_matches.csv.gz'
    if target.exists():raise FileExistsError('Lexical match output exists')
    profiles,candidates,_=load_inference_inputs(a.benchmark_dir,split,rep);ranker=TFIDFRanker(candidates);terms=ranker.vectorizer.get_feature_names_out()
    with gzip.open(out/split/rep/'profiles_budgeted.csv.gz','rt',encoding='utf-8',newline='') as f:budgeted=list(csv.DictReader(f))
    if len(budgeted)!=len(profiles):raise ValueError('Profile count mismatch')
    with target.open('wb') as raw:
      with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='') as compressed:
       with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['profile_id','matched_candidate_vocabulary_features_json','zero_lexical_match'])
        for row,(_,source) in zip(budgeted,profiles.iterrows()):
            if row['profile_id']!=source.profile_id:raise ValueError('Profile IDs differ')
            query=ranker.vectorizer.transform([row['background']]);matched=sorted(str(terms[i]) for i in query.indices)
            writer.writerow([row['profile_id'],json.dumps(matched,ensure_ascii=False,separators=(',',':')),str(not matched).lower()])
    m['outputs_sha256'][target.relative_to(out).as_posix()]=sha(target)
m['implementation_sha256'][Path(__file__).resolve().relative_to(ROOT).as_posix()]=sha(Path(__file__))
write_json(manifest_path,m)
print('Recorded exact lexical features for all four complete partitions.')
