#!/usr/bin/env python3
"""Create a blinded, unjudged packet from explicitly supplied profiles."""
import argparse,csv,hashlib,json,random,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.recommendation.pipeline import load_inputs
from researchpath.recommendation.profiles import user_profile,MODEL_FIELDS
from researchpath.recommendation.dataset_adapter import sha256
from researchpath.evaluation.protocol import GUIDELINES,RUBRIC,RUBRIC_VERSION,validate_private_output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profiles-json',type=Path,required=True,help='Local JSON array of explicitly supplied profiles')
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'data/model_ready/dataset_v1_task007');p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--seed',type=int,default=11011);args=p.parse_args()
    out=args.output_dir.resolve();source=args.dataset_dir.resolve();inp=args.profiles_json.resolve()
    validate_private_output(out,ROOT)
    protected=[source,ROOT/'data/final',ROOT/'data/processed',ROOT/'data/collected',ROOT/'agentGuide',ROOT/'Reports',ROOT/'outputs/task008_tfidf_v2',ROOT/'outputs/task009_semantic_v2',ROOT/'outputs/task010_hybrid_v1']
    if any(out==x.resolve() or x.resolve() in out.parents or out in x.resolve().parents for x in protected):raise ValueError('output overlaps a protected directory')
    if out==inp or out in inp.parents:raise ValueError('output overlaps profile input')
    if out.exists():raise FileExistsError('output directory exists; choose a new location')
    _,directions,_,manifest=load_inputs(source)
    records=json.loads(inp.read_text(encoding='utf-8-sig'))
    if not isinstance(records,list) or not records:raise ValueError('profiles JSON must be a nonempty array')
    profiles=[user_profile(x) for x in records];ids=[x['profile_id'] for x in profiles]
    if any(x!=x.strip() for x in ids):raise ValueError('profile IDs must not have leading or trailing whitespace')
    if len(set(ids))!=len(ids):raise ValueError('duplicate profile IDs')
    if any(not any(p[k].strip() for k in MODEL_FIELDS if k!='profile_id') for p in profiles):raise ValueError('empty profile cannot be assessed')
    profiles=sorted(profiles,key=lambda x:x['profile_id']);dfields=['direction_id','title','description','methods','skills','topics']
    dirs=directions[dfields].sort_values('direction_id',kind='stable').to_dict('records');rows=[]
    for profile in profiles:
        ordered=dirs.copy();seed=int.from_bytes(hashlib.sha256(f"{args.seed}:{profile['profile_id']}".encode()).digest(),'big');random.Random(seed).shuffle(ordered)
        for i,direction in enumerate(ordered,1):
            rows.append({'profile_id':profile['profile_id'],'presentation_order':i,**{k:profile[k] for k in MODEL_FIELDS if k!='profile_id'},**direction})
    out.mkdir(parents=True)
    pd.DataFrame([{k:r[k] for k in MODEL_FIELDS} for r in profiles]).to_csv(out/'profiles.csv',index=False,lineterminator='\n',encoding='utf-8')
    pd.DataFrame(dirs).to_csv(out/'directions.csv',index=False,lineterminator='\n',encoding='utf-8')
    pd.DataFrame(rows).to_csv(out/'assignments.csv',index=False,lineterminator='\n',encoding='utf-8')
    with (out/'judgments_template.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['profile_id','direction_id','annotator_id','relevance','unable_to_judge','comment','rubric_version'],lineterminator='\n');w.writeheader()
        for row in rows:w.writerow({'profile_id':row['profile_id'],'direction_id':row['direction_id'],'rubric_version':RUBRIC_VERSION})
    (out/'annotation_guidelines.md').write_text(GUIDELINES,encoding='utf-8');(out/'relevance_rubric.md').write_text(RUBRIC,encoding='utf-8')
    report={'schema_version':'1','rubric_version':RUBRIC_VERSION,'seed':args.seed,'source_dataset':'dataset_v1_task007','source_model_manifest_sha256':sha256(source/'model_data_manifest.json'),'source_direction_view_sha256':manifest['output_sha256']['directions.csv'],'profile_input_sha256':sha256(inp),'profile_count':len(profiles),'direction_count':len(dirs),'assignment_count':len(rows),'packet_file_sha256':{n:sha256(out/n) for n in ('profiles.csv','directions.csv','assignments.csv','annotation_guidelines.md','relevance_rubric.md')},'privacy':'Contains supplied profiles; keep local and private. Judgment template is editable and excluded from immutable hashes.'}
    (out/'packet_manifest.json').write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8');print(json.dumps({'profiles':len(profiles),'directions':len(dirs),'assignments':len(rows)}))

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError) as exc:print(f'Error: {exc}',file=sys.stderr);sys.exit(2)
