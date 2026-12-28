#!/usr/bin/env python3
"""Prepare model-facing source-aware views without fitting recommendation models."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.recommendation.dataset_adapter import load_dataset,sha256
from researchpath.recommendation.profiles import oag_profiles,append_user_profiles
from researchpath.recommendation.features import model_directions
from researchpath.recommendation.evidence import direction_evidence,researcher_publications

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--input-dir',type=Path,default=ROOT/'data/final/dataset_v1')
 parser.add_argument('--output-dir',type=Path,default=ROOT/'data/model_ready/dataset_v1_task007')
 parser.add_argument('--dry-run',action='store_true',help='Validate and report counts without writing files')
 parser.add_argument('--user-profiles-json',type=Path,help='Optional local JSON object or array of explicit self-reported profiles; output may contain private data.')
 args=parser.parse_args();source=args.input_dir.resolve();output=args.output_dir.resolve()
 if output.exists() and not args.dry_run:raise FileExistsError('Output directory exists; choose a new destination')
 if source==output or source in output.parents or output in source.parents:raise ValueError('Output must not overlap input directory')
 if args.user_profiles_json:
  user_path=args.user_profiles_json.resolve()
  if user_path==output or output in user_path.parents:raise ValueError('User profile input must be outside output directory')
 source_manifest=sha256(source/'dataset_manifest.json');tables=load_dataset(source)
 profiles=oag_profiles(tables);user_hash=''
 if args.user_profiles_json:
  user_hash=sha256(user_path)
  with user_path.open(encoding='utf-8-sig') as f:records=json.load(f)
  if isinstance(records,dict):records=[records]
  if not isinstance(records,list):raise ValueError('user profile JSON must be an object or array of objects')
  profiles=append_user_profiles(profiles,records)
 evidence=direction_evidence(tables)
 directions=model_directions(tables['research_directions.csv'],evidence)
 exports={'profiles.csv':profiles,'directions.csv':directions,'direction_evidence.csv':evidence,'direction_publications.csv':evidence,'researcher_publications.csv':researcher_publications(tables),'publications.csv':tables['publications.csv'].sort_values('openalex_id',kind='stable').reset_index(drop=True)}
 source_info=json.loads((source/'dataset_manifest.json').read_text(encoding='utf-8'))
 missing={name:{column:int(frame[column].eq('').sum()) for column in frame.columns} for name,frame in exports.items()}
 report={'source_dataset_version':source_info['dataset_version'],'source_input_sha256':{name:sha256(source/name) for name in sorted(tables)},'source_manifest_sha256':source_manifest,'input_counts':{name:len(frame) for name,frame in tables.items()},'output_counts':{name:len(frame) for name,frame in exports.items()},'missing_value_counts':missing,'invalid_or_skipped_records':0,'invalid_record_policy':'Fail validation before writing; invalid records are not skipped.','evidence_status_distribution':{str(k):int(v) for k,v in evidence['machine_evidence_status'].value_counts().sort_index().items()},'validation_outcomes':{'source_manifest_and_file_hashes':'passed','schemas_json_unique_keys_foreign_keys':'passed','output_destination_nonoverlapping':'passed'}}
 if sha256(source/'dataset_manifest.json')!=source_manifest:raise RuntimeError('dataset manifest changed during build')
 load_dataset(source)
 if args.dry_run:
  print(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2));return
 output.mkdir(parents=True,exist_ok=False)
 for name,frame in exports.items():frame.to_csv(output/name,index=False,encoding='utf-8',lineterminator='\n')
 readme='''# Model-ready dataset views\n\nThese source-aware views are inputs for future development, not a validated recommender or evaluation set. `profiles.csv` holds OAG historical research-interest annotations and optional explicitly self-reported profiles; missing skills, background, projects and preferences remain blank. The `researcher_publications_json` field and separate author-work table contain automatically accepted links, not independently verified authorship. Do not use OAG labels in feature text when predicting those same labels in a scholar-interest benchmark.\n\n`directions.csv` contains proposed, unreviewed directions and candidate method/skill descriptors. `supporting_works` contains only direct candidates without identity flags, marked machine-screened and unverified in `supporting_works_status` and on each link in `supporting_works_json`. They are not human-approved evidence. `direction_evidence.csv` and its identical compatibility copy `direction_publications.csv` preserve all candidate links including background, off-topic, insufficient and identity-flagged records. `publications.csv` retains source metadata and provenance. No profile-to-direction suitability ratings or student skills have been invented. `preparation_report.json` records counts, missing values and validation.\n\nModel tag fields use semicolon-separated strings for compatibility with the existing `split_tags()` interface. Source arrays and annotation records remain available as JSON. Blank values are unknown or not supplied, never negatives. The existing hybrid model nevertheless computes zero skill overlap for an empty skills field; that score is not evidence that the person lacks the skill. Use `researchpath.recommendation.dataset_adapter.load_model_views()` to preserve literal strings such as `NA` when reading generated views. User-provided profiles can be private: keep these files local and do not commit them.\n'''
 (output/'README.md').write_text(readme,encoding='utf-8')
 (output/'preparation_report.json').write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
 if sha256(source/'dataset_manifest.json')!=source_manifest:raise RuntimeError('dataset manifest changed during build')
 # Revalidate all source file hashes after the reads as well.
 load_dataset(source)
 manifest={'schema_version':'1.0','source_dataset':'dataset_v1','source_manifest_sha256':source_manifest,'user_profiles_input_sha256':user_hash or None,'counts':{name:len(frame) for name,frame in exports.items()},'implementation_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__).resolve(),ROOT/'src/researchpath/recommendation/dataset_adapter.py',ROOT/'src/researchpath/recommendation/profiles.py',ROOT/'src/researchpath/recommendation/features.py',ROOT/'src/researchpath/recommendation/evidence.py',ROOT/'src/researchpath/data.py']},'output_sha256':{name:sha256(output/name) for name in [*exports,'README.md','preparation_report.json']},'limitations':['OAG interests are historical annotations, not thesis-suitability labels.','Automatic author matches and all direction-publication candidates remain unverified.','OAG interest labels cannot be used as input features when predicting those same labels.','The existing hybrid ranker computes zero skill overlap for an empty skills field; missing skill data is not an observed negative.', 'No recommendation model was fitted or evaluated.']}
 (output/'model_data_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(manifest['counts'],indent=2))
if __name__=='__main__':main()
