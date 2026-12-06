#!/usr/bin/env python3
"""Offline deterministic Task 004 evidence screening."""
import argparse,csv,json,sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from researchpath.evidence_screening import VERSION,aggregate,filehash,load_csv,screen
from openalex_integration_pilot import unroll_abstract

QUERIES={
 'dir:context-aware-sensor-assisted-living':'wireless sensor context aware assisted living older adults',
 'dir:distributed-resource-reservation':'distributed computing advance reservation resource scheduling',
 'dir:fault-tolerant-network-on-chip':'fault tolerant network on chip routing algorithm',
 'dir:federated-threat-detection':'federated learning intrusion detection distributed data',
 'dir:multimodal-remote-classification':'multimodal remote sensing land cover image classification fusion',
 'dir:multimodal-remote-registration':'multimodal remote sensing image registration alignment',
 'dir:multimodal-remote-segmentation':'multimodal remote sensing image lidar semantic segmentation fusion',
 'dir:privacy-set-valued-data':'set valued data anonymization privacy preserving publishing',
 'dir:robot-swarm-construction':'robot swarm collective construction assembly',
 'dir:security-of-federated-learning':'federated learning poisoning defense gradient inversion',
 'dir:xai-network-ids':'explainable network intrusion detection SHAP LIME',
}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,default=Path('data/processed/direction_catalogue_expansion_v1'));p.add_argument('--output-dir',type=Path,default=Path('data/processed/catalogue_evidence_screen_v1'));a=p.parse_args()
 source=a.input_dir.resolve();out=a.output_dir.resolve()
 if out.exists():raise FileExistsError('Output already exists; select a new directory')
 if source==out or source in out.parents or out in source.parents:raise ValueError('input and output overlap')
 manifest_path=source/'manifest.json';m=json.loads(manifest_path.read_text(encoding='utf-8-sig'));hashes={}
 for sec in ('input_sha256','cache_sha256','output_sha256'):
  for name,expected in m[sec].items():
   path=source/name if sec=='output_sha256' else ROOT/name
   if not path.is_file() or filehash(path)!=expected:raise ValueError(f'{path}: source hash mismatch')
   hashes[str(path)]=expected
 hashes[str(manifest_path)]=filehash(manifest_path)
 d=load_csv(source/'directions.csv',['direction_id','title']);w=load_csv(source/'publications.csv',['openalex_id','title','doi','year','abstract','source_dataset','retrieved_at_utc','source_record_path','source_record_role','metadata_status']);e=load_csv(source/'direction_publication_candidates.csv',['direction_id','openalex_id','association_method','evidence_basis','evidence_note','discovery_query','relationship_status','human_review_status'])
 if (len(d),len(w),len(e))!=(11,71,71):raise ValueError('source counts differ; reconcile first')
 orig={x['work_id']:x for x in load_csv(ROOT/'data/processed/normalized_pilot/publications.csv',['work_id','title','doi','year','abstract'])}; cache={}
 for x in w:
  if x['source_record_role']=='new_openalex_search':
   path=ROOT/x['source_record_path']
   if str(path) not in cache:
    data=json.loads(path.read_text(encoding='utf-8'));cache[str(path)]={r['id']:r for r in data['results']}
   raw=cache[str(path)].get(x['openalex_id'])
   if raw is None:raise ValueError('missing cached OpenAlex record')
   expected=(raw.get('title') or '',raw.get('doi') or '',str(raw.get('publication_year') or ''),unroll_abstract(raw.get('abstract_inverted_index')))
  else:
   row=orig[x['openalex_id']];expected=tuple(row[k] for k in ('title','doi','year','abstract'))
  if tuple(x[k] for k in ('title','doi','year','abstract'))!=expected:raise ValueError('projection disagrees with original record '+x['openalex_id'])
 rows,identity=screen(d,w,e);cov=aggregate(d,rows)
 for row in rows:
  if row['evidence_excerpt'] and row['evidence_excerpt'] not in row[row['evidence_field']]:raise ValueError('evidence excerpt not verbatim')
 if any(filehash(Path(path))!=h for path,h in hashes.items()):raise RuntimeError('source changed during build')
 out.mkdir(parents=True,exist_ok=False)
 def write(name,items,fields=None):
  with (out/name).open('w',encoding='utf-8',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=fields or list(items[0]));writer.writeheader();writer.writerows(items)
 write('screened_direction_publications.csv',rows);write('direction_coverage_after_screening.csv',cov)
 write('publication_identity_review.csv',identity,['openalex_id','title','doi','year','identity_clusters_json','issue_types_json','identity_status','source_record_path','human_review_status'])
 gap=['# Automated evidence gaps and unexecuted collection plan','', 'All classifications are rule-based proposals. A missing rule match is not evidence of irrelevance. Identity clusters retain all records and receive no independent-direct credit. Operational threshold: three non-clustered direct candidates, two with abstracts; this does not establish scientific adequacy.','']
 for row in cov:
  if row['machine_coverage_status']!='provisional_candidate_coverage':gap.append(f"- **{row['title']}**: {row['independent_direct_candidates']} non-clustered direct candidates, {row['independent_abstract_direct']} abstract-backed; {row['identity_review_cases']} identity-flagged. Proposed query: `{QUERIES[row['direction_id']]}`; up to 10 records, subject to later authorization.")
 gap+=['','Previously low-coverage directions remain individually assessed above. Review same-title clusters and metadata before counting works independently. Queries are suggestions only; no collection occurred.','']
 (out/'screening_evidence_gaps.md').write_text('\n'.join(gap),encoding='utf-8')
 counts=Counter(x['machine_evidence_status'] for x in rows); types=Counter(x['evidence_type'] for x in rows)
 quality={'directions':len(d),'input_works':len(w),'input_links':len(e),'screened_links':len(rows),'new_records_created':0,'machine_status_counts':dict(counts),'evidence_type_counts':dict(types),'identity_flagged_links':sum(x['identity_review_required']=='true' for x in rows),'identity_review_queue_rows':len(identity),'identity_clusters':len({c for r in identity for c in json.loads(r['identity_clusters_json'])}),'machine_coverage_status_counts':dict(Counter(x['machine_coverage_status'] for x in cov)),'total_independent_direct_candidates':sum(x['independent_direct_candidates'] for x in cov),'checks':{'source_hashes_verified':True,'source_projection_verified_against_normalized_or_raw_cache':True,'unique_edges_and_foreign_keys':True,'all_input_edges_preserved':len(rows)==len(e),'verbatim_excerpts':True,'human_status_preserved_unreviewed':True},'input_sha256':{Path(k).relative_to(ROOT).as_posix():v for k,v in sorted(hashes.items())},'output_sha256':{name:filehash(out/name) for name in ('screened_direction_publications.csv','direction_coverage_after_screening.csv','publication_identity_review.csv','screening_evidence_gaps.md')},'warnings':['All statuses are machine proposals, not human relevance judgments.','Lexical rules have false positives and false negatives; title-only evidence is insufficient.','Same-title or same-DOI clusters are unmerged and excluded from independent-direct counts.','No new API requests were made.']}
 (out/'screening_quality_report.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 run={'generated_at_utc':datetime.now(timezone.utc).isoformat(),'screening_rule_version':VERSION,'input_manifest_sha256':filehash(manifest_path),'input_sha256':quality['input_sha256'],'output_sha256':{**quality['output_sha256'],'screening_quality_report.json':filehash(out/'screening_quality_report.json')},'implementation_sha256':{'scripts/screen_catalogue_evidence.py':filehash(Path(__file__)),'src/researchpath/evidence_screening.py':filehash(ROOT/'src/researchpath/evidence_screening.py'),'scripts/openalex_integration_pilot.py':filehash(ROOT/'scripts/openalex_integration_pilot.py')},'timestamp_policy':'Only this manifest includes the screening timestamp; CSV tables and quality report are deterministic.'}
 (out/'screening_manifest.json').write_text(json.dumps(run,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in quality.items() if k not in ('input_sha256','output_sha256')},indent=2))
if __name__=='__main__':main()
