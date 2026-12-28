"""Load and validate the frozen dataset without fitting or invoking models."""
import csv
import hashlib
import json
from pathlib import Path
import pandas as pd

SCHEMAS = {
 'researchers.csv': {'scholar_id','source_author_name','source_dataset','dataset_split'},
 'research_interests.csv': {'scholar_id','interest_label_original','annotation_source','original_annotation_type','is_future_thesis_suitability_judgment','source_file','source_row'},
 'researcher_publications.csv': {'scholar_id','source_paper_title','source_paper_key','openalex_id','match_status','title_similarity','author_similarity','source_file','source_row','provenance_note'},
 'publications.csv': {'openalex_id','title','doi','year','abstract','source_datasets_json','identity_review_required','identity_clusters_json','normalized_source_json','catalogue_source_json'},
 'research_directions.csv': {'direction_id','title','description','inclusion_criteria','exclusion_criteria','research_area_tags_json','methods_json','prerequisite_skills_json','proposal_status','evidence_status','origin_note','human_review_status','catalogue_version','origin_type'},
 'direction_publications.csv': {'direction_id','openalex_id','relationship_status','human_review_status','machine_evidence_status','identity_review_required','identity_clusters_json','matched_text_json','title','doi','year','abstract','source_dataset','source_record_path','source_record_role','retrieved_at_utc','metadata_status','association_method','evidence_basis','evidence_note','discovery_query','evidence_type','machine_reason','evidence_excerpt','evidence_field','screening_rule_version'},
 'pending_match_review.csv': {'sample_id','decision'},
 'publication_identity_review.csv': {'openalex_id','identity_clusters_json','issue_types_json','identity_status'},
}
JSON_COLUMNS = {
 'publications.csv': {'source_datasets_json':list,'identity_clusters_json':list,'normalized_source_json':dict,'catalogue_source_json':dict},
 'research_directions.csv': {'research_area_tags_json':list,'methods_json':list,'prerequisite_skills_json':list},
 'direction_publications.csv': {'identity_clusters_json':list,'matched_text_json':list},
 'publication_identity_review.csv': {'identity_clusters_json':list,'issue_types_json':list},
}

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_dataset(directory):
 directory=Path(directory);manifest_path=directory/'dataset_manifest.json'
 with manifest_path.open(encoding='utf-8-sig') as f:manifest=json.load(f)
 hashes=manifest.get('output_hashes_sha256')
 if not isinstance(hashes,dict):raise ValueError('dataset manifest missing output hashes')
 tables={}
 for name,required in SCHEMAS.items():
  path=directory/name
  if name not in hashes:raise ValueError(f'{name}: missing manifest hash')
  if sha256(path)!=hashes[name]:raise ValueError(f'{name}: source hash mismatch')
  with path.open(encoding='utf-8-sig',newline='') as f:
   reader=csv.reader(f);header=next(reader,[])
  if len(header)!=len(set(header)) or not required.issubset(header):raise ValueError(f'{name}: missing or duplicate columns: {sorted(required-set(header))}')
  table=pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
  for field,kind in JSON_COLUMNS.get(name,{}).items():
   for index,value in table[field].items():
    if not value and field in ('normalized_source_json','catalogue_source_json'):continue
    try:parsed=json.loads(value)
    except (ValueError,TypeError) as exc:raise ValueError(f'{name} row {index+2}: malformed {field}') from exc
    if not isinstance(parsed,kind):raise ValueError(f'{name} row {index+2}: invalid {field} type')
    if field in ('research_area_tags_json','methods_json','prerequisite_skills_json') and any(not isinstance(x,str) for x in parsed):raise ValueError(f'{name} row {index+2}: {field} requires strings')
  tables[name]=table
 validate_relationships(tables)
 return tables

def _keys(frame,columns,name):
 if frame[list(columns)].apply(lambda col:col.str.strip().eq('')).any().any() or frame.duplicated(list(columns)).any():raise ValueError(f'{name}: blank or duplicate key {columns}')

def validate_relationships(t):
 for name,cols in [('researchers.csv',['scholar_id']),('research_interests.csv',['scholar_id','interest_label_original']),('researcher_publications.csv',['scholar_id','openalex_id']),('publications.csv',['openalex_id']),('research_directions.csv',['direction_id']),('direction_publications.csv',['direction_id','openalex_id']),('pending_match_review.csv',['sample_id']),('publication_identity_review.csv',['openalex_id'])]:_keys(t[name],cols,name)
 scholars=set(t['researchers.csv']['scholar_id']);works=set(t['publications.csv']['openalex_id']);dirs=set(t['research_directions.csv']['direction_id'])
 for name in ('research_interests.csv','researcher_publications.csv'):
  if not set(t[name]['scholar_id'])<=scholars:raise ValueError(f'{name}: orphan scholar')
 for name in ('researcher_publications.csv','direction_publications.csv','publication_identity_review.csv'):
  if not set(t[name]['openalex_id'])<=works:raise ValueError(f'{name}: orphan publication')
 if not set(t['direction_publications.csv']['direction_id'])<=dirs:raise ValueError('direction_publications.csv: orphan direction')
 if not t['researcher_publications.csv']['match_status'].eq('accepted_automatic').all():raise ValueError('unexpected author match status')
 if not t['research_interests.csv']['is_future_thesis_suitability_judgment'].str.lower().isin(['false','0']).all():raise ValueError('interest annotations are not suitability judgments')
 if not t['direction_publications.csv']['human_review_status'].eq('unreviewed').all() or not t['direction_publications.csv']['relationship_status'].eq('candidate_unverified').all():raise ValueError('unexpected evidence review status')
 lookup=t['publications.csv'].set_index('openalex_id')
 for _,row in t['direction_publications.csv'].iterrows():
  work=lookup.loc[row['openalex_id']]
  if any(row[k]!=work[k] for k in ('title','doi','year','abstract','identity_review_required','identity_clusters_json')):raise ValueError(f"direction publication metadata mismatch: {row['openalex_id']}")


def load_model_views(directory):
 """Read generated views losslessly, including literal strings such as 'NA'."""
 from researchpath.data import PROFILE_COLS,DIRECTION_COLS
 directory=Path(directory)
 with (directory/'model_data_manifest.json').open(encoding='utf-8-sig') as f:manifest=json.load(f)
 outputs=manifest.get('output_sha256',{})
 frames=[]
 for name,required,key in [('profiles.csv',PROFILE_COLS,'profile_id'),('directions.csv',DIRECTION_COLS,'direction_id')]:
  path=directory/name
  if name not in outputs or sha256(path)!=outputs[name]:raise ValueError(f'{name}: model-view hash mismatch')
  frame=pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
  if not required.issubset(frame.columns):raise ValueError(f'{name}: missing model columns')
  _keys(frame,[key],name);frames.append(frame)
 return tuple(frames)
