"""Build source-aware OAG and explicitly self-reported researcher profiles."""
import json
from collections import defaultdict
import pandas as pd

MODEL_FIELDS=('profile_id','background','interests','skills','previous_projects','preferences')
LIST_FIELDS={'interests','skills','previous_projects','preferences'}
EXTRA_FIELDS=('profile_source','field_provenance_json','interest_annotations_json','researcher_publications_json')

def _json(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def _text(value,field):
 if value is None:return ''
 if isinstance(value,str):return value
 if field in LIST_FIELDS and isinstance(value,list):
  if any(not isinstance(v,str) for v in value):raise ValueError(f'{field}: list entries must be strings')
  if any(';' in v for v in value):raise ValueError(f'{field}: list entries cannot contain semicolons in the current model interface')
  return '; '.join(value)
 raise ValueError(f'{field}: expected string'+(' or list of strings' if field in LIST_FIELDS else ''))

def user_profile(record):
 if not isinstance(record,dict):raise ValueError('user profile must be an object')
 unknown=set(record)-set(MODEL_FIELDS)
 if unknown:raise ValueError(f'unknown profile fields: {sorted(unknown)}')
 row={field:_text(record.get(field),field) for field in MODEL_FIELDS}
 if not row['profile_id'].strip():raise ValueError('profile_id is required')
 provenance={field:('user_self_reported' if field in record and row[field] else 'not_provided') for field in MODEL_FIELDS}
 row.update(profile_source='user_self_reported',field_provenance_json=_json(provenance),interest_annotations_json='[]',researcher_publications_json='[]')
 return row

def oag_profiles(tables):
 interests=defaultdict(list);histories=defaultdict(list)
 for row in tables['research_interests.csv'].to_dict('records'):interests[row['scholar_id']].append(row)
 for row in tables['researcher_publications.csv'].to_dict('records'):histories[row['scholar_id']].append(row)
 rows=[]
 for scholar in sorted(tables['researchers.csv'].to_dict('records'),key=lambda x:x['scholar_id']):
  sid=scholar['scholar_id'];annotations=sorted(interests[sid],key=lambda x:x['interest_label_original']);history=sorted(histories[sid],key=lambda x:x['openalex_id'])
  labels=[x['interest_label_original'] for x in annotations]
  if any(';' in x for x in labels):raise ValueError(f'{sid}: interest label contains model tag delimiter')
  row={'profile_id':sid,'background':'','interests':'; '.join(labels),'skills':'','previous_projects':'','preferences':'','profile_source':'OAG-Bench','field_provenance_json':_json({'profile_id':'researchers.csv:scholar_id','background':'not_documented','interests':'research_interests.csv:interest_label_original','skills':'not_documented','previous_projects':'not_documented','preferences':'not_documented','researcher_publications':'researcher_publications.csv; accepted_automatic, not independently verified'}),'interest_annotations_json':_json(annotations),'researcher_publications_json':_json(history)}
  rows.append(row)
 return pd.DataFrame(rows,columns=[*MODEL_FIELDS,*EXTRA_FIELDS])

def append_user_profiles(oag,records):
 rows=[user_profile(r) for r in records]; users=pd.DataFrame(rows,columns=[*MODEL_FIELDS,*EXTRA_FIELDS]);combined=pd.concat([oag,users],ignore_index=True)
 if combined['profile_id'].duplicated().any():raise ValueError('duplicate profile_id across source and user profiles')
 return combined.sort_values('profile_id',kind='stable').reset_index(drop=True)
