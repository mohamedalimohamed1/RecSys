"""Model-facing direction text and source-provenance projection."""
import json
import pandas as pd
from researchpath.data import profile_text, direction_text
from .evidence import default_supporting_evidence

FIELDS=('direction_id','title','description','methods','skills','topics','supporting_works','supporting_works_status','supporting_works_json','inclusion_criteria','exclusion_criteria','proposal_status','evidence_status','human_review_status','catalogue_version','origin_type','origin_note','research_area_tags_json','methods_json','prerequisite_skills_json','field_provenance_json')

def _clean_text(row, fields):
 return pd.Series({key: '' if pd.isna(row.get(key)) else str(row.get(key)) for key in fields})

def profile_model_text(row):
 return profile_text(_clean_text(row, ('background','interests','skills','previous_projects','preferences')))

def direction_model_text(row):
 return direction_text(_clean_text(row, ('title','description','methods','skills','topics')))

def model_directions(table, evidence=None):
 rows=[]
 selected=default_supporting_evidence(evidence) if evidence is not None else None
 for source in sorted(table.to_dict('records'),key=lambda x:x['direction_id']):
  tags={name:json.loads(source[field]) for name,field in [('methods','methods_json'),('skills','prerequisite_skills_json'),('topics','research_area_tags_json')]}
  for key,values in tags.items():
   if any(';' in value for value in values):raise ValueError(f"{source['direction_id']}: {key} contains model tag delimiter")
  row={k:source[k] for k in FIELDS if k in source}
  row.update({key:'; '.join(values) for key,values in tags.items()})
  links=[] if selected is None else selected[selected['direction_id']==source['direction_id']].to_dict('records')
  row['supporting_works']='; '.join(link['openalex_id'] for link in links)
  row['supporting_works_status']='machine_screened_unverified' if links else 'none'
  row['supporting_works_json']=json.dumps(links,ensure_ascii=False,sort_keys=True,separators=(',',':'))
  row['field_provenance_json']=json.dumps({'title':'research_directions.csv:title','description':'research_directions.csv:description','methods':'research_directions.csv:methods_json (candidate descriptors)','skills':'research_directions.csv:prerequisite_skills_json (candidate descriptors)','topics':'research_directions.csv:research_area_tags_json (candidate descriptors)','supporting_works':'direction_publications.csv: direct candidates without identity flag; machine screened and unverified'},sort_keys=True,separators=(',',':'))
  rows.append(row)
 return pd.DataFrame(rows,columns=FIELDS)
