"""Consolidate source-faithful research data without altering source records."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:
  reader=csv.DictReader(f)
  if not reader.fieldnames or len(reader.fieldnames)!=len(set(reader.fieldnames)):raise ValueError(f'{path}: missing or duplicate headers')
  return list(reader),reader.fieldnames

def unique(rows,keys,label):
 seen=set()
 for row in rows:
  key=tuple(row[k] for k in keys)
  if any(not v.strip() for v in key) or key in seen:raise ValueError(f'{label}: empty or duplicate key {key!r}')
  seen.add(key)
 return seen

def consolidate(scholars,interests,authorship,normalized,catalogue,directions,edges,pending,identity):
 sids={x[0] for x in unique(scholars,['scholar_id'],'researchers')};unique(interests,['scholar_id','interest_label_original'],'interest edges');unique(authorship,['scholar_id','openalex_id'],'researcher publications');unique(normalized,['work_id'],'normalized works');unique(catalogue,['openalex_id'],'catalogue works');dids={x[0] for x in unique(directions,['direction_id'],'directions')};unique(edges,['direction_id','openalex_id'],'direction works')
 if any(x['scholar_id'] not in sids for x in interests+authorship):raise ValueError('orphan researcher relationship')
 if any(x['match_status']!='accepted_automatic' for x in authorship):raise ValueError('unexpected author match status')
 if any(x['is_future_thesis_suitability_judgment'].lower() not in ('false','0') for x in interests):raise ValueError('unexpected interest suitability flag')
 n={w['work_id']:w for w in normalized};c={w['openalex_id']:w for w in catalogue};ids=set(n)|set(c)
 if any(w['openalex_id']!=w['work_id'] for w in normalized):raise ValueError('normalized OpenAlex key mismatch')
 if any(x['openalex_id'] not in ids for x in authorship):raise ValueError('orphan author publication')
 if any(x['direction_id'] not in dids or x['openalex_id'] not in ids for x in edges):raise ValueError('orphan direction publication')
 for row in edges:
  if row['relationship_status']!='candidate_unverified' or row['human_review_status']!='unreviewed':raise ValueError('unexpected machine review status')
  work=c.get(row['openalex_id'])
  if not work or any(row[k]!=work[k] for k in ('title','doi','year','abstract')):raise ValueError('screened edge metadata differs from catalogue publication')
 for wid in set(n)&set(c):
  if any(n[wid][field]!=c[wid][field] for field in ('title','doi','year','abstract')):raise ValueError(f'conflicting shared publication metadata {wid}')
 flags={r['openalex_id']:r for r in identity}
 unique(identity,['openalex_id'],'identity queue')
 if any(x not in ids for x in flags):raise ValueError('orphan identity record')
 works=[]
 for wid in sorted(ids):
  a=n.get(wid);b=c.get(wid);src=a or b;issue=flags.get(wid,{})
  works.append({'openalex_id':wid,'title':src['title'],'doi':src['doi'],'year':src['year'],'abstract':src['abstract'],'source_datasets_json':json.dumps([x for x,p in [('normalized_pilot',a),('direction_catalogue_expansion_v1',b)] if p],ensure_ascii=False),'identity_review_required':'true' if issue.get('identity_status')=='identity_review_required' else 'false','identity_clusters_json':issue.get('identity_clusters_json','[]'),'normalized_source_json':json.dumps(a,ensure_ascii=False,sort_keys=True) if a else '', 'catalogue_source_json':json.dumps(b,ensure_ascii=False,sort_keys=True) if b else ''})
 for edge in edges:
  issue=flags.get(edge['openalex_id'],{})
  if edge['identity_review_required']!=('true' if issue.get('identity_status')=='identity_review_required' else 'false'):raise ValueError('edge identity flag disagreement')
 return {'researchers.csv':sorted(scholars,key=lambda r:r['scholar_id']),'research_interests.csv':sorted(interests,key=lambda r:(r['scholar_id'],r['interest_label_original'])),'researcher_publications.csv':sorted(authorship,key=lambda r:(r['scholar_id'],r['openalex_id'])),'publications.csv':works,'research_directions.csv':sorted(directions,key=lambda r:r['direction_id']),'direction_publications.csv':sorted(edges,key=lambda r:(r['direction_id'],r['openalex_id'])),'pending_match_review.csv':sorted(pending,key=lambda r:r['sample_id']),'publication_identity_review.csv':sorted(identity,key=lambda r:r['openalex_id'])}
