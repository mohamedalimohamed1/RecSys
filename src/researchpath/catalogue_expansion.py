"""Task 003 catalogue expansion; candidate relationships are not verified relevance."""
import csv,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path

# Proposals are scoped concepts. Identifiers refer only to records already in normalized pilot.
NEW = [
 ('dir:fault-tolerant-network-on-chip','Fault-tolerant routing in networks-on-chip','Study routing approaches that maintain communication when on-chip links or routers fail.','Fault-aware routing and resilience in networks-on-chip.','General data-centre routing and networks without on-chip fault tolerance.',['computer architecture','network reliability'],['fault-tolerant routing','simulation'],['computer architecture','networking'],['W2135228013'],'fault tolerant routing network on chip'),
 ('dir:distributed-resource-reservation','Resource reservation for distributed computing','Study scheduling and reservation of resources across multiple distributed computing sites.','Advance reservations and resource allocation in distributed or grid computing.','Single-machine job scheduling without distributed resource allocation.',['distributed systems','resource scheduling'],['resource reservation','scheduling'],['distributed systems','optimization'],['W2983206570','W1569407066'],'distributed computing advance reservation resource scheduling'),
 ('dir:context-aware-sensor-assisted-living','Context-aware sensing for assisted living','Study how sensor-network observations support context-aware assisted-living applications.','Sensor-based context inference in assisted living.','Generic sensor hardware without assisted-living context.',['wireless sensor networks','ambient intelligence'],['sensor networks','context reasoning'],['embedded systems','data processing'],['W1992845795'],'wireless sensor network context aware assisted living'),
 ('dir:robot-swarm-construction','Cooperative construction by robot swarms','Study local coordination mechanisms enabling multiple robots to construct shared structures.','Multi-robot coordination for physical construction or assembly.','Single-robot manipulation without cooperative construction.',['robotics','distributed coordination'],['multi-robot control','distributed algorithms'],['robotics','control'],['W176968130'],'robot swarm collective construction autonomous robots'),
 ('dir:privacy-set-valued-data','Privacy-preserving publication of set-valued data','Study anonymization methods for datasets containing sets of items per record.','Anonymization or disclosure control for set-valued data.','Privacy of federated learning and unrelated encryption protocols.',['data privacy','data management'],['data anonymization','disclosure risk'],['databases','privacy'],['W2100410990'],'privacy anonymization set valued data'),
]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def validate(dirs,works,edges):
 ds=[r['direction_id'] for r in dirs];ws=[r['openalex_id'] for r in works];pairs=[(r['direction_id'],r['openalex_id']) for r in edges]
 if any(not x for x in ds+ws) or len(ds)!=len(set(ds)) or len(ws)!=len(set(ws)) or len(pairs)!=len(set(pairs)):raise ValueError('blank or duplicate identifiers')
 for d in dirs:
  for key in ('title','description','inclusion_criteria','exclusion_criteria','origin_note'):
   if not d.get(key):raise ValueError('missing direction field '+key)
  for key in ('research_area_tags_json','methods_json','prerequisite_skills_json'):
   if not isinstance(json.loads(d[key]),list):raise ValueError('invalid JSON array '+key)
  if d['proposal_status']!='proposed' or d['human_review_status']!='unreviewed':raise ValueError('unexpected review status')
 for w in works:
  if not w['title'] or not w['source_dataset'] or not w['source_record_path']:raise ValueError('missing publication provenance or title')
  if w['year'] and (not w['year'].isascii() or not w['year'].isdigit()):raise ValueError('invalid publication year')
 for e in edges:
  if e['direction_id'] not in ds or e['openalex_id'] not in ws:raise ValueError('orphan edge')
  if e['relationship_status']!='candidate_unverified' or e['human_review_status']!='unreviewed' or e['association_method'] not in ('existing_candidate','title_abstract_screen','keyword_search_candidate'):raise ValueError('invalid relationship status')
  if not e['evidence_note'] or e['evidence_basis'] not in ('abstract','title_only','search_result'):raise ValueError('invalid candidate evidence')
 return True

def build(prior_dirs,prior_edges,source_works,results):
 dirs=[];workmap={w['work_id']:w for w in source_works}; works={}; edges=[]
 for d in prior_dirs:
  dirs.append({**d,'human_review_status':'unreviewed','catalogue_version':'pilot-v1','origin_type':'task_002_a_candidate'})
 def add_work(w):
  wid=w.get('work_id') or w.get('openalex_id')
  if wid not in works:
   works[wid]={'openalex_id':wid,'title':w.get('title',''),'doi':w.get('doi',''),'year':str(w.get('year','') or ''),'abstract':w.get('abstract',''),'source_dataset':'OpenAlex','retrieved_at_utc':w.get('retrieved_at',''),'source_record_path':w.get('source_record_path','data/processed/normalized_pilot/publications.csv'),'source_record_role':w.get('work_role','new_openalex_search'),'metadata_status':'source_reported_unverified','is_retracted':str(w.get('is_retracted',''))}
 def edge(did,wid,method,note,basis,query=''):
  edges.append({'direction_id':did,'openalex_id':wid,'association_method':method,'evidence_basis':basis,'evidence_note':note,'discovery_query':query,'relationship_status':'candidate_unverified','human_review_status':'unreviewed'})
 for e in prior_edges:
  w=workmap[e['openalex_id']];add_work(w);edge(e['direction_id'],e['openalex_id'],'existing_candidate',e['support_note'],e['evidence_basis'],e['source_discovery_query'])
 for did,title,desc,inc,exc,tags,methods,skills,ids,query in NEW:
  dirs.append({'direction_id':did,'title':title,'description':desc,'inclusion_criteria':inc,'exclusion_criteria':exc,'research_area_tags_json':json.dumps(tags,ensure_ascii=False),'methods_json':json.dumps(methods,ensure_ascii=False),'prerequisite_skills_json':json.dumps(skills,ensure_ascii=False),'proposal_status':'proposed','evidence_status':'evidence_insufficient','origin_note':'Agent proposal from existing OAG/OpenAlex publication metadata; not researcher attributes.','human_review_status':'unreviewed','catalogue_version':'pilot-v1','origin_type':'task_003_local_source'})
  for short in ids:
   wid='https://openalex.org/'+short;w=workmap[wid];add_work(w);edge(did,wid,'title_abstract_screen','Source title and available abstract indicate a possible connection; significance and relevance remain unverified.','abstract' if w['abstract'].strip() else 'title_only')
  for w in results.get(did,[]):
   if not w.get('openalex_id') or not w.get('title') or w.get('is_retracted')=='True':continue
   wid=w['openalex_id']; add_work(w)
   if not any(x['direction_id']==did and x['openalex_id']==wid for x in edges):edge(did,wid,'keyword_search_candidate','Returned by the recorded search query; relevance has not been assessed.','search_result',query)
 dirs.sort(key=lambda x:x['direction_id']);edges.sort(key=lambda x:(x['direction_id'],x['openalex_id']));works=sorted(works.values(),key=lambda x:x['openalex_id'])
 validate(dirs,works,edges);return dirs,works,edges

def coverage(dirs,works,edges):
 counts=Counter(e['direction_id'] for e in edges); screened=Counter(e['direction_id'] for e in edges if e['evidence_basis'] in ('abstract','title_only'))
 return [{'direction_id':d['direction_id'],'title':d['title'],'candidate_work_count':counts[d['direction_id']],'screened_metadata_candidates':screened[d['direction_id']],'search_only_candidates':counts[d['direction_id']]-screened[d['direction_id']],'coverage_status':'at_least_two_candidates_unverified' if screened[d['direction_id']]>=2 else 'provisional_evidence_gap','human_reviewed_edges':0,'notes':'Candidate counts do not establish relevance, independent works, or adequacy.'} for d in dirs]
