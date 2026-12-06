"""Transparent lexical evidence triage; outputs are machine proposals, not judgments."""
import csv,hashlib,json,re,unicodedata
from collections import Counter,defaultdict
from pathlib import Path
VERSION='task004-lexical-v1'
# Each direct rule requires every group; alternatives within a group use regex OR.
RULES={
 'dir:context-aware-sensor-assisted-living':([r'wireless sensor|\bwsn\b|sensor network',r'assisted living|aging in place|ageing in place|elderly|older (?:people|adults)|home monitoring',r'context.aware|contextual|context.reason|context inference'],[r'honeypot|threats for ambient|security of wireless sensor'],r'wireless sensor|sensor network|assisted living'),
 'dir:distributed-resource-reservation':([r'distributed computing|distributed systems|\bcomputational grid\b|cloud (?:computing|services|resources)|\bgrid computing\b',r'resource',r'reservation|reservations|reserving'],[],r'distributed|cloud|grid'),
 'dir:fault-tolerant-network-on-chip':([r'network.on.chip|networks.on.chip|network on chip|on.chip networks|\bnoc\b',r'fault.toleran|fault.aware|faulty|fault nodes',r'rout(?:ing|e)'],[],r'network.on.chip|network on chip|\bnoc\b'),
 'dir:federated-threat-detection':([r'federated learning|federated model|federated training',r'intrusion detection|malware|threat detection|cyberattack'],[],r'federated learning|cybersecurity'),
 'dir:multimodal-remote-classification':([r'multimodal|multi.modal',r'remote.sensing',r'classification|land.cover classification',r'fusion|fus(?:e|ed|ing)'],[],r'remote.sensing'),
 'dir:multimodal-remote-registration':([r'multimodal|multi.modal',r'remote.sensing',r'registration|align(?:ment|ing)',r'fusion|fus(?:e|ed|ing)'],[],r'remote.sensing'),
 'dir:multimodal-remote-segmentation':([r'multimodal|multi.modal',r'remote.sensing',r'segment(?:ation|ing)',r'fusion|fus(?:e|ed|ing)'],[],r'remote.sensing'),
 'dir:privacy-set-valued-data':([r'set.valued|set valued',r'anonymi[sz]|disassociation|disclosure control',r'data|datasets'],[r'anonymizing data for privacy.preserving federated learning'],r'anonymi[sz]|privacy'),
 'dir:robot-swarm-construction':([r'swarm|multi.robot|multiple robots',r'robot',r'construct(?:ion|ing)|assembl(?:e|y|ing)|building patterned structures'],[],r'swarm|robot'),
 'dir:security-of-federated-learning':([r'federated learning|federated training',r'poisoning|model inversion|inference attack|vulnerabilit|malicious agent|gradient leakage'],[],r'federated learning|cybersecurity'),
 'dir:xai-network-ids':([r'network intrusion|intrusion detection|\bnids\b',r'explainab|interpretabil|\bshap\b|\blime\b'],[],r'intrusion detection|network intrusion'),
}
SURVEY=re.compile(r'\bsurvey\b|\breview\b|\boverview\b|\brecent advances\b|\bpast, present, and future\b|\bconcepts, challenges, and future directions\b',re.I)
def filehash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_csv(path,required):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:
  r=csv.DictReader(f); missing=set(required)-set(r.fieldnames or [])
  if missing:raise ValueError(f'{path}: missing columns {sorted(missing)}')
  return list(r)
def validate(dirs,works,edges):
 ids=[x['direction_id'] for x in dirs];wids=[x['openalex_id'] for x in works];pairs=[(x['direction_id'],x['openalex_id']) for x in edges]
 if any(not x for x in ids+wids) or len(ids)!=len(set(ids)) or len(wids)!=len(set(wids)) or len(pairs)!=len(set(pairs)):raise ValueError('duplicate or empty primary keys')
 if set(ids)!=set(RULES):raise ValueError('direction IDs differ from documented rule set')
 for e in edges:
  if e['direction_id'] not in ids or e['openalex_id'] not in wids:raise ValueError('orphan candidate edge')
  if e['relationship_status']!='candidate_unverified' or e['human_review_status']!='unreviewed':raise ValueError('unexpected source status')

def identities(works):
 titlegroups=defaultdict(list);doigroups=defaultdict(list)
 for w in works:
  title=unicodedata.normalize('NFKC',w['title']).casefold();title=' '.join(title.split())
  if title:titlegroups[title].append(w['openalex_id'])
  if w['doi'].strip():doigroups[w['doi'].strip().casefold()].append(w['openalex_id'])
 issues=defaultdict(list); rows=[]
 for typ,groups in [('same_title',titlegroups),('same_doi',doigroups)]:
  for value,ids in sorted(groups.items()):
   if len(ids)>1:
    cluster=typ+':'+hashlib.sha256(value.encode('utf-8')).hexdigest()[:16]
    for wid in sorted(ids):issues[wid].append(cluster)
 for w in sorted(works,key=lambda x:x['openalex_id']):
  wid=w['openalex_id']; reasons=[]
  if issues[wid]:reasons.append('possible_duplicate_cluster')
  if not w['doi'].strip():reasons.append('missing_doi')
  if not w['year'].strip():reasons.append('missing_year')
  if not w['abstract'].strip():reasons.append('missing_abstract')
  if reasons:rows.append({'openalex_id':wid,'title':w['title'],'doi':w['doi'],'year':w['year'],'identity_clusters_json':json.dumps(sorted(issues[wid])),'issue_types_json':json.dumps(reasons),'identity_status':'identity_review_required' if issues[wid] else 'metadata_missing_review','source_record_path':w['source_record_path'],'human_review_status':'unreviewed'})
 return issues,rows

def classify(did,title,abstract):
 groups,off,broad=RULES[did]; title=title or '';abstract=abstract or ''
 typ='abstract' if abstract.strip() else ('title_only' if title.strip() else 'missing')
 if typ=='missing':return 'insufficient_evidence',typ,'No title or abstract.','','','[]'
 # Exclusions are explicit title-only mismatch checks; no implicit negative from absence.
 for pattern in off:
  m=re.search(pattern,title,re.I)
  if m:return 'off_topic',typ,'Title matches explicit scope-exclusion rule: '+pattern,m.group(),'title',json.dumps([{'field':'title','text':m.group()}],ensure_ascii=False)
 hits=[]
 for pattern in groups:
  mt=re.search(pattern,title,re.I);ma=re.search(pattern,abstract,re.I)
  m=ma or mt
  if m:hits.append({'pattern':pattern,'field':'abstract' if ma else 'title','text':m.group()})
 if SURVEY.search(title) and re.search(broad,title+' '+abstract,re.I):
  m=SURVEY.search(title);return 'background_candidate',typ,'Survey or review title; not treated as direct primary evidence.',m.group(),'title',json.dumps(hits,ensure_ascii=False)
 if did=='dir:robot-swarm-construction' and len(hits)==len(groups) and not (re.search(r'swarm|collective robotic|multi.robot',title,re.I) and re.search(r'construct|assembl|building',title,re.I)):
  hit=hits[0];return 'background_candidate',typ,'Robot and construction terms occur but their relation is unclear in the title.',hit['text'],hit['field'],json.dumps(hits,ensure_ascii=False)
 if len(hits)==len(groups) and typ=='abstract' and any(hit['field']=='abstract' for hit in hits):
  hit=hits[-1];return 'direct_candidate',typ,'All direction-specific lexical groups matched; automated and unverified.',hit['text'],hit['field'],json.dumps(hits,ensure_ascii=False)
 if re.search(broad,title+' '+abstract,re.I) and len(hits)>0 and typ=='abstract':
  hit=hits[0];return 'background_candidate',typ,f'Only {len(hits)} of {len(groups)} scope groups matched; direct support not established.',hit['text'],hit['field'],json.dumps(hits,ensure_ascii=False)
 return 'insufficient_evidence',typ,f'{len(hits)} of {len(groups)} scope groups matched; title-only or ambiguous material.', '', '',json.dumps(hits,ensure_ascii=False)

def screen(dirs,works,edges):
 validate(dirs,works,edges);wm={w['openalex_id']:w for w in works};issues,queue=identities(works);out=[]
 for e in sorted(edges,key=lambda x:(x['direction_id'],x['openalex_id'])):
  w=wm[e['openalex_id']];status,typ,reason,excerpt,field,hits=classify(e['direction_id'],w['title'],w['abstract'])
  row={**e,'doi':w['doi'],'title':w['title'],'year':w['year'],'abstract':w['abstract'],'source_dataset':w['source_dataset'],'source_record_path':w['source_record_path'],'source_record_role':w['source_record_role'],'retrieved_at_utc':w['retrieved_at_utc'],'metadata_status':w['metadata_status'],'machine_evidence_status':status,'evidence_type':typ,'machine_reason':reason,'evidence_excerpt':excerpt,'evidence_field':field,'matched_text_json':hits,'screening_rule_version':VERSION,'identity_review_required':'true' if issues[w['openalex_id']] else 'false','identity_clusters_json':json.dumps(sorted(issues[w['openalex_id']]))}
  out.append(row)
 return out,queue

def aggregate(dirs,rows):
 out=[]
 for d in sorted(dirs,key=lambda x:x['direction_id']):
  r=[x for x in rows if x['direction_id']==d['direction_id']];counts=Counter(x['machine_evidence_status'] for x in r);ind=[x for x in r if x['machine_evidence_status']=='direct_candidate' and x['identity_review_required']=='false'];abstract=sum(x['evidence_type']=='abstract' for x in ind)
  status='provisional_candidate_coverage' if len(ind)>=3 and abstract>=2 else ('blocked_by_identity_or_metadata' if any(x['identity_review_required']=='true' for x in r) and len(ind)<3 else 'needs_more_evidence')
  out.append({'direction_id':d['direction_id'],'title':d['title'],'source_candidates':len(r),'screened_candidates':len(r),'direct_candidates':counts['direct_candidate'],'background_candidates':counts['background_candidate'],'off_topic':counts['off_topic'],'insufficient_evidence':counts['insufficient_evidence'],'identity_review_cases':sum(x['identity_review_required']=='true' for x in r),'abstract_backed':sum(x['evidence_type']=='abstract' for x in r),'title_only':sum(x['evidence_type']=='title_only' for x in r),'missing_text':sum(x['evidence_type']=='missing' for x in r),'distinct_openalex_ids':len({x['openalex_id'] for x in r}),'doi_present':sum(bool(x['doi'].strip()) for x in r),'duplicate_title_clusters':len({c for x in r for c in json.loads(x['identity_clusters_json']) if c.startswith('same_title:')}),'independent_direct_candidates':len(ind),'independent_abstract_direct':abstract,'machine_coverage_status':status,'gap_note':'Automated lexical gate only; inspect relevance and identity; >=3 independent direct candidates including >=2 abstracts is not proof of adequacy.'})
 return out
