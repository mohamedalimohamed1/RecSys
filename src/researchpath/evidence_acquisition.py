"""Task 005: planning, merging, identity checks and immutable screening lineage."""
import csv,hashlib,json,re,unicodedata
from collections import Counter,defaultdict
from pathlib import Path
from researchpath.evidence_screening import classify,identities,aggregate,VERSION

VARIANTS={
'dir:context-aware-sensor-assisted-living':['context aware wireless sensor network assisted living elderly monitoring','context aware sensor network ambient assisted living activity recognition'],
'dir:distributed-resource-reservation':['distributed computing advance reservation grid resource scheduling','cloud computing advance reservation distributed resource scheduling'],
'dir:federated-threat-detection':['federated learning intrusion detection network distributed','federated learning malware detection distributed cybersecurity'],
'dir:multimodal-remote-classification':['multimodal fusion remote sensing classification hyperspectral lidar','multimodal remote sensing land cover classification feature fusion'],
'dir:multimodal-remote-registration':['multimodal remote sensing image registration alignment','multimodal remote sensing optical SAR image registration'],
'dir:multimodal-remote-segmentation':['multimodal remote sensing semantic segmentation fusion lidar','remote sensing multimodal image semantic segmentation data fusion'],
'dir:security-of-federated-learning':['federated learning poisoning attacks defense aggregation','federated learning model inversion gradient leakage privacy attacks'],
}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def plan(dirs,coverage):
 d={r['direction_id']:r for r in dirs};c={r['direction_id']:r for r in coverage}
 if set(d)!=set(c) or set(VARIANTS)-set(d):raise ValueError('direction/coverage mismatch')
 low=sorted((r for r in coverage if r['machine_coverage_status']!='provisional_candidate_coverage'),key=lambda r:(int(r['independent_direct_candidates']),r['direction_id']))
 if len(low)>7:raise ValueError('more than seven priority directions; adjust plan rather than exceed 14 searches')
 rows=[]
 for r in low:
  did=r['direction_id']
  if did not in VARIANTS:raise ValueError('no explicit search variants for '+did)
  for index,query in enumerate(VARIANTS[did],1):
   rows.append({'query_id':f"q{len(rows)+1:02d}",'direction_id':did,'priority':'gap','prior_coverage_status':r['machine_coverage_status'],'prior_independent_direct':r['independent_direct_candidates'],'search':query,'filter':'from_publication_date:2020-01-01,is_retracted:false','per_page':'20','expected_scope':d[did]['inclusion_criteria'],'exclusion_criteria':d[did]['exclusion_criteria']})
 for r in sorted(coverage,key=lambda x:x['direction_id']):
  if r['machine_coverage_status']=='provisional_candidate_coverage':
   did=r['direction_id'];rows.append({'query_id':'','direction_id':did,'priority':'secondary_not_collected','prior_coverage_status':r['machine_coverage_status'],'prior_independent_direct':r['independent_direct_candidates'],'search':'','filter':'','per_page':'','expected_scope':d[did]['inclusion_criteria'],'exclusion_criteria':d[did]['exclusion_criteria']})
 return rows

def normalize_doi(value):return re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)','',value.strip(),flags=re.I).lower()

def build(dirs,oldworks,oldrows,responses):
 workmap={w['openalex_id']:dict(w) for w in oldworks}; original_ids=set(workmap); pairs={(r['direction_id'],r['openalex_id']) for r in oldrows};newlinks=[];news=[]; cap_skipped=set(); discovery=[]
 for req,obj in responses:
  for r in obj['results']:
   wid=r.get('id') or '';title=r.get('title') or ''
   if not re.fullmatch(r'https://openalex\.org/W\d+',wid) or not title.strip():continue
   if wid not in workmap:
    if len(news)>=150:cap_skipped.add(wid);continue
    from openalex_integration_pilot import unroll_abstract
    work={'openalex_id':wid,'title':title,'doi':r.get('doi') or '', 'year':str(r.get('publication_year') or ''),'abstract':unroll_abstract(r.get('abstract_inverted_index')),'source_dataset':'OpenAlex','retrieved_at_utc':req['retrieved_at_utc'],'source_record_path':req['cache_path'],'source_record_role':'new_openalex_task005','metadata_status':'source_reported_unverified','is_retracted':'' if r.get('is_retracted') is None else str(r['is_retracted']),'publication_date':r.get('publication_date') or '', 'work_type':r.get('type') or '', 'topics_json':json.dumps(r.get('topics') or [],ensure_ascii=False), 'authorships_json':json.dumps(r.get('authorships') or [],ensure_ascii=False), 'primary_location_json':json.dumps(r.get('primary_location'),ensure_ascii=False)}
    workmap[wid]=work;news.append(work)
   discovery.append({'query_id':req['query_id'],'direction_id':req['direction_id'],'openalex_id':wid,'already_in_task004':'true' if wid in original_ids else 'false'})
   pair=(req['direction_id'],wid)
   if pair not in pairs:
    pairs.add(pair);newlinks.append({'direction_id':req['direction_id'],'openalex_id':wid,'association_method':'keyword_search_candidate','evidence_basis':'search_result','evidence_note':'OpenAlex search result; relevance is machine-screened, not verified.','discovery_query':req['search'],'discovery_query_id':req['query_id'],'relationship_status':'candidate_unverified','human_review_status':'unreviewed'})
 works=sorted(workmap.values(),key=lambda w:w['openalex_id']);issues,identity=identities(works)
 # DOI normalization is only for comparison; preserve all source DOI strings.
 doi_groups=defaultdict(list)
 for w in works:
  if normalize_doi(w['doi']):doi_groups[normalize_doi(w['doi'])].append(w['openalex_id'])
 extra={}
 for doi,ids in sorted(doi_groups.items()):
  if len(ids)>1:
   cid='normalized_doi:'+hashlib.sha256(doi.encode()).hexdigest()[:16]
   for wid in ids:extra.setdefault(wid,[]).append(cid)
 byid={w['openalex_id']:w for w in works};out=[]
 for old in oldrows:
  row=dict(old);row['source_task']='task004';row['source_row_id']=old['direction_id']+'|'+old['openalex_id'];row['discovery_query_id']='';row['previous_machine_evidence_status']=old['machine_evidence_status'];row['previous_screening_rule_version']=old['screening_rule_version'];row['current_identity_review_required']='true' if issues[old['openalex_id']] or extra.get(old['openalex_id']) else 'false';out.append(row)
 for e in newlinks:
  w=byid[e['openalex_id']];status,typ,reason,excerpt,field,hits=classify(e['direction_id'],w['title'],w['abstract'])
  row={**e,**{k:w[k] for k in ('doi','title','year','abstract','source_dataset','source_record_path','source_record_role','retrieved_at_utc','metadata_status')},'machine_evidence_status':status,'evidence_type':typ,'machine_reason':reason,'evidence_excerpt':excerpt,'evidence_field':field,'matched_text_json':hits,'screening_rule_version':VERSION,'identity_review_required':'true' if issues[w['openalex_id']] else 'false','identity_clusters_json':json.dumps(sorted(issues[w['openalex_id']])),'source_task':'task005','source_row_id':e['direction_id']+'|'+e['openalex_id'],'previous_machine_evidence_status':'','previous_screening_rule_version':'','current_identity_review_required':'true' if issues[w['openalex_id']] or extra.get(w['openalex_id']) else 'false'};out.append(row)
 # Preserve all prior fields; current identities may change after adding works.
 for row in out:
  row['current_identity_clusters_json']=json.dumps(sorted(set(issues[row['openalex_id']]+extra.get(row['openalex_id'],[]))))
  row['current_retraction_status']=byid[row['openalex_id']]['is_retracted']
  if row['evidence_excerpt'] and row['evidence_excerpt'] not in row[row['evidence_field']]:raise ValueError('non-verbatim excerpt')
 known={r['openalex_id']:r for r in identity}
 for wid,clusters in extra.items():
  w=byid[wid]
  if wid not in known:
   row={'openalex_id':wid,'title':w['title'],'doi':w['doi'],'year':w['year'],'identity_clusters_json':'[]','issue_types_json':'[]','identity_status':'identity_review_required','source_record_path':w['source_record_path'],'human_review_status':'unreviewed'};identity.append(row);known[wid]=row
  row=known[wid];row['identity_clusters_json']=json.dumps(sorted(set(json.loads(row['identity_clusters_json'])+clusters)));row['identity_status']='identity_review_required'
 for row in identity:row['normalized_doi']=normalize_doi(row['doi'])
 out.sort(key=lambda x:(x['direction_id'],x['openalex_id']));newlinks.sort(key=lambda x:(x['direction_id'],x['openalex_id']));news.sort(key=lambda x:x['openalex_id']);identity.sort(key=lambda x:x['openalex_id'])
 if len({(r['direction_id'],r['openalex_id']) for r in out})!=len(out) or any(r['direction_id'] not in {d['direction_id'] for d in dirs} or r['openalex_id'] not in byid for r in out):raise ValueError('invalid edge')
 return works,news,newlinks,out,identity,discovery,len(cap_skipped)

def coverage(dirs,rows,before):
 base={x['direction_id']:x for x in before};result=[]
 for d in sorted(dirs,key=lambda x:x['direction_id']):
  rr=[x for x in rows if x['direction_id']==d['direction_id']];ct=Counter(x['machine_evidence_status'] for x in rr)
  usable=[x for x in rr if x['machine_evidence_status']=='direct_candidate' and x['current_identity_review_required']=='false' and x['current_retraction_status'].casefold() not in ('true','1') and x['evidence_type']=='abstract']
  abs_count=len(usable);old=base[d['direction_id']];status='provisional_candidate_coverage' if len(usable)>=3 and abs_count>=2 else ('blocked_by_identity_or_metadata' if any(x['current_identity_review_required']=='true' for x in rr) else 'needs_more_evidence')
  result.append({'direction_id':d['direction_id'],'title':d['title'],'before_candidates':old['source_candidates'],'after_candidates':len(rr),'before_independent_direct':old['independent_direct_candidates'],'after_provisional_independent_direct':len(usable),'before_coverage_status':old['machine_coverage_status'],'after_coverage_status':status,'direct_candidates':ct['direct_candidate'],'background_candidates':ct['background_candidate'],'off_topic':ct['off_topic'],'insufficient_evidence':ct['insufficient_evidence'],'abstract_backed_direct_usable':abs_count,'identity_flagged':sum(x['current_identity_review_required']=='true' for x in rr),'retraction_flagged':sum(x['current_retraction_status'].casefold() in ('true','1') for x in rr),'retraction_unknown':sum(x['current_retraction_status'].casefold() not in ('true','1','false','0') for x in rr),'note':'Machine proxy only; independence, relevance and bibliographic metadata remain unverified.'})
 return result
