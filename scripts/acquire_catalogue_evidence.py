#!/usr/bin/env python3
"""Task 005 acquisition: --prepare, --collect (opt-in), --build (offline)."""
import argparse,csv,json,sys,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from http.client import RemoteDisconnected
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from researchpath.evidence_acquisition import read,sha,plan,build,coverage
from researchpath.evidence_screening import VERSION
CAT=ROOT/'data/processed/direction_catalogue_expansion_v1';OLD=ROOT/'data/processed/catalogue_evidence_screen_v1';CACHE=ROOT/'data/collected/openalex_task005'
FIELDS='id,title,doi,publication_year,publication_date,type,abstract_inverted_index,topics,authorships,primary_location,is_retracted'

def write(path,rows,fields=None):
 if not rows and not fields:raise ValueError('empty table requires schema')
 with path.open('w',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]));writer.writeheader();writer.writerows(rows)
def utc():return datetime.now(timezone.utc).isoformat()
def verify():
 paths={}
 for folder,name,sections in [(CAT,'manifest.json',['input_sha256','cache_sha256','output_sha256']),(OLD,'screening_manifest.json',['input_sha256','output_sha256'])]:
  p=folder/name;m=json.loads(p.read_text(encoding='utf-8'));paths[p]=sha(p)
  for section in sections:
   for n,h in m[section].items():
    f=folder/n if section=='output_sha256' else ROOT/n
    if not f.is_file() or sha(f)!=h:raise ValueError('Source hash mismatch: '+str(f))
    paths[f]=h
 return paths

def prepare(out):
 hashes=verify();dirs=read(CAT/'directions.csv');cov=read(OLD/'direction_coverage_after_screening.csv');rows=plan(dirs,cov)
 if len(dirs)!=11 or len(read(OLD/'screened_direction_publications.csv'))!=71 or len([x for x in rows if x['query_id']])>14:raise ValueError('Unexpected preflight counts')
 out.mkdir(parents=True,exist_ok=False);write(out/'collection_plan.csv',rows)
 info={'prepared_at_utc':utc(),'plan_sha256':sha(out/'collection_plan.csv'),'source_hashes':{p.relative_to(ROOT).as_posix():h for p,h in hashes.items()},'max_searches':14,'max_results_per_search':20,'max_new_unique_ids':150,'max_searches_per_direction':2,'network_policy':'keyless only; max 1 request/sec; stop on daily budget exhaustion; no paid endpoints'}
 (out/'preflight.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8');print('Prepared',len([x for x in rows if x['query_id']]),'searches for',len({x['direction_id'] for x in rows if x['query_id']}),'directions')

def loadplan(out):
 pre=json.loads((out/'preflight.json').read_text(encoding='utf-8'));p=out/'collection_plan.csv'
 if sha(p)!=pre['plan_sha256']:raise ValueError('Plan changed after preflight')
 for name,h in pre['source_hashes'].items():
  if sha(ROOT/name)!=h:raise ValueError('Source changed: '+name)
 rows=read(p);searches=[x for x in rows if x['query_id']]
 if len(searches)>14 or max(Counter(r['direction_id'] for r in searches).values(),default=0)>2 or any(int(r['per_page'])>20 for r in searches):raise ValueError('collection bounds violated')
 return searches,pre

def validcache(query):
 path=CACHE/(query['query_id']+'.json');mp=CACHE/(query['query_id']+'.meta.json')
 if not path.is_file() and not mp.is_file():return None
 if not path.is_file() or not mp.is_file():raise ValueError('incomplete existing cache for '+query['query_id'])
 meta=json.loads(mp.read_text(encoding='utf-8'));raw=json.loads(path.read_text(encoding='utf-8'))
 if meta['sha256']!=sha(path) or any(meta.get(k)!=query[k] for k in ('query_id','direction_id','search','filter','per_page')) or meta.get('select')!=FIELDS or not isinstance(raw.get('results'),list) or len(raw['results'])>int(query['per_page']):raise ValueError('invalid cache '+query['query_id'])
 return meta,raw

def collect(out):
 rows,_=loadplan(out);CACHE.mkdir(parents=True,exist_ok=True);log=[];attempts=0
 # Rate-limit endpoint is a free status check, not a Works search. No credentials used.
 try:
  with urlopen(Request('https://api.openalex.org/rate-limit',headers={'User-Agent':'RecSys-Task005/1.0'}),timeout=15) as resp:
   budget=json.loads(resp.read());budget_state={'status':'ok','checked_at_utc':utc(),'rate_limit':budget.get('rate_limit',{}),'auth_mode':'keyless'}
 except (HTTPError,URLError,TimeoutError,OSError,ValueError,RemoteDisconnected) as ex:
  budget_state={'status':'unavailable','error_type':type(ex).__name__,'checked_at_utc':utc(),'auth_mode':'keyless'}
 (out/'budget_preflight.json').write_text(json.dumps(budget_state,indent=2)+'\n',encoding='utf-8')
 history=out/'collection_attempt_history.jsonl'
 for q in rows:
  c=validcache(q)
  if c:meta,raw=c;log.append(meta);continue
  params={'search':q['search'],'filter':q['filter'],'per_page':q['per_page'],'page':'1','select':FIELDS};url='https://api.openalex.org/works?'+urlencode(params);raw=None
  for attempt in range(3):
   attempts+=1
   try:
    with urlopen(Request(url,headers={'User-Agent':'RecSys-Task005/1.0'}),timeout=25) as r:
     data=r.read();raw=json.loads(data)
     if not isinstance(raw.get('results'),list):raise ValueError('missing results')
     path=CACHE/(q['query_id']+'.json');path.write_bytes(data)
     meta={'query_id':q['query_id'],'direction_id':q['direction_id'],'search':q['search'],'filter':q['filter'],'per_page':q['per_page'],'select':FIELDS,'status':'success','retrieved_at_utc':utc(),'returned_total':raw.get('meta',{}).get('count'),'results_returned':len(raw['results']),'results_inspected':len(raw['results']),'cache_path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),'http_status':r.status,'credits_used':r.headers.get('X-RateLimit-Credits-Used',''),'budget_remaining':r.headers.get('X-RateLimit-Remaining',''),'budget_limit':r.headers.get('X-RateLimit-Limit','')}
     (CACHE/(q['query_id']+'.meta.json')).write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8');log.append(meta)
    break
   except HTTPError as exc:
    try:body=json.loads(exc.read().decode('utf-8'));reason=body.get('reason','')
    except (ValueError,UnicodeDecodeError):reason=''
    if exc.code==429 and reason!='daily_budget' and attempt<2:
     retry=exc.headers.get('Retry-After','1')
     try:delay=max(float(retry),2**attempt)
     except ValueError:delay=2**attempt
     if delay<=10:time.sleep(delay);continue
    log.append({'query_id':q['query_id'],'direction_id':q['direction_id'],'search':q['search'],'status':'daily_budget_exhausted' if reason=='daily_budget' else f'http_{exc.code}','error_reason':reason,'retry_after':exc.headers.get('Retry-After',''),'attempted_at_utc':utc()});break
   except (URLError,TimeoutError,OSError,ValueError,RemoteDisconnected) as exc:
    if attempt<2:time.sleep(2**attempt);continue
    log.append({'query_id':q['query_id'],'direction_id':q['direction_id'],'search':q['search'],'status':'network_or_response_error','error_type':type(exc).__name__,'attempted_at_utc':utc()})
  with history.open('a',encoding='utf-8') as fh:fh.write(json.dumps(log[-1],ensure_ascii=False)+'\n')
  (out/'collection_progress.json').write_text(json.dumps({'requests':log,'new_http_attempts':attempts},indent=2)+'\n',encoding='utf-8')
  if raw is None:break
  time.sleep(1)
 print('Completed searches:',sum(x['status']=='success' for x in log),'of',len(rows),'HTTP attempts:',attempts)
 if len(log)!=len(rows) or any(x['status']!='success' for x in log):print('PARTIAL: run stopped; cached successes can be resumed.');return 2
 return 0

def runbuild(out,allow_partial=False):
 queries,pre=loadplan(out);responses=[];missing=[]
 for q in queries:
  cached=validcache(q)
  if not cached:
   missing.append(q['query_id'])
   if allow_partial:continue
   raise ValueError('Missing valid cache: '+q['query_id']+'; incomplete collection')
  responses.append(cached)
 if not responses:raise ValueError('No successful cached searches; no Task 005 records to build')
 directions=read(CAT/'directions.csv');oldworks=read(CAT/'publications.csv');oldrows=read(OLD/'screened_direction_publications.csv');before=read(OLD/'direction_coverage_after_screening.csv')
 works,news,links,screened,identity,discoveries,skipped=build(directions,oldworks,oldrows,responses);cov=coverage(directions,screened,before)
 # Forbid clobbering a previously built result, including user annotations.
 output_names=['publications_v2.csv','new_publications.csv','new_direction_publication_candidates.csv','screened_direction_publications_v2.csv','direction_coverage_v2.csv','publication_identity_review_v2.csv','collection_requests.csv','discovery_provenance.csv','remaining_evidence_gaps.md','task005_quality_report.json','task005_manifest.json']
 if any((out/n).exists() for n in output_names):raise FileExistsError('Build outputs exist; choose a new prepared output directory')
 workfields=list(oldworks[0])+['publication_date','work_type','topics_json','authorships_json','primary_location_json'];linkfields='direction_id openalex_id association_method evidence_basis evidence_note discovery_query discovery_query_id relationship_status human_review_status'.split()
 oldfields=list(oldrows[0]);screenfields=oldfields+[x for x in ['discovery_query_id','source_task','source_row_id','previous_machine_evidence_status','previous_screening_rule_version','current_identity_review_required','current_identity_clusters_json','current_retraction_status'] if x not in oldfields]
 write(out/'publications_v2.csv',works,workfields);write(out/'new_publications.csv',news,workfields);write(out/'new_direction_publication_candidates.csv',links,linkfields);write(out/'screened_direction_publications_v2.csv',screened,screenfields);write(out/'direction_coverage_v2.csv',cov);write(out/'publication_identity_review_v2.csv',identity)
 progress_path=out/'collection_progress.json'
 progress=json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else {'requests':[]}
 latest={row['query_id']:row for row in progress['requests']}
 cached_meta={meta['query_id']:meta for meta,obj in responses}
 request_fields='query_id direction_id search filter per_page select status retrieved_at_utc attempted_at_utc returned_total results_returned results_inspected cache_path sha256 http_status credits_used budget_remaining budget_limit error_reason retry_after error_type'.split()
 request_rows=[]
 for q in queries:
  details=cached_meta.get(q['query_id']) or latest.get(q['query_id']) or {'status':'not_attempted'}
  request_rows.append({field:details.get(field,q.get(field,'')) for field in request_fields})
 write(out/'collection_requests.csv',request_rows,request_fields);write(out/'discovery_provenance.csv',discoveries,['query_id','direction_id','openalex_id','already_in_task004'])
 gap=['# Remaining machine-screened evidence gaps','','Collection complete: '+str(not missing)+'; missing planned query IDs: '+(', '.join(missing) if missing else 'none')+'.','', 'No entry is human verified. Counts are workflow proxies, not proof of relevance or intellectual independence.']
 for c in cov:
  if c['after_coverage_status']!='provisional_candidate_coverage':gap.append(f"- {c['title']}: {c['after_provisional_independent_direct']} provisional direct candidates; {c['identity_flagged']} identity-flagged. Inspect existing source evidence and consider a narrower search.")
 gap.extend(['','Resolve same-title and normalized-DOI clusters before claiming independent works. No extra collection is authorized or performed by this report.',''])
 (out/'remaining_evidence_gaps.md').write_text('\n'.join(gap),encoding='utf-8')
 oldct=Counter(x['machine_evidence_status'] for x in oldrows);newct=Counter(x['machine_evidence_status'] for x in screened if x['source_task']=='task005')
 quality={'collection_complete':not missing,'missing_query_ids':missing,'directions':len(directions),'prior_works':len(oldworks),'new_unique_works':len(news),'total_works':len(works),'prior_links':len(oldrows),'new_links':len(links),'total_links':len(screened),'unique_results_skipped_due_to_cap':skipped,'candidate_occurrences_admitted':len(discoveries),'searches':len(responses),'prior_status_counts':dict(oldct),'new_status_counts':dict(newct),'prior_threshold_met':sum(x['before_coverage_status']=='provisional_candidate_coverage' for x in cov),'after_threshold_met':sum(x['after_coverage_status']=='provisional_candidate_coverage' for x in cov),'missing_abstract':sum(not x['abstract'].strip() for x in works),'missing_year':sum(not x['year'].strip() for x in works),'missing_doi':sum(not x['doi'].strip() for x in works),'retracted':sum(x['is_retracted'].casefold() in ('true','1') for x in works),'retraction_unknown':sum(x['is_retracted'].casefold() not in ('true','1','false','0') for x in works),'identity_flagged_links':sum(x['current_identity_review_required']=='true' for x in screened),'identity_queue_rows':len(identity),'human_approved_links':0,'limitations':['All statuses are machine proposals; threshold is not proof of relevance or independence.','Same-title and normalized DOI groups remain unmerged and blocked from independent counts.','OpenAlex metadata is source-reported and unverified.']}
 (out/'task005_quality_report.json').write_text(json.dumps(quality,indent=2)+'\n',encoding='utf-8')
 for path,h in pre['source_hashes'].items():
  if sha(ROOT/path)!=h:raise ValueError('Source changed during build: '+path)
 manifest={'generated_at_utc':utc(),'rule_version':VERSION,'source_sha256':pre['source_hashes'],'preflight_sha256':sha(out/'preflight.json'),'collection_progress_sha256':sha(out/'collection_progress.json') if (out/'collection_progress.json').exists() else None,'collection_attempt_history_sha256':sha(out/'collection_attempt_history.jsonl') if (out/'collection_attempt_history.jsonl').exists() else None,'budget_preflight_sha256':sha(out/'budget_preflight.json') if (out/'budget_preflight.json').exists() else None,'plan_sha256':sha(out/'collection_plan.csv'),'cache_sha256':{str(p.relative_to(ROOT)):sha(p) for q in queries if q['query_id'] not in missing for p in (CACHE/(q['query_id']+'.json'),CACHE/(q['query_id']+'.meta.json'))},'implementation_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'src/researchpath/evidence_acquisition.py',ROOT/'src/researchpath/evidence_screening.py',ROOT/'scripts/openalex_integration_pilot.py']},'output_sha256':{n:sha(out/n) for n in output_names if n!='task005_manifest.json'},'timestamp_policy':'Collection times reflect saved cache; only manifest generation time changes between rebuilds.'}
 (out/'task005_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');print(json.dumps(quality,indent=2))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'data/processed/catalogue_evidence_expansion_v2');p.add_argument('--allow-partial',action='store_true',help='Build an explicitly incomplete report from available successful cache');group=p.add_mutually_exclusive_group(required=True);group.add_argument('--prepare',action='store_true');group.add_argument('--collect',action='store_true');group.add_argument('--build',action='store_true');a=p.parse_args();out=a.output_dir.resolve()
 if any(out==x or out in x.parents or x in out.parents for x in (CAT,OLD,CACHE)):raise ValueError('Output overlaps source/cache')
 if a.prepare:prepare(out)
 elif a.collect:sys.exit(collect(out))
 else:runbuild(out,a.allow_partial)
if __name__=='__main__':main()
