#!/usr/bin/env python3
"""Build a separate candidate catalogue; network searches are explicitly opt-in."""
import argparse,csv,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from researchpath.catalogue_expansion import NEW,build,coverage,read,sha
from researchpath.review_packet import load_inputs
from openalex_integration_pilot import unroll_abstract

def now():return datetime.now(timezone.utc).isoformat()
def search(cache,slug,query):
 cache.mkdir(parents=True,exist_ok=True); path=cache/(slug+'.json'); meta=cache/(slug+'.meta.json')
 if path.exists() and meta.exists():
  details=json.loads(meta.read_text(encoding='utf-8'));return json.loads(path.read_text(encoding='utf-8')),details
 params={'search':query,'per_page':10,'page':1,'filter':'from_publication_date:2020-01-01,is_retracted:false'}
 url='https://api.openalex.org/works?'+urlencode(params)
 for attempt in range(2):
  try:
   with urlopen(Request(url,headers={'User-Agent':'RecSys-Task003/1.0'}),timeout=12) as response:
    raw=response.read();obj=json.loads(raw); timestamp=now()
    if not isinstance(obj.get('results'),list):raise ValueError('OpenAlex response missing results')
    path.write_bytes(raw); details={'retrieved_at_utc':timestamp,'query':query,'parameters':params,'endpoint':'https://api.openalex.org/works','sha256':sha(path),'status':'success','response_http_status':response.status,'reported_credits_used':response.headers.get('X-RateLimit-Credits-Used','')};meta.write_text(json.dumps(details,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return obj,details
  except HTTPError as exc:
   if exc.code==429 or exc.code in (401,403):return None,{'status':'http_'+str(exc.code),'query':query,'attempted_at_utc':now()}
   if attempt==1:return None,{'status':'http_'+str(exc.code),'query':query,'attempted_at_utc':now()}
  except (URLError,TimeoutError,OSError,ValueError) as exc:
   if attempt==1:return None,{'status':'network_or_response_error','error_type':type(exc).__name__,'query':query,'attempted_at_utc':now()}
  time.sleep(2)
 return None,{'status':'failed','query':query}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path('data/processed/direction_catalogue_expansion'));p.add_argument('--cache-dir',type=Path,default=Path('data/collected/openalex_task003'));p.add_argument('--collect',action='store_true',help='Perform at most five keyless OpenAlex searches; default uses existing cache only');a=p.parse_args()
 cat=ROOT/'data/processed/direction_catalogue_pilot';norm=ROOT/'data/processed/normalized_pilot';out=a.output_dir.resolve();cache=a.cache_dir.resolve()
 if out.exists():raise FileExistsError('Output exists; choose another directory to preserve previous results')
 for source in (cat.resolve(),norm.resolve(),cache):
  if out==source or out in source.parents or source in out.parents:raise ValueError('output and source/cache paths overlap')
 dirs0,edges0,queue,works0,paths=load_inputs(cat,norm)
 if (len(dirs0),len(edges0),len(works0))!=(6,15,114):raise ValueError('Unexpected source counts')
 hashes={str(p):sha(p) for p in paths.values()};log=[];results={}
 for did,title,desc,inc,exc,tags,methods,skills,ids,query in NEW:
  slug=did.split(':',1)[1];path=cache/(slug+'.json');meta=cache/(slug+'.meta.json')
  if a.collect:
   obj,info=search(cache,slug,query);time.sleep(1)
  elif path.is_file() and meta.is_file():
   info=json.loads(meta.read_text(encoding='utf-8'));obj=json.loads(path.read_text(encoding='utf-8'))
  else:obj=None;info={'status':'not_collected_offline','query':query}
  if obj:
   if sha(path)!=info.get('sha256') or info.get('query')!=query:raise ValueError('Cache hash/query mismatch')
   records=[]
   for r in obj['results']:
    records.append({'openalex_id':r.get('id') or '', 'title':r.get('title') or '', 'doi':r.get('doi') or '', 'year':r.get('publication_year') or '', 'abstract':unroll_abstract(r.get('abstract_inverted_index')), 'retrieved_at':info['retrieved_at_utc'],'source_record_path':path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix(),'work_role':'new_openalex_search','is_retracted':str(r.get('is_retracted'))})
   results[did]=records
  log.append({'direction_id':did,**info})
  if a.collect and info['status'] not in ('success',):
   # Stop globally after access or network failure rather than repeatedly probing.
   break
 d,w,e=build(dirs0,edges0,works0,results);cov=coverage(d,w,e);out.mkdir(parents=True,exist_ok=False)
 from collections import defaultdict
 doi_groups=defaultdict(list);title_groups=defaultdict(list)
 for record in w:
  if record['doi'].strip():doi_groups[record['doi'].strip().casefold()].append(record['openalex_id'])
  if record['title'].strip():title_groups[record['title'].strip().casefold()].append(record['openalex_id'])
 duplicate_dois={k:v for k,v in doi_groups.items() if len(v)>1};duplicate_titles={k:v for k,v in title_groups.items() if len(v)>1}

 def write(name,rows):
  with (out/name).open('w',encoding='utf-8',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 for name,rows in [('directions.csv',d),('publications.csv',w),('direction_publication_candidates.csv',e),('direction_coverage.csv',cov)]:write(name,rows)
 (out/'collection_log.json').write_text(json.dumps(log,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 audit={'directions':len(d),'publications':len(w),'candidate_edges':len(e),'directions_with_two_screened_candidates':sum(x['coverage_status']=='at_least_two_candidates_unverified' for x in cov),'provisional_evidence_gap':sum(x['coverage_status']=='provisional_evidence_gap' for x in cov),'new_api_records':sum(x['source_record_role']=='new_openalex_search' for x in w),'search_only_edges':sum(x['evidence_basis']=='search_result' for x in e),'missing_year':sum(not x['year'] for x in w),'missing_abstract':sum(not x['abstract'].strip() for x in w),'human_reviewed_edges':0,'duplicate_dois':duplicate_dois,'duplicate_titles':duplicate_titles,'source_note':'OpenAlex metadata are source-reported and not independently confirmed; relationships are all unverified. Counts do not establish literature adequacy.','collection_log':log}
 (out/'quality_report.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 if any(sha(Path(p))!=h for p,h in hashes.items()):raise RuntimeError('Source input changed during build')
 manifest={'generated_at_utc':now(),'script_version':'1.0.0','input_sha256':{Path(p).relative_to(ROOT).as_posix():h for p,h in hashes.items()},'cache_sha256':{p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix():sha(p) for p in sorted(cache.glob('*')) if p.is_file()} if cache.exists() else {},'implementation_sha256':{'scripts/build_catalogue_expansion.py':sha(Path(__file__)),'src/researchpath/catalogue_expansion.py':sha(ROOT/'src/researchpath/catalogue_expansion.py')},'output_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'collection_mode':'keyless_opt_in' if a.collect else 'offline_cache_only','source_caveats':['OAG interests are researcher annotations, not suitability judgments.','No direction-publication links are human verified.']}
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
