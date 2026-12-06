"""Construct an unreviewed, source-exact catalogue review packet."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SCOPE_HUMAN = 'human_scope_decision human_revised_title human_revised_description human_revised_inclusion human_revised_exclusion human_scope_reason reviewer_id reviewed_at_utc'.split()
EDGE_HUMAN = 'human_edge_decision human_evidence_strength human_evidence_inspected human_source_checked_url human_edge_reason human_bibliography_verified reviewer_id reviewed_at_utc'.split()
DIRECTION_FIELDS = 'direction_id title description inclusion_criteria exclusion_criteria research_area_tags_json methods_json prerequisite_skills_json proposal_status evidence_status origin_note'.split()
EDGE_FIELDS = 'direction_id openalex_id work_title doi year association_method evidence_basis support_note candidate_decision source_record_role source_dataset retrieved_at source_discovery_query'.split()
QUEUE_FIELDS = 'direction_id openalex_id reviewer_id review_decision reviewed_at_utc evidence_url review_notes review_status candidate_reason'.split()
WORK_FIELDS = 'work_id openalex_id title doi year abstract work_role source_dataset retrieved_at discovery_query source_file source_row primary_topic'.split()

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_csv(path, fields):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        missing=set(fields)-set(reader.fieldnames or [])
        if missing: raise ValueError(f'{path}: missing columns {sorted(missing)}')
        return list(reader)

def unique(rows, fields, name):
    keys=[tuple(x[k] for k in fields) for x in rows]
    if any(any(not s.strip() for s in k) for k in keys) or len(set(keys))!=len(keys): raise ValueError(f'{name}: empty or duplicate key')
    return set(keys)

def load_inputs(catalogue, normalized):
    catalogue,normalized=Path(catalogue),Path(normalized)
    audit_path=catalogue/'catalogue_audit.json'; audit=json.loads(audit_path.read_text(encoding='utf-8-sig'))
    source_paths={name:normalized/name for name in ('publications.csv','scholars.csv','scholar_interests.csv','scholar_publications.csv','pending_match_review.csv','normalization_quality_report.json','data_manifest.json')}
    source_paths.update({name:catalogue/name for name in ('directions_candidates.csv','direction_publication_candidates.csv','direction_review_queue.csv')})
    for name,path in source_paths.items():
        expected=(audit.get('inputs',{}).get(name,{}) or {}).get('sha256') if name in audit.get('inputs',{}) else audit.get('outputs',{}).get(name)
        if not expected or sha(path)!=expected: raise ValueError(f'{path}: missing or mismatched catalogue audit hash')
    d=read_csv(source_paths['directions_candidates.csv'],DIRECTION_FIELDS); e=read_csv(source_paths['direction_publication_candidates.csv'],EDGE_FIELDS); q=read_csv(source_paths['direction_review_queue.csv'],QUEUE_FIELDS); w=read_csv(source_paths['publications.csv'],WORK_FIELDS)
    validate_inputs(d,e,q,w)
    return d,e,q,w,source_paths

def validate_inputs(directions,edges,queue,works):
    dids={k[0] for k in unique(directions,['direction_id'],'directions')}; wids={k[0] for k in unique(works,['work_id'],'works')}
    keys=unique(edges,['direction_id','openalex_id'],'edges'); qkeys=unique(queue,['direction_id','openalex_id'],'review queue')
    if keys!=qkeys: raise ValueError('review queue and candidate edges differ')
    works_by={w['work_id']:w for w in works}; edges_by={(e['direction_id'],e['openalex_id']):e for e in edges}
    for q in queue:
        if q['review_status']!='pending' or any(q[k] for k in ('reviewer_id','review_decision','reviewed_at_utc','evidence_url','review_notes')): raise ValueError('source review queue contains human review or non-pending rows')
        if q['candidate_reason']!=edges_by[(q['direction_id'],q['openalex_id'])]['support_note']: raise ValueError('source queue candidate reason differs')
    for d in directions:
        for field in ('research_area_tags_json','methods_json','prerequisite_skills_json'):
            try: data=json.loads(d[field])
            except ValueError as exc: raise ValueError(f'invalid {field}') from exc
            if not isinstance(data,list): raise ValueError(f'{field} must be an array')
        if d['proposal_status'] not in ('proposed','needs_scope_review') or d['evidence_status'] not in ('candidate_evidence','evidence_insufficient'): raise ValueError('unexpected direction status')
    for e in edges:
        if e['direction_id'] not in dids or e['openalex_id'] not in wids: raise ValueError('orphan edge')
        w=works_by[e['openalex_id']]
        if w['openalex_id']!=w['work_id'] or any(e[k]!=w[v] for k,v in [('work_title','title'),('doi','doi'),('year','year'),('source_record_role','work_role'),('source_dataset','source_dataset'),('retrieved_at','retrieved_at'),('source_discovery_query','discovery_query')]): raise ValueError('edge metadata differs from source')
        if e['candidate_decision']!='needs_review' or e['evidence_basis'] not in ('title_only','abstract'): raise ValueError('unexpected edge status or evidence basis')
        if e['evidence_basis']=='abstract' and not w['abstract'].strip(): raise ValueError('abstract evidence missing')

def make_packet(directions,edges,queue,works):
    validate_inputs(directions,edges,queue,works)
    ds={d['direction_id']:d for d in directions}; ws={w['work_id']:w for w in works}
    counts=Counter(e['direction_id'] for e in edges)
    scopes=[]
    for d in sorted(directions,key=lambda x:x['direction_id']):
        row=dict(d); row['candidate_work_count']=str(counts[d['direction_id']]); row['candidate_note']='Candidate attributes and links are unreviewed.'; row.update({k:'' for k in SCOPE_HUMAN}); scopes.append(row)
    evidence=[]
    for e in sorted(edges,key=lambda x:(x['direction_id'],x['openalex_id'])):
        d=ds[e['direction_id']]; w=ws[e['openalex_id']]
        row=dict(e); row.update(direction_title=d['title'],direction_description=d['description'],direction_inclusion=d['inclusion_criteria'],direction_exclusion=d['exclusion_criteria'],abstract=w['abstract'],abstract_missing='true' if not w['abstract'].strip() else 'false',source_file=w['source_file'],source_row=w['source_row'],primary_topic=w['primary_topic']);row.update({k:'' for k in EDGE_HUMAN});evidence.append(row)
    flags=[]
    def flag(kind,did='',wid='',other='',note=''):
        flags.append(dict(flag_type=kind,direction_id=did,openalex_id=wid,related_id=other,warning=note))
    for d in scopes:
        if counts[d['direction_id']]<2: flag('insufficient_candidate_works',d['direction_id'],note=f"{counts[d['direction_id']]} distinct candidate work IDs; independently reviewed evidence is needed.")
    for e in evidence:
        if e['evidence_basis']=='title_only': flag('title_only',e['direction_id'],e['openalex_id'],note='Candidate relies on title only; inspect additional evidence.')
        if not e['abstract'].strip(): flag('missing_abstract',e['direction_id'],e['openalex_id'],note='Source abstract is blank.')
        if not e['year']: flag('missing_year',e['direction_id'],e['openalex_id'],note='Source publication year is blank.')
    grouped=defaultdict(list)
    for w in works:
        if w['title'].strip(): grouped[w['title'].strip().casefold()].append(w)
    for group in grouped.values():
        for i,a in enumerate(group):
            for b in group[i+1:]:
                if a['doi'] and b['doi'] and a['doi']!=b['doi'] and a['work_id']!=b['work_id'] and (a['work_id'] in {x['openalex_id'] for x in edges} or b['work_id'] in {x['openalex_id'] for x in edges}):
                    flag('same_title_different_doi','',a['work_id'],b['work_id'],'Possible related records; distinct IDs and DOIs do not prove independent works.')
    survey='https://openalex.org/W4210960727'
    for e in edges:
        if e['openalex_id']==survey and 'cybersecurity for federated learning' in e['work_title'].casefold(): flag('cross_boundary_survey',e['direction_id'],survey,'dir:federated-threat-detection','Title names both FL for cybersecurity and cybersecurity for FL; assess scope separately.')
    for first,second in [('dir:federated-threat-detection','dir:security-of-federated-learning'),('dir:multimodal-remote-classification','dir:multimodal-remote-segmentation')]:
        if first in ds and second in ds: flag('scope_boundary_to_check',first,'',second,'Related proposed direction scopes; inspect inclusions and exclusions for overlap.')
    flags.sort(key=lambda x:(x['flag_type'],x['direction_id'],x['openalex_id'],x['related_id']))
    return scopes,evidence,flags
