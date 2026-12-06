"""Offline candidate catalogue; mappings are agent proposals, not judgments."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = 'work_id openalex_id title doi year abstract work_role authors_json topics_json source_dataset retrieved_at discovery_query'.split()
DIRECTIONS = [
 ('xai-network-ids','Explanations for network intrusion detection','Study explanations of machine-learning decisions on network traffic and their use in interpreting intrusion alerts.','Network intrusion detection with explicit explanation methods.','Intrusion detection without explanations; explanations outside network security.',['network security','explainable AI'],['intrusion classification','feature attribution'],['network traffic analysis','machine learning evaluation']),
 ('federated-threat-detection','Federated learning for distributed threat detection','Study collaborative threat detection across data holders using federated model training.','Federated models applied to intrusion, malware or related threat detection.','Attacks on federated learning without a threat-detection application.',['cybersecurity','federated learning'],['federated training','threat classification'],['distributed machine learning','security evaluation']),
 ('security-of-federated-learning','Security threats to federated learning','Study attacks and defenses affecting the integrity or privacy of federated training itself.','Poisoning, inference or other security risks targeting federated training.','Federated threat detection where the model itself is not the security target.',['federated learning','security'],['attack analysis','privacy analysis'],['distributed learning','security fundamentals']),
 ('multimodal-remote-segmentation','Multimodal fusion for remote-sensing segmentation','Study fusion of complementary remote-sensing modalities for pixel-level semantic segmentation.','Fusion used for pixel-level segmentation of remotely sensed imagery.','Image classification, registration and cross-modal retrieval without segmentation.',['remote sensing','computer vision'],['multimodal feature fusion','semantic segmentation'],['image processing','deep learning']),
 ('multimodal-remote-classification','Multimodal fusion for remote-sensing classification','Study classification of remote-sensing data using complementary sensor modalities.','Classification using fused remote-sensing modalities.','Pixel-level segmentation, registration and retrieval as primary tasks.',['remote sensing','computer vision'],['multimodal feature fusion','image classification'],['remote sensing','machine learning']),
 ('multimodal-remote-registration','Multimodal remote-sensing image registration','Study alignment of remote-sensing images acquired in different modalities.','Cross-modal image alignment and correspondence estimation.','Classification, segmentation and retrieval without image registration.',['remote sensing','image registration'],['feature fusion','geometric alignment'],['image processing','geometry']),
]
# Explicitly inspected source records. Each note is an agent paraphrase, pending human review.
MAPPINGS = [
 ('xai-network-ids','W4285248859','abstract','The abstract describes SHAP explanations for an intrusion detector and their use in identifying unseen attacks.'),
 ('xai-network-ids','W4396930243','abstract','The abstract describes an explainability framework for network intrusion detection models.'),
 ('xai-network-ids','W4405362194','abstract','The abstract describes SHAP and LIME applied to network intrusion detection models.'),
 ('xai-network-ids','W7165186814','title_only','The title identifies explainable AI and network intrusion detection; no abstract is available.'),
 ('xai-network-ids','W7131874358','abstract','The abstract describes machine learning and explainability for network intrusion detection; a same-title record has a distinct DOI.'),
 ('federated-threat-detection','W4411415471','abstract','The abstract describes federated training for intrusion detection and malware classification.'),
 ('federated-threat-detection','W4409381946','abstract','The abstract describes a review of federated threat detection including intrusion and malware detection.'),
 ('federated-threat-detection','W3206162503','abstract','The abstract describes a survey of federated learning applications for cybersecurity.'),
 ('security-of-federated-learning','W7140284999','abstract','The abstract discusses poisoning and model inversion as threats to federated learning.'),
 ('security-of-federated-learning','W4210960727','abstract','The title and abstract identify both cybersecurity applications and security of federated learning; applicability needs closer review.'),
 ('multimodal-remote-segmentation','W4312272867','abstract','The abstract describes category-wise multimodal feature fusion for semantic segmentation.'),
 ('multimodal-remote-segmentation','W3202370946','abstract','The abstract describes fusing remote-sensing imagery and LiDAR for semantic segmentation.'),
 ('multimodal-remote-classification','W4380763457','abstract','The abstract describes fusion of hyperspectral imagery with complementary information for land-cover classification.'),
 ('multimodal-remote-classification','W4323543215','title_only','The title identifies multimodal fusion for remote-sensing image classification; no abstract is available.'),
 ('multimodal-remote-registration','W4321488177','abstract','The abstract describes a multimodal fusion network for registering remote-sensing images.'),
]

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def load_source(folder, root):
    folder=Path(folder); manifest_path=folder/'data_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    needed=['publications.csv','scholars.csv','scholar_interests.csv','scholar_publications.csv','pending_match_review.csv','normalization_quality_report.json']
    hashes={}
    for name in needed:
        entry=manifest.get('outputs',{}).get(name)
        if not entry or not entry.get('sha256'): raise ValueError(f'manifest missing hash for {name}')
        path=folder/name
        if sha(path)!=entry['sha256']: raise ValueError(f'hash mismatch for {path}')
        hashes[name]=sha(path)
    for name,entry in manifest.get('inputs',{}).items():
        path=root / entry['path']
        if not path.is_file() or sha(path)!=entry['sha256']: raise ValueError(f'source input missing or hash mismatch: {name}')
    hashes['data_manifest.json']=sha(manifest_path)
    with (folder/'publications.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); missing=set(FIELDS)-set(reader.fieldnames or [])
        if missing: raise ValueError(f'publications.csv missing columns: {sorted(missing)}')
        works=list(reader)
    validate_works(works)
    if len(works)!=manifest['outputs']['publications.csv']['rows']: raise ValueError('publication row count differs from manifest')
    return works, hashes

def validate_works(works):
    seen=set()
    for r in works:
        wid=r['work_id']
        if not wid.strip() or wid in seen or wid!=r['openalex_id']: raise ValueError('blank, duplicate or inconsistent OpenAlex ID')
        seen.add(wid)
        if r['work_role'] not in ('oag_enriched','unlinked_literature_candidate'): raise ValueError('invalid role')
        if r['year'] and not (r['year'].isascii() and r['year'].isdigit()): raise ValueError('invalid year')
        for col in ('authors_json','topics_json'):
            try: value=json.loads(r[col])
            except (ValueError, TypeError) as e: raise ValueError(f'{wid}: malformed {col}') from e
            if not isinstance(value,list): raise ValueError(f'{wid}: {col} must be an array')

def build(works, directions=DIRECTIONS, mappings=MAPPINGS):
    validate_works(works); by_id={r['work_id']:r for r in works}; dirs=[]; edges=[]; seen=set()
    for slug,title,desc,include,exclude,tags,methods,skills in directions:
        dirs.append(dict(direction_id='dir:'+slug,title=title,description=desc,inclusion_criteria=include,exclusion_criteria=exclude,research_area_tags_json=json.dumps(tags,ensure_ascii=False),methods_json=json.dumps(methods,ensure_ascii=False),prerequisite_skills_json=json.dumps(skills,ensure_ascii=False),proposal_status='proposed',evidence_status='',origin_note='Agent proposal from inspected local OpenAlex titles and abstracts; descriptors are provisional, not researcher attributes.'))
    dirids={d['direction_id'] for d in dirs}
    if len(dirids)!=len(dirs): raise ValueError('duplicate direction ID')
    for slug,short,basis,note in mappings:
        did='dir:'+slug; wid='https://openalex.org/'+short; pair=(did,wid)
        if did not in dirids or wid not in by_id: raise ValueError(f'orphan candidate edge: {pair}')
        if pair in seen: raise ValueError(f'duplicate candidate edge: {pair}')
        seen.add(pair); w=by_id[wid]
        if basis not in ('title_only','abstract') or (basis=='abstract' and not w['abstract'].strip()) or not note.strip(): raise ValueError(f'invalid evidence basis: {pair}')
        edges.append(dict(direction_id=did,openalex_id=wid,work_title=w['title'],doi=w['doi'],year=w['year'],association_method='manual_candidate',evidence_basis=basis,support_note=note,candidate_decision='needs_review',source_record_role=w['work_role'],source_dataset=w['source_dataset'],retrieved_at=w['retrieved_at'],source_discovery_query=w['discovery_query']))
    counts=Counter(e['direction_id'] for e in edges)
    for d in dirs: d['evidence_status']='candidate_evidence' if counts[d['direction_id']]>=2 else 'evidence_insufficient'
    dirs.sort(key=lambda d:d['direction_id']); edges.sort(key=lambda e:(e['direction_id'],e['openalex_id']))
    queue=[dict(direction_id=e['direction_id'],openalex_id=e['openalex_id'],reviewer_id='',review_decision='',reviewed_at_utc='',evidence_url='',review_notes='',review_status='pending',candidate_reason=e['support_note']) for e in edges]
    return dirs,edges,queue

def summarize(works, dirs, edges):
    groups=defaultdict(list)
    for w in works: groups[w['title'].strip().casefold()].append(w)
    dup=[g for g in groups.values() if g[0]['title'].strip() and len(g)>1 and len({x['doi'] for x in g if x['doi']})>1]
    return {'source_works':len(works),'source_missing_year':sum(not w['year'] for w in works),'source_missing_abstract':sum(not w['abstract'].strip() for w in works),'duplicate_id_conflicts':0,'duplicate_title_different_doi_groups':len(dup),'duplicate_title_different_doi_work_ids':[[w['work_id'] for w in g] for g in dup], 'proposed_directions':len(dirs),'candidate_edges':len(edges),'distinct_linked_work_ids':len({e['openalex_id'] for e in edges}),'evidence_basis':dict(Counter(e['evidence_basis'] for e in edges)), 'linked_work_missing_year':len({e['openalex_id'] for e in edges if not e['year']}), 'linked_work_missing_abstract':len({e['openalex_id'] for e in edges if not next(w for w in works if w['work_id']==e['openalex_id'])['abstract'].strip()}), 'directions_with_two_or_more_candidates':sum(d['evidence_status']=='candidate_evidence' for d in dirs),'directions_with_fewer_than_two':sum(d['evidence_status']=='evidence_insufficient' for d in dirs),'human_reviewed_edges':0,'target_shortfall_to_ten':max(0,10-len(dirs)), 'gate_status':'002-A candidate only; 002-B human review pending'}
