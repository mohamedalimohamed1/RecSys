#!/usr/bin/env python3
"""Build an offline, unreviewed research-direction candidate catalogue."""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.catalogue import build, load_source, sha, summarize

D='direction_id title description inclusion_criteria exclusion_criteria research_area_tags_json methods_json prerequisite_skills_json proposal_status evidence_status origin_note'.split()
E='direction_id openalex_id work_title doi year association_method evidence_basis support_note candidate_decision source_record_role source_dataset retrieved_at source_discovery_query'.split()
Q='direction_id openalex_id reviewer_id review_decision reviewed_at_utc evidence_url review_notes review_status candidate_reason'.split()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=Path('data/processed/normalized_pilot'))
    p.add_argument('--output-dir',type=Path,default=Path('data/processed/direction_catalogue_pilot'))
    p.add_argument('--strict',action='store_true',help='Require the documented 114-work snapshot')
    a=p.parse_args(); inp=a.input_dir.resolve(); out=a.output_dir.resolve()
    if inp==out or inp in out.parents or out in inp.parents: p.error('input and output paths must not overlap')
    works,hashes=load_source(inp,ROOT)
    if a.strict and (len(works)!=114 or sum(w['work_role']=='unlinked_literature_candidate' for w in works)!=30): raise ValueError('strict snapshot counts differ')
    dirs,edges,queue=build(works); audit=summarize(works,dirs,edges)
    # A previously populated review queue is human work and must never be overwritten.
    if (out/'direction_review_queue.csv').exists():
        with (out/'direction_review_queue.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if row.get('review_status')!='pending' or any(row.get(k) for k in ('reviewer_id','review_decision','reviewed_at_utc','evidence_url','review_notes')): raise ValueError('Existing review queue contains review data; refusing to overwrite')
    out.mkdir(parents=True,exist_ok=True)
    for name,fields,rows in [('directions_candidates.csv',D,dirs),('direction_publication_candidates.csv',E,edges),('direction_review_queue.csv',Q,queue)]:
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    audit.update(generated_at_utc=datetime.now(timezone.utc).isoformat(),script_version='1.0.0',inputs={name:{'path':str((inp/name).relative_to(ROOT)).replace('\\','/') if (inp/name).is_relative_to(ROOT) else name,'sha256':value} for name,value in hashes.items()},implementation_sha256={str(x.relative_to(ROOT)).replace('\\','/'):sha(x) for x in (Path(__file__).resolve(), ROOT/'src/researchpath/catalogue.py')},outputs={name:sha(out/name) for name in ('directions_candidates.csv','direction_publication_candidates.csv','direction_review_queue.csv')},limitations=['Candidate associations are agent proposals, not expert relevance decisions.','Same-title different-DOI works may not be independent; human identity review is needed.','Name-derived OAG scholars and automatic work matches are not human-verified.','OAG interests and automatic OpenAlex topics are not thesis suitability labels.','No full text was inspected; missing abstracts remain missing.'])
    (out/'catalogue_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    gap='''# Candidate evidence gaps and proposed acquisition plan

Six proposed directions fall short of the 10–15 proposal target. Registration has only one candidate. The security-of-federated-learning survey edge spans both applications and attacks; confirm that its actual text supports the narrower scope. A candidate count of two does not establish independent or adequate evidence. The same-title works W7131874358 and W7165186814 have different DOI/IDs but may be related versions; investigate identity before counting them as independent evidence. Two proposed edges rely on titles alone; obtain abstracts or full texts before fine-grained relevance decisions. The source has one missing year and 34 missing abstracts (five among the 30 recent candidates).

The three discovery queries have narrow coverage. In the fusion query, W4321488177 is about registration, W4289538158 is about image–audio retrieval, and W4414195975 is about object detection; they are not automatically evidence for semantic segmentation or classification. W4406345324 concerns text-guided referring segmentation, not simply multi-sensor fusion. In the federated query, W7140284999 studies threats to federated learning, which differs from using federated learning for threat detection. These are scope observations, not human relevance judgments. Source topics and search queries can drift and are not approval. The 84 historical matches are heterogeneous, automatically linked, and sample only one work per scholar. OAG interest annotations do not establish a paper direction, student skills or thesis suitability.

## Proposed later acquisition (not executed; approval required)

- Search `multimodal remote sensing image registration cross modality` and `secure aggregation federated learning poisoning attacks`: up to 20 works each.
- Search `federated intrusion detection non iid network traffic` and `explainable intrusion detection explanation robustness`: up to 20 works each.
- Limit to four queries, 80 candidate records total, with a 2020–2026 publication-date filter where supported; check current API pricing, terms and rate limits before any request. Budget cap: zero expenditure until the user approves a specific cost and rate plan; propose at most one request per second with bounded retries and caching, subject to provider limits.
- Save query, filter, UTC retrieval time, response and request manifest; retain exact OpenAlex IDs, DOIs, metadata and missingness. Deduplicate by exact OpenAlex ID, inspect DOI/version matches and never merge solely on title. Keep all results as candidates pending relevance and identity review; document exclusions and review decisions.

Reviewers must decide direction scope, each edge's relevance and whether abstracts suffice; record reviewer, date, source and rationale. No novelty, feasibility, supervisor approval or student suitability is established.
'''
    (out/'catalogue_evidence_gaps.md').write_text(gap,encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
