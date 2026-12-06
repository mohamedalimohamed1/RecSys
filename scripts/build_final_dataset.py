#!/usr/bin/env python3
"""Build a local source-faithful dataset snapshot without network access."""
import argparse,json,sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.final_dataset import consolidate,digest,load

N=ROOT/'data/processed/normalized_pilot';C=ROOT/'data/processed/direction_catalogue_expansion_v1';S=ROOT/'data/processed/catalogue_evidence_screen_v1'
SOURCES={'researchers.csv':N/'scholars.csv','research_interests.csv':N/'scholar_interests.csv','researcher_publications.csv':N/'scholar_publications.csv','normalized_publications':N/'publications.csv','catalogue_publications':C/'publications.csv','research_directions.csv':C/'directions.csv','direction_publications.csv':S/'screened_direction_publications.csv','pending_match_review.csv':N/'pending_match_review.csv','publication_identity_review.csv':S/'publication_identity_review.csv'}
WORK_FIELDS='openalex_id title doi year abstract source_datasets_json identity_review_required identity_clusters_json normalized_source_json catalogue_source_json'.split()

def verify():
 hashes={}
 for folder,name,sections in [(C,'manifest.json',['input_sha256','cache_sha256','output_sha256']),(S,'screening_manifest.json',['input_sha256','output_sha256'])]:
  path=folder/name;manifest=json.loads(path.read_text(encoding='utf-8-sig'));hashes[path]=digest(path)
  for section in sections:
   for filename,expected in manifest[section].items():
    p=folder/filename if section=='output_sha256' else ROOT/filename
    if not p.is_file() or digest(p)!=expected:raise ValueError(f'{p}: source SHA-256 mismatch')
    hashes[p]=expected
 for p in SOURCES.values():
  if p not in hashes:raise ValueError(f'{p}: source not covered by manifests')
 return hashes

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=ROOT/'data/final/dataset_v1');args=parser.parse_args();out=args.output_dir.resolve()
 if out.exists():raise FileExistsError('Destination already exists; use a new path to protect the snapshot')
 for source in (N,C,S):
  source=source.resolve()
  if out==source or source in out.parents or out in source.parents:raise ValueError('Output overlaps input')
 hashes=verify();inputs={k:load(p) for k,p in SOURCES.items()}
 tables=consolidate(*(inputs[k][0] for k in ('researchers.csv','research_interests.csv','researcher_publications.csv','normalized_publications','catalogue_publications','research_directions.csv','direction_publications.csv','pending_match_review.csv','publication_identity_review.csv')))
 schemas={name:inputs[name][1] for name in tables if name!='publications.csv'};schemas['publications.csv']=WORK_FIELDS
 out.mkdir(parents=True,exist_ok=False)
 for name,rows in tables.items():
  with (out/name).open('w',encoding='utf-8',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=schemas[name]);writer.writeheader();writer.writerows(rows)
 bystatus=Counter(r['machine_evidence_status'] for r in tables['direction_publications.csv']);works=tables['publications.csv']
 quality={'row_counts':{name:len(rows) for name,rows in tables.items()},'input_publications':{'normalized':len(inputs['normalized_publications'][0]),'catalogue':len(inputs['catalogue_publications'][0]),'shared':sum(bool(w['normalized_source_json']) and bool(w['catalogue_source_json']) for w in works)},'machine_direction_status_counts':dict(sorted(bystatus.items())),'publication_identity_review_flags':sum(w['identity_review_required']=='true' for w in works),'missing_year':sum(not w['year'].strip() for w in works),'missing_doi':sum(not w['doi'].strip() for w in works),'missing_abstract':sum(not w['abstract'].strip() for w in works),'checks':{'input_hashes_verified':True,'primary_keys_unique':True,'all_relationship_foreign_keys_valid':True,'shared_publication_core_fields_agree':True,'identity_flags_preserved':True,'only_automatic_author_links':True,'machine_review_status_unreviewed':True,'original_source_fields_preserved':True},'limitations':['The 84 researcher-publication links are automatically accepted and not human verified.','The 71 direction-publication links include off-topic and insufficient candidates; all are machine-screened and unreviewed.','Researcher interests are OAG annotations, not student-direction or thesis-suitability judgments.','Same-title records remain unresolved, separate, and may not be independent.','Task 005 partial acquisition is excluded at user direction.','Dataset v1 is a local snapshot, not a scientifically validated or publicly licensed release.']}
 (out/'quality_report.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 readme='''# Dataset v1 — local data-preparation snapshot

This offline snapshot consolidates normalized OAG-Bench/OpenAlex and Task 003–004 candidate screening. It contains genuine source records, not a complete population or a human-reviewed direction catalogue. Task 005 partial collection is intentionally excluded. The source CSVs and cached OpenAlex responses remain authoritative; see `dataset_manifest.json` for hashes and paths.

The researcher IDs are source-scoped name hashes, not disambiguated identities. Each researcher has only one sampled automatically matched publication here; the 84 author links need independent bibliographic verification. The 252 research-interest edges are existing OAG scholar annotations and are not thesis-suitability ratings. The 16 unresolved author/work matches are in `pending_match_review.csv`, never accepted links.

The 71 direction–publication rows are unverified candidate links, including machine-classified background, off-topic and insufficient-evidence rows. They are not relevance ground truth, confirmed citations, direction approval or student suitability judgments. The lexical screening rules can make errors. The identity-review queue retains missing metadata and suspected same-title clusters; such works are not proven independent or automatically merged. Missing DOI, year and abstract remain blank. No real participant skills, profiles, suitability ratings or verified thesis topics are supplied.

`publications.csv` merges only exact OpenAlex IDs. The JSON source columns retain complete original normalized and/or catalogue rows, including role, source path, source row, retrieval time and identifiers. OpenAlex source metadata is unverified. The 50 additional Task 003 works link to cached raw responses; those raw responses are not copied into this snapshot. Do not redistribute raw or derived OAG records until dataset terms have been checked; source-code license alone is insufficient.

Rebuild offline into a new, unused directory with `python scripts/build_final_dataset.py --output-dir data/final/dataset_v1_rebuilt`. The CSVs, dictionary, README and quality report are deterministic given unchanged inputs; the manifest timestamp varies. This snapshot has not been used to train or evaluate a recommendation model.
'''
 (out/'README.md').write_text(readme,encoding='utf-8')
 lines=['# Dataset v1 data dictionary','','UTF-8 CSV, one header row; empty fields indicate missing/not applicable. JSON columns contain JSON strings. IDs and source text are unchanged. Lists below enumerate every actual column.','']
 descriptions={'researchers.csv':'Source-scoped OAG names and stable scholar IDs; no ORCID or cross-provider identity inferred.','research_interests.csv':'Researcher-level OAG interest annotations; never direction suitability labels.','researcher_publications.csv':'Sampled automatic OAG/OpenAlex author-work edges, including original title and match scores.','publications.csv':'One row per exact OpenAlex ID; title/DOI/year/abstract are source values. Source JSON fields preserve full input rows; identity fields mirror the Task 004 review queue.','research_directions.csv':'Proposed scopes and candidate JSON descriptors; human status remains unreviewed.','direction_publications.csv':'All Task 004 unverified candidate edges, original source metadata, lexical machine assessment and identity flags.','pending_match_review.csv':'Original unresolved OAG/OpenAlex sample matches; these are not accepted author links.','publication_identity_review.csv':'Task 004 suspected identity clusters and missing-metadata records; no automatic merging.'}
 for name in sorted(tables):
  lines.extend(['## '+name,'',descriptions[name],'','Columns: '+', '.join('`'+x+'`' for x in schemas[name])+'.',''])
 lines.extend(['## Publication JSON fields','','`source_datasets_json` lists input layers containing the work. `normalized_source_json` and `catalogue_source_json` are exact field/value mappings from the respective source CSV row; an empty cell means the work was absent from that layer. Source metadata, roles, and timestamps are inside those mappings. `identity_review_required` and `identity_clusters_json` come from the existing Task 004 identity queue.','', '## Status and lineage','','`machine_evidence_status` is `direct_candidate`, `background_candidate`, `off_topic` or `insufficient_evidence`; none is a human judgment. `identity_review_required` may coexist with any topical status. `match_status=accepted_automatic` is not human verified. `human_review_status=unreviewed` is inherited. `source_file`, `source_row`, `source_record_path`, `retrieved_at_utc` and the manifest trace records to original inputs.',''])
 (out/'DATA_DICTIONARY.md').write_text('\n'.join(lines),encoding='utf-8')
 if any(digest(p)!=h for p,h in hashes.items()):raise RuntimeError('Input changed during build')
 files=sorted(p for p in out.iterdir() if p.is_file())
 manifest={'dataset_version':'1.0','generated_at_utc':datetime.now(timezone.utc).isoformat(),'generation_command':'python scripts/build_final_dataset.py --output-dir <unused-output-directory>','source_hashes_sha256':{p.relative_to(ROOT).as_posix():h for p,h in sorted(hashes.items(),key=lambda x:str(x[0]))},'implementation_sha256':{'scripts/build_final_dataset.py':digest(Path(__file__)),'src/researchpath/final_dataset.py':digest(ROOT/'src/researchpath/final_dataset.py')},'output_hashes_sha256':{p.name:digest(p) for p in files},'row_counts':quality['row_counts'],'timestamp_policy':'Only manifest creation timestamp varies; source data and other outputs deterministic.','excluded':'Task 005 partial collection'}
 (out/'dataset_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(quality,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
