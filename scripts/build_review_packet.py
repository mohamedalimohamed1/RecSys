#!/usr/bin/env python3
"""Create a new offline human-review packet; never overwrite an existing packet."""
import argparse
import csv
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.review_packet import DIRECTION_FIELDS,EDGE_FIELDS,SCOPE_HUMAN,EDGE_HUMAN,load_inputs,make_packet,sha

SCOPE_FIELDS=DIRECTION_FIELDS+['candidate_work_count','candidate_note']+SCOPE_HUMAN
EVIDENCE_FIELDS=EDGE_FIELDS+['direction_title','direction_description','direction_inclusion','direction_exclusion','abstract','abstract_missing','source_file','source_row','primary_topic']+EDGE_HUMAN
FLAGS='flag_type direction_id openalex_id related_id warning'.split()
INSTRUCTIONS='''# Human review instructions

This packet contains proposals, not approved directions or student-suitability labels. Only a named human reviewer may fill human decision fields. Keep original IDs, source text and candidate notes unchanged. If external evidence is consulted, record its URL and the basis inspected; keep source metadata unchanged and record corrections in the reason field with a source.

1. Review `direction_scope_review.csv` first. Decide `approve_scope`, `revise_scope`, `reject_scope` or `defer_scope`. Assess problem, boundaries, distinctness and provisional descriptors. Enter a reason, reviewer ID or pseudonym, and ISO 8601 UTC timestamp. If revising, fill the relevant revised fields. Scope approval does not approve any edge.
2. Review each row of `publication_evidence_review.csv` against that specific scope. Use `relevant`, `background_only`, `not_relevant` or `uncertain`. Record what you inspected (`title_only`, `abstract`, `full_text` or `bibliography_verified`), the source URL, reason, reviewer ID and UTC timestamp. The optional evidence strength is 0 (mismatch), 1 (background), 2 (meaningful relevant evidence) or 3 (direct/core evidence); blank means unjudged. These grades are not student suitability ratings. Record bibliographic verification only when actually performed.
3. Recheck edges after scope changes. Resolve whether the identical-title, different-DOI pair represents independent works before counting both. Review the FL survey's boundary and title-only sources. Registration has only one candidate work. Missing year or abstract stays blank until sourced externally; do not overwrite source columns.
4. Preserve separate reviewers' signed copies if there are multiple reviewers; do not average decisions without an adjudication protocol. Return both completed CSVs for a later, separately authorized B2. A row lacking reviewer ID or date is pending.

Promotion rules: scope approval plus at least two distinct independently verified `relevant` works rated at least 2 (or an explicitly documented alternate threshold). `background_only` does not count as direct evidence. No promotion occurs in this packet.

**EXAMPLE ONLY, not a real review:** `human_scope_decision=defer_scope`, `human_scope_reason=Evidence needs inspection`. Real decisions must be the reviewer's own.
'''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalogue-dir',type=Path,default=Path('data/processed/direction_catalogue_pilot'))
    p.add_argument('--normalized-dir',type=Path,default=Path('data/processed/normalized_pilot'))
    p.add_argument('--output-dir',type=Path,default=Path('data/processed/catalogue_review_packet'))
    a=p.parse_args(); cat=a.catalogue_dir.resolve(); norm=a.normalized_dir.resolve(); out=a.output_dir.resolve()
    if any(out==x or out in x.parents or x in out.parents for x in (cat,norm)): p.error('input and output directories must not overlap')
    if out.exists(): raise FileExistsError(f'{out}: output already exists; choose a new path to protect review work')
    d,e,q,w,inputs=load_inputs(cat,norm)
    if len(d)!=6 or len(e)!=15 or len({x['direction_id'] for x in d})!=6 or sum(x['evidence_basis']=='abstract' for x in e)!=13 or sum(x['evidence_basis']=='title_only' for x in e)!=2: raise ValueError('Task 002-A snapshot differs; stop for reconciliation')
    scopes,evidence,flags=make_packet(d,e,q,w)
    extra={'catalogue_audit.json':cat/'catalogue_audit.json','catalogue_evidence_gaps.md':cat/'catalogue_evidence_gaps.md','HUMAN_REVIEW_PROTOCOL.md':ROOT/'agentGuide/docs/HUMAN_REVIEW_PROTOCOL.md','CATALOGUE_REVIEW_RUBRIC.md':ROOT/'agentGuide/docs/CATALOGUE_REVIEW_RUBRIC.md','AGENT_TASK_002_B.md':ROOT/'agentGuide/docs/AGENT_TASK_002_B.md','review_packet.py':ROOT/'src/researchpath/review_packet.py','build_review_packet.py':Path(__file__).resolve()}
    inputs.update(extra); hashes={str(path):sha(path) for path in inputs.values()}
    out.mkdir(parents=True,exist_ok=False)
    for name,fields,rows in [('direction_scope_review.csv',SCOPE_FIELDS,scopes),('publication_evidence_review.csv',EVIDENCE_FIELDS,evidence),('review_flags.csv',FLAGS,flags)]:
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (out/'REVIEW_INSTRUCTIONS.md').write_text(INSTRUCTIONS,encoding='utf-8')
    if any(sha(path)!=hashes[str(path)] for path in inputs.values()): raise RuntimeError('Input changed during packet generation')
    def display(path):
        try:return path.relative_to(ROOT).as_posix()
        except ValueError:return str(path)
    manifest={'schema_version':'1.0.0','generated_at_utc':datetime.now(timezone.utc).isoformat(),'generation_command':'python scripts/build_review_packet.py --catalogue-dir '+display(cat)+' --normalized-dir '+display(norm)+' --output-dir '+display(out),'inputs':{display(path):hashes[str(path)] for path in inputs.values()},'outputs':{name:sha(out/name) for name in ('direction_scope_review.csv','publication_evidence_review.csv','review_flags.csv','REVIEW_INSTRUCTIONS.md')},'counts':{'directions':len(scopes),'candidate_edges':len(evidence),'flags':len(flags),'abstract_based':sum(x['evidence_basis']=='abstract' for x in evidence),'title_only':sum(x['evidence_basis']=='title_only' for x in evidence),'human_reviews':0},'gate':'Human review pending; no promotion','caveat':'Manifest hashes describe the initial blank packet; signed review files will have different hashes and must be preserved.'}
    (out/'review_packet_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(manifest['counts'],indent=2))
if __name__=='__main__': main()
