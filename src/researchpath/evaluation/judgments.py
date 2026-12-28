"""Validate independent human ratings and retain their resolution provenance."""
from collections import defaultdict
import pandas as pd

RAW_COLUMNS={'profile_id','direction_id','annotator_id','relevance','unable_to_judge','comment','rubric_version'}
ADJ_COLUMNS={'profile_id','direction_id','relevance','adjudicator_id','rationale'}
RUBRIC_VERSION='task011-v1'


def _grade(value):
    value=str(value).strip()
    if value not in ('0','1','2','3'):raise ValueError('relevance must be an integer 0–3')
    return int(value)


def resolve_judgments(raw, profiles, directions, adjudications=None):
    """Only resolve single, unanimous, or explicitly adjudicated observed ratings.

    Unfilled and unable-to-judge rows are never treated as zero. Conflicting or
    uncertain ratings require a separate, documented human adjudication.
    """
    if not RAW_COLUMNS.issubset(raw.columns):raise ValueError('judgments missing required columns')
    profile_ids=set(profiles);direction_ids=set(directions)
    if not profile_ids or not direction_ids:raise ValueError('profile and candidate pools must be nonempty')
    grouped=defaultdict(list);seen=set();blank_rows=0
    for row in raw.fillna('').to_dict('records'):
        pid=str(row['profile_id']).strip();did=str(row['direction_id']).strip();aid=str(row['annotator_id']).strip()
        grade=str(row['relevance']).strip();unable=str(row['unable_to_judge']).strip().lower();rubric=str(row['rubric_version']).strip()
        if pid not in profile_ids or did not in direction_ids:raise ValueError('unknown profile or direction ID')
        if not grade and not unable:
            if rubric not in ('',RUBRIC_VERSION):raise ValueError('unexpected rubric version')
            blank_rows+=1;continue
        if not aid or rubric!=RUBRIC_VERSION:raise ValueError('annotator ID and exact rubric version are required')
        key=(pid,did,aid)
        if key in seen:raise ValueError('duplicate judgment from same annotator')
        seen.add(key)
        if unable not in ('true','false'):raise ValueError('unable_to_judge must be true or false')
        if unable=='true':
            if grade:raise ValueError('unable-to-judge cannot have a relevance grade')
            parsed=None
        else:parsed=_grade(grade)
        grouped[(pid,did)].append({'annotator_id':aid,'relevance':parsed,'unable_to_judge':unable=='true'})
    adjudicated={}
    if adjudications is not None:
        if not ADJ_COLUMNS.issubset(adjudications.columns):raise ValueError('adjudications missing required columns')
        for row in adjudications.fillna('').to_dict('records'):
            key=(str(row['profile_id']).strip(),str(row['direction_id']).strip())
            if key[0] not in profile_ids or key[1] not in direction_ids:raise ValueError('unknown adjudication ID')
            if key in adjudicated:raise ValueError('duplicate adjudication')
            if not grouped[key]:raise ValueError('adjudication requires at least one raw judgment')
            judge=str(row['adjudicator_id']).strip();reason=str(row['rationale']).strip()
            if not judge or not reason:raise ValueError('adjudicator ID and rationale required')
            adjudicated[key]={'relevance':_grade(row['relevance']),'adjudicator_id':judge,'rationale':reason}
    resolved=[];unresolved=[]
    for pid in sorted(profile_ids):
        for did in sorted(direction_ids):
            key=(pid,did);ratings=grouped.get(key,[]);grades={x['relevance'] for x in ratings if x['relevance'] is not None}
            uncertain=any(x['unable_to_judge'] for x in ratings)
            conflict=len(grades)>1
            record={'profile_id':pid,'direction_id':did,'annotator_ids':sorted(x['annotator_id'] for x in ratings),'annotator_count':len(ratings),'raw_grades':sorted(grades),'has_unable_to_judge':uncertain,'has_disagreement':conflict}
            if key in adjudicated:
                record.update(relevance=adjudicated[key]['relevance'],resolution='explicit_human_adjudication',adjudication=adjudicated[key]);resolved.append(record)
            elif not ratings or uncertain or conflict or not grades:
                record['reason']='missing' if not ratings else ('unable_to_judge' if uncertain else 'disagreement');unresolved.append(record)
            else:
                record.update(relevance=next(iter(grades)),resolution='single_annotator' if len(ratings)==1 else 'unanimous',adjudication=None);resolved.append(record)
    complete=[pid for pid in sorted(profile_ids) if all(x['profile_id']!=pid for x in unresolved)]
    report={'candidate_count':len(direction_ids),'profile_count':len(profile_ids),'expected_pairs':len(profile_ids)*len(direction_ids),'observed_judgments':len(seen),'blank_template_rows':blank_rows,'resolved_pairs':len(resolved),'unresolved_pairs':len(unresolved),'complete_profiles':complete,'incomplete_profiles':sorted(profile_ids-set(complete)),'unresolved':unresolved,'resolution_policy':'single observation or unanimous grades; uncertainty/disagreement requires explicit human adjudication; never average grades'}
    return resolved,report
