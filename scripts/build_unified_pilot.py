#!/usr/bin/env python3
"""Build a provenance-preserving OAG-Bench + OpenAlex pilot from five CSV exports.

Usage:
    python build_unified_pilot.py --input-dir . --output-dir pilot_unified

All records come directly from the supplied exports. Missing metadata remain blank;
research-interest labels are NEVER interpreted as future thesis suitability judgments.
"""
import argparse
import collections
import csv
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

INPUTS = [
    'oag_openalex_accepted_joins.csv',
    'oag_openalex_match_audit.csv',
    'openalex_matched_works.csv',
    'openalex_recent_candidate_works.csv',
    'request_manifest.csv',
]


def read_csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def norm_title(s):
    s = unicodedata.normalize('NFKD', s or '').casefold()
    return re.sub(r'[^a-z0-9]+', ' ', s).strip()


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build(input_dir, output_dir):
    missing = [fn for fn in INPUTS if not (input_dir / fn).is_file()]
    if missing:
        raise FileNotFoundError('Missing input CSV files: ' + ', '.join(missing))
    output_dir.mkdir(parents=True, exist_ok=True)

    joins, audit, matched, recent, manifest = [read_csv(input_dir / fn) for fn in INPUTS]
    matched_by_id = {w['openalex_id']: w for w in matched}
    accepted_audit = {a['openalex_work_id']: a for a in audit if a['decision'] == 'accepted'}
    accepted_ids = [j['openalex_work_id'] for j in joins]

    if len(matched_by_id) != len(matched) or len(set(accepted_ids)) != len(joins):
        raise ValueError('Duplicate OpenAlex work IDs in matched works or accepted joins')
    if set(accepted_ids) != set(accepted_audit) or set(accepted_ids) != set(matched_by_id):
        raise ValueError('Accepted joins do not agree with match audit and matched works')
    if len({w['openalex_id'] for w in recent}) != len(recent):
        raise ValueError('Duplicate OpenAlex IDs within recent literature')
    if set(accepted_ids) & {w['openalex_id'] for w in recent}:
        raise ValueError('OpenAlex work overlaps between matched and recent collections: review required')
    if any(j['labels_are_thesis_suitability_ground_truth'].strip().lower() not in ('false','0') for j in joins):
        raise ValueError('Unexpected thesis suitability ground truth flag')
    if any(w.get('is_suitability_label', '').strip().lower() not in ('false','0') for w in recent):
        raise ValueError('Unexpected suitability labels in recent literature')

    normalized_counts = collections.Counter(norm_title(w['title']) for w in recent)
    col = ['record_role', 'oag_author', 'oag_paper_title', 'oag_interest_labels_json',
           'openalex_id', 'doi', 'title', 'year', 'date', 'abstract', 'has_abstract',
           'authors_json', 'topics_json', 'primary_topic', 'venue', 'is_retracted',
           'is_oa', 'source_dataset', 'collected_at_utc', 'discovery_query',
           'automated_match_status', 'title_similarity', 'author_similarity',
           'possible_duplicate_title', 'has_distinct_doi', 'human_validated_direction',
           'thesis_suitability_ground_truth', 'provenance_note']

    all_rows = []
    for j in joins:
        mid = j['openalex_work_id']
        w, a = matched_by_id[mid], accepted_audit[mid]
        all_rows.append({
            'record_role': 'oag_publication_enriched',
            'oag_author': j['oag_author'],
            'oag_paper_title': j['oag_paper_title'],
            'oag_interest_labels_json': j['oag_existing_interest_labels_json'],
            **{k: w.get(k, '') for k in ['doi','title','year','date','abstract','has_abstract','authors_json','topics_json','primary_topic','venue','is_retracted','is_oa','source_dataset','collected_at_utc']},
            'openalex_id': mid,
            'discovery_query': '',
            'automated_match_status': a['decision'],
            'title_similarity': a['title_similarity'],
            'author_similarity': a['author_similarity'],
            'possible_duplicate_title': 'False',
            'has_distinct_doi': '',
            'human_validated_direction': 'False',
            'thesis_suitability_ground_truth': 'False',
            'provenance_note': 'OAG-Bench author/publication/interest + OpenAlex work metadata; automated match, not manually validated'
        })

    for w in recent:
        all_rows.append({
            'record_role': 'openalex_unlinked_literature_candidate',
            'oag_author': '', 'oag_paper_title': '', 'oag_interest_labels_json': '',
            **{k: w.get(k, '') for k in ['doi','title','year','date','abstract','has_abstract','authors_json','topics_json','primary_topic','venue','is_retracted','is_oa','source_dataset','collected_at_utc']},
            'openalex_id': w['openalex_id'],
            'discovery_query': w['discovery_query'],
            'automated_match_status': 'not_applicable',
            'title_similarity': '', 'author_similarity': '',
            'possible_duplicate_title': str(normalized_counts[norm_title(w['title'])] > 1),
            'has_distinct_doi': '',
            'human_validated_direction': w['is_human_validated_for_direction'],
            'thesis_suitability_ground_truth': w['is_suitability_label'],
            'provenance_note': 'OpenAlex discovery candidate; not linked to an OAG scholar; direction relevance unvalidated'
        })

    by_norm = collections.defaultdict(list)
    for w in recent:
        by_norm[norm_title(w['title'])].append(w)
    collision_ids = {w['openalex_id'] for grp in by_norm.values() if len(grp) > 1 for w in grp if len({x['doi'] for x in grp}) > 1}
    for row in all_rows:
        if row['openalex_id'] in collision_ids:
            row['has_distinct_doi'] = 'True'

    write_csv(output_dir / 'unified_publications.csv', col, all_rows)

    interest_rows = []
    for j in joins:
        labels = json.loads(j['oag_existing_interest_labels_json'])
        if not isinstance(labels, list):
            raise ValueError('Interest labels must be a JSON array')
        for label in labels:
            interest_rows.append({
                'oag_author': j['oag_author'],
                'interest_label': label,
                'annotation_source': 'OAG-Bench',
                'original_annotation_type': 'research_interest',
                'is_future_thesis_suitability_judgment': 'False',
            })
    write_csv(output_dir / 'oag_researcher_interests.csv',
              ['oag_author','interest_label','annotation_source','original_annotation_type','is_future_thesis_suitability_judgment'], interest_rows)

    review_rows = [x for x in audit if x['decision'] != 'accepted']
    write_csv(output_dir / 'pending_match_review.csv',
              ['sample_id','oag_author','oag_paper_title','openalex_work_id','openalex_title','title_similarity','author_similarity','decision','api_status','provenance'], review_rows)

    report = {
        'source_files_sha256': {fn: sha256(input_dir / fn) for fn in INPUTS},
        'input_row_counts': dict(zip(INPUTS, map(len, [joins,audit,matched,recent,manifest]))),
        'match_decisions': dict(collections.Counter(x['decision'] for x in audit)),
        'unified_publications': len(all_rows),
        'oag_publication_enriched': len(joins),
        'openalex_unlinked_literature_candidates': len(recent),
        'oag_distinct_researchers_in_sample': len({j['oag_author'] for j in joins}),
        'oag_existing_interest_assignments': len(interest_rows),
        'accepted_abstracts': sum(w['has_abstract'].strip().lower() in ('true','1') for w in matched),
        'recent_abstracts': sum(w['has_abstract'].strip().lower() in ('true','1') for w in recent),
        'accepted_without_doi': sum(not w['doi'] for w in matched),
        'accepted_without_year': sum(not w['year'] for w in matched),
        'accepted_without_venue': sum(not w['venue'] for w in matched),
        'recent_duplicate_normalized_title_groups': [
            [{'openalex_id':w['openalex_id'],'doi':w['doi'],'title':w['title']} for w in grp]
            for grp in by_norm.values() if len(grp) > 1
        ],
        'recent_by_discovery_query': dict(collections.Counter(w['discovery_query'] for w in recent)),
        'recent_works_marked_retracted': sum(w['is_retracted'].strip().lower() in ('true','1') for w in recent),
        'caveat': 'This is a small, selected pilot, not representative population-level coverage. Existing OAG interests are not future thesis suitability labels. All joins are automated and require spot checking.',
    }
    (output_dir / 'pilot_quality_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('.'))
    parser.add_argument('--output-dir', type=Path, default=Path('pilot_unified'))
    args = parser.parse_args()
    result = build(args.input_dir, args.output_dir)
    print('Created:', args.output_dir.resolve())
    print(json.dumps({k:result[k] for k in ['unified_publications','oag_publication_enriched','openalex_unlinked_literature_candidates','oag_existing_interest_assignments','accepted_abstracts','recent_abstracts']},indent=2))
