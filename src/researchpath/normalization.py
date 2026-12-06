"""Offline, source-faithful normalization of the OAG/OpenAlex pilot."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

INPUTS = {
    'unified_publications.csv': 'record_role oag_author oag_paper_title oag_interest_labels_json openalex_id doi title year date abstract has_abstract authors_json topics_json primary_topic venue is_retracted is_oa source_dataset collected_at_utc discovery_query automated_match_status title_similarity author_similarity possible_duplicate_title has_distinct_doi human_validated_direction thesis_suitability_ground_truth provenance_note'.split(),
    'oag_researcher_interests.csv': 'oag_author interest_label annotation_source original_annotation_type is_future_thesis_suitability_judgment'.split(),
    'pending_match_review.csv': 'sample_id oag_author oag_paper_title openalex_work_id openalex_title title_similarity author_similarity decision api_status provenance'.split(),
}
ROLES = {'oag_publication_enriched': 'oag_enriched', 'openalex_unlinked_literature_candidate': 'unlinked_literature_candidate'}

def read_inputs(directory):
    tables = {}
    for name, required in INPUTS.items():
        path = directory / name
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            missing = set(required) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f'{path}: missing columns: {sorted(missing)}')
            tables[name] = list(reader)
    return tables

def key(value):
    return 'oag:' + hashlib.sha256(value.encode('utf-8')).hexdigest()

def array(value, context, allow_empty=False):
    if not value and allow_empty:
        return []
    try:
        result = json.loads(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{context}: malformed JSON') from exc
    if not isinstance(result, list):
        raise ValueError(f'{context}: expected JSON array')
    return result

def false_flag(value, context):
    if value.strip().lower() not in ('false', '0'):
        raise ValueError(f'{context}: expected false, got {value!r}')

def normalize(tables):
    works = tables['unified_publications.csv']
    interests = tables['oag_researcher_interests.csv']
    pending = tables['pending_match_review.csv']
    scholars, links, pubs, edges = {}, [], [], []
    ids, source_labels, annotated = set(), defaultdict(list), defaultdict(list)
    title_groups = defaultdict(list)
    mismatched_abstracts = []
    for i, row in enumerate(works, 2):
        ctx = f'unified_publications.csv row {i}'
        wid = row['openalex_id']
        if not wid.strip() or wid in ids:
            raise ValueError(f'{ctx}: blank or duplicate OpenAlex ID {wid!r}')
        ids.add(wid)
        if row['record_role'] not in ROLES:
            raise ValueError(f'{ctx}: unknown role {row["record_role"]!r}')
        role = ROLES[row['record_role']]
        for col in ('authors_json', 'topics_json'):
            array(row[col], f'{ctx} {col}')
        labels = array(row['oag_interest_labels_json'], f'{ctx} oag_interest_labels_json', allow_empty=role != 'oag_enriched')
        if row['year'] and (not row['year'].isascii() or not row['year'].isdigit()):
            raise ValueError(f'{ctx}: invalid year')
        for flag in ('human_validated_direction', 'thesis_suitability_ground_truth'):
            false_flag(row[flag], f'{ctx} {flag}')
        flag = row['has_abstract'].strip().lower()
        if flag not in ('true', 'false', '1', '0'):
            raise ValueError(f'{ctx}: invalid has_abstract')
        if (flag in ('true', '1')) != bool(row['abstract'].strip()):
            mismatched_abstracts.append(wid)
        if role == 'oag_enriched':
            name, title = row['oag_author'], row['oag_paper_title']
            if not name.strip() or not title.strip() or row['automated_match_status'] != 'accepted':
                raise ValueError(f'{ctx}: incomplete or unaccepted OAG link')
            if any(not isinstance(label, str) or not label.strip() for label in labels):
                raise ValueError(f'{ctx}: invalid interest label')
            sid = key(name)
            scholars[sid] = {'scholar_id': sid, 'source_author_name': name, 'source_dataset': 'OAG-Bench', 'dataset_split': ''}
            source_labels[name].extend(labels)
            links.append({'scholar_id': sid, 'source_paper_title': title, 'source_paper_key': key(title), 'openalex_id': wid, 'match_status': 'accepted_automatic', 'title_similarity': row['title_similarity'], 'author_similarity': row['author_similarity'], 'source_file': 'unified_publications.csv', 'source_row': str(i), 'provenance_note': row['provenance_note']})
        elif row['oag_author'] or row['oag_paper_title'] or labels or row['automated_match_status'] != 'not_applicable':
            raise ValueError(f'{ctx}: unlinked candidate contains OAG linkage')
        pub = {k: v for k, v in row.items() if k not in ('oag_author', 'oag_paper_title', 'oag_interest_labels_json')}
        pub.update(work_id=wid, work_role=role, publication_year=row['year'], retrieved_at=row['collected_at_utc'], source_file='unified_publications.csv', source_row=str(i))
        pubs.append(pub)
        if row['title'].strip():
            title_groups[row['title'].strip().casefold()].append({'work_id': wid, 'title': row['title'], 'doi': row['doi']})
    pairs = set()
    for i, row in enumerate(interests, 2):
        name, label = row['oag_author'], row['interest_label']
        if key(name) not in scholars or not label.strip():
            raise ValueError(f'oag_researcher_interests.csv row {i}: orphan or empty interest')
        false_flag(row['is_future_thesis_suitability_judgment'], f'interest row {i}')
        pair = (name, label)
        if pair in pairs:
            raise ValueError(f'oag_researcher_interests.csv row {i}: duplicate interest edge')
        pairs.add(pair)
        annotated[name].append(label)
        edges.append({'scholar_id': key(name), 'interest_label_original': label, 'interest_label_normalized': '', **{k: row[k] for k in ('annotation_source', 'original_annotation_type', 'is_future_thesis_suitability_judgment')}, 'source_file': 'oag_researcher_interests.csv', 'source_row': str(i)})
    if {n: Counter(v) for n, v in source_labels.items()} != {n: Counter(v) for n, v in annotated.items()}:
        raise ValueError('Interest table disagrees with attached OAG source labels')
    accepted_pairs = {(r['oag_author'], r['oag_paper_title']) for r in works if r['record_role'] == 'oag_publication_enriched'}
    for i, row in enumerate(pending, 2):
        if (row['oag_author'], row['oag_paper_title']) in accepted_pairs:
            raise ValueError(f'pending_match_review.csv row {i}: unresolved source pair also accepted')
        if row['decision'] not in ('unmatched', 'review', 'review_ambiguous'):
            raise ValueError(f'pending_match_review.csv row {i}: unexpected decision')
    duplicates = [g for g in title_groups.values() if len(g) > 1]
    report = {'counts': {'publications': len(pubs), 'scholars': len(scholars), 'scholar_publications': len(links), 'scholar_interests': len(edges), 'unique_interest_labels': len({e['interest_label_original'] for e in edges}), 'pending_match_review': len(pending), 'abstracts_present': sum(bool(r['abstract'].strip()) for r in works)}, 'roles': dict(Counter(p['work_role'] for p in pubs)), 'pending_decisions': dict(Counter(r['decision'] for r in pending)), 'missing_year_work_ids': [p['work_id'] for p in pubs if not p['year']], 'missing_doi_count': sum(not p['doi'] for p in pubs), 'duplicate_title_groups': duplicates, 'abstract_flag_mismatch_work_ids': mismatched_abstracts, 'assertions': {'unique_nonempty_work_ids': True, 'interest_edges_match_source_arrays': True, 'accepted_links_only': True, 'unlinked_candidates_have_no_scholar': True, 'review_rows_not_promoted': True, 'suitability_and_direction_flags_false': True}, 'warnings': ['Automatic matches require independent review; names are not disambiguated identities.', 'OpenAlex topics are automated metadata; OAG interests are not thesis suitability judgments.']}
    doi_counts = Counter(p['doi'].strip().casefold() for p in pubs if p['doi'].strip())
    report['duplicate_doi_counts'] = {doi: count for doi, count in doi_counts.items() if count > 1}
    if report['missing_year_work_ids']:
        report['warnings'].append('Publication years are missing for some works; values remain blank.')
    if duplicates:
        report['warnings'].append('Some works share a title; all distinct OpenAlex IDs are retained.')
    if mismatched_abstracts:
        report['warnings'].append('Abstract presence flags disagree with text on some works.')
    return {'scholars.csv': list(scholars.values()), 'scholar_interests.csv': edges, 'scholar_publications.csv': links, 'publications.csv': pubs, 'pending_match_review.csv': pending}, report
