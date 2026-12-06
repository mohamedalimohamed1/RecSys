#!/usr/bin/env python3
"""Normalize the existing pilot locally, without API calls."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from researchpath.normalization import INPUTS, normalize, read_inputs

VERSION = '1.0.0'
EXPECTED = {'publications': 114, 'scholars': 84, 'scholar_publications': 84, 'scholar_interests': 252, 'unique_interest_labels': 151, 'pending_match_review': 16, 'abstracts_present': 80}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def display(path):
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('data/processed/oag_openalex_100'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/processed/normalized_pilot'))
    parser.add_argument('--strict', action='store_true', help='Fail if current pilot regression counts or flags differ')
    args = parser.parse_args()
    inp, out = args.input_dir.resolve(), args.output_dir.resolve()
    if inp == out or inp in out.parents or out in inp.parents:
        parser.error('Input and output directories must be separate and non-overlapping')
    hashes = {name: digest(inp / name) for name in INPUTS}
    tables, report = normalize(read_inputs(inp))
    deviations = {k: {'expected': v, 'actual': report['counts'][k]} for k, v in EXPECTED.items() if report['counts'][k] != v}
    for name, expected, actual in [('roles', {'oag_enriched': 84, 'unlinked_literature_candidate': 30}, report['roles']), ('pending_decisions', {'review_ambiguous': 8, 'review': 3, 'unmatched': 5}, report['pending_decisions'])]:
        if expected != actual:
            deviations[name] = {'expected': expected, 'actual': actual}
    report['snapshot_regression_deviations'] = deviations
    if deviations:
        report['warnings'].append('Counts differ from the documented expanded-pilot snapshot; inspect input changes.')
    if args.strict and (deviations or report['abstract_flag_mismatch_work_ids']):
        raise ValueError('Strict validation failed: snapshot counts or abstract flags differ')
    out.mkdir(parents=True, exist_ok=True)
    schemas = {
        'scholars.csv': ['scholar_id', 'source_author_name', 'source_dataset', 'dataset_split'],
        'scholar_interests.csv': ['scholar_id', 'interest_label_original', 'interest_label_normalized', 'annotation_source', 'original_annotation_type', 'is_future_thesis_suitability_judgment', 'source_file', 'source_row'],
        'scholar_publications.csv': ['scholar_id', 'source_paper_title', 'source_paper_key', 'openalex_id', 'match_status', 'title_similarity', 'author_similarity', 'source_file', 'source_row', 'provenance_note'],
        'publications.csv': [x for x in INPUTS['unified_publications.csv'] if x not in ('oag_author', 'oag_paper_title', 'oag_interest_labels_json')] + ['work_id', 'work_role', 'publication_year', 'retrieved_at', 'source_file', 'source_row'],
        'pending_match_review.csv': INPUTS['pending_match_review.csv'],
    }
    for name, rows in tables.items():
        with (out / name).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=schemas[name])
            writer.writeheader()
            writer.writerows(rows)
    (out / 'normalization_quality_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = {'schema_version': VERSION, 'generated_at_utc': datetime.now(timezone.utc).isoformat(), 'generation_command': 'python scripts/normalize_pilot.py --input-dir ' + display(inp) + ' --output-dir ' + display(out) + (' --strict' if args.strict else ''), 'git_commit': commit, 'script_version': VERSION, 'implementation_sha256': {display(p): digest(p) for p in [Path(__file__), ROOT / 'src/researchpath/normalization.py']}, 'source_datasets': ['OAG-Bench', 'OpenAlex'], 'inputs': {}, 'outputs': {name: {'path': display(out / name), 'sha256': digest(out / name), 'rows': len(rows)} for name, rows in tables.items()}, 'counts': report['counts'], 'caveats': report['warnings'] + ['Name-based OAG keys are source-scoped, not verified person identities.', 'The 30 literature candidates are unlinked; no human relevance judgments are created.']}
    raw = read_inputs(inp)
    manifest['inputs'] = {name: {'path': display(inp / name), 'sha256': hashes[name], 'rows': len(raw[name])} for name in INPUTS}
    manifest['outputs']['normalization_quality_report.json'] = {'path': display(out / 'normalization_quality_report.json'), 'sha256': digest(out / 'normalization_quality_report.json')}
    if any(digest(inp / name) != hashes[name] for name in INPUTS):
        raise RuntimeError('Input changed during normalization')
    (out / 'data_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['counts'], indent=2))
    print('Snapshot deviations:', json.dumps(deviations))

if __name__ == '__main__':
    main()
