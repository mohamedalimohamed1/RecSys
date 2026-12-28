#!/usr/bin/env python3
"""Recommend catalogue directions using an existing content ranker."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from researchpath.recommendation.pipeline import create_pipeline, load_inputs
from researchpath.recommendation.profiles import user_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['tfidf','semantic','hybrid'], default='tfidf')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--profile-id')
    group.add_argument('--profile-json', type=Path)
    parser.add_argument('--dataset-dir', type=Path, default=ROOT / 'data/model_ready/dataset_v1_task007')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--output', type=Path, help='Optional JSON or CSV file; may contain private information')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    profiles, directions, evidence, _ = load_inputs(args.dataset_dir)
    if args.profile_json:
        profile = user_profile(json.loads(args.profile_json.read_text(encoding='utf-8-sig')))
    else:
        selected = profiles[profiles.profile_id == args.profile_id]
        if len(selected) != 1:
            raise ValueError(f'Unknown profile ID: {args.profile_id}')
        profile = selected.iloc[0]
    result = create_pipeline(args.model, directions, evidence).recommend(profile, args.top_k)
    if args.output:
        output = args.output.resolve()
        protected = [args.dataset_dir.resolve(), (ROOT / 'data').resolve(), (ROOT / 'agentGuide').resolve(), (ROOT / 'Reports').resolve()]
        if any(output == p or p in output.parents for p in protected):
            raise ValueError('Output cannot be inside a protected data or project directory')
        if args.profile_json and output == args.profile_json.resolve():
            raise ValueError('Output cannot overwrite profile input')
        if output.suffix.lower() not in ('.json', '.csv'):
            raise ValueError('Output must have a .json or .csv extension')
        output.parent.mkdir(parents=True, exist_ok=True)
        mode = 'w' if args.overwrite else 'x'
        with output.open(mode, encoding='utf-8', newline='') as f:
            if output.suffix.lower() == '.json':
                json.dump(result, f, ensure_ascii=False, indent=2); f.write('\n')
            else:
                fields = ['profile_id','status','rank','direction_id','title','description','score','methods','skills','contributing_terms','supporting_publications','publication_evidence_status']
                if args.model in ('semantic','hybrid'):
                    fields = [field for field in fields if field != 'contributing_terms'] + ['model','explanation']
                if args.model == 'hybrid':
                    fields += ['semantic_score','skill_overlap','interest_overlap','skill_status','interest_status','matched_skills','matched_interests','weighted_contributions','weights']
                writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
                if not result['recommendations']:
                    writer.writerow({'profile_id':result['profile_id'], 'status':result['status'], **({'model':args.model} if args.model != 'tfidf' else {})})
                for row in result['recommendations']:
                    writer.writerow({'status':result['status'], **({'model':args.model} if args.model != 'tfidf' else {}), **{k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list,dict)) else v for k, v in row.items()}})
    label = {'tfidf':'TF-IDF + cosine','semantic':'Sentence-BERT + cosine','hybrid':'Profile-aware hybrid'}[args.model]
    print(f"Profile: {result['profile_id']} | {label} | status: {result['status']}")
    for row in result['recommendations']:
        print(f"\n{row['rank']}. {row['title']} ({row['score']:.6f})\n   {row['description']}\n   Methods: {row['methods']}\n   Skills: {row['skills']}")
        if args.model == 'tfidf': print('   Contributing terms:', ', '.join(x['term'] for x in row['contributing_terms']) or 'none')
        else: print('   Explanation:', row['explanation'])
        if args.model == 'hybrid':
            print(f"   Components: semantic={row['semantic_score']:.6f}, skills={row['skill_overlap']:.6f} ({row['skill_status']}), interests={row['interest_overlap']:.6f} ({row['interest_status']})")
            print('   Weighted contributions:', row['weighted_contributions'])
        if not row['supporting_publications']: print('   Supporting evidence: unavailable')
        for paper in row['supporting_publications']:
            print(f"   - {paper['title']} | {paper['openalex_id']} | machine-screened, unverified")
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, RuntimeError, json.JSONDecodeError) as exc:
        print(f'Error: {exc}', file=sys.stderr); sys.exit(2)
