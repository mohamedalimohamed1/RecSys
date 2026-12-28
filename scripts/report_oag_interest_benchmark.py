"""Produce deterministic Task 014 preparation analyses from a validated benchmark."""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest import digest,read_csv,write_csv,write_json,check_sources

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1')
p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task014_oag_benchmark_v1')
p.add_argument('--comparison-dir',type=Path,required=True)
a=p.parse_args(); b=a.benchmark_dir; o=a.output_dir
if o.exists(): raise FileExistsError('Report output already exists')
m=json.loads((b/'manifest.json').read_text(encoding='utf-8')); check_sources(ROOT/'data/collected/raw_data')
for name,h in m['output_sha256'].items():
    if digest(b/name)!=h: raise ValueError('Benchmark hash mismatch: '+name)
files=sorted(x.name for x in b.iterdir() if x.is_file())
if files != sorted(x.name for x in a.comparison_dir.iterdir() if x.is_file()) or any(digest(b/x)!=digest(a.comparison_dir/x) for x in files): raise ValueError('Non-reproducible output')
o.mkdir(parents=True)
meta=read_csv(b/'profile_metadata.csv'); assignments=read_csv(b/'split_assignments.csv'); freq=read_csv(b/'label_frequencies.csv'); overlaps=read_csv(b/'publication_overlap_report.csv'); terms=read_csv(b/'masked_term_counts.csv')
summary=[]; maskstats=[]; completeness=[]
for split in ('train','validation','heldout'):
    rows=[r for r in meta if r['split']==split]; usable=[r for r in rows if r['usable']=='true']
    count=lambda k:sum(int(r[k]) for r in rows)
    summary.append({'split':split,'assigned_before_quarantine':len(rows),'usable_profiles':len(usable),'quarantined':len(rows)-len(usable),'positive_annotations':len(usable)*3,'distinct_observed_labels':sum(int(x[split])>0 for x in freq)})
    tokens=count('original_tokens'); titles=count('selected_title_count')
    maskstats.append({'split':split,'profiles':len(rows),'profiles_with_masked_terms':sum(int(x['masked_occurrences'])>0 for x in rows),'masked_occurrences':count('masked_occurrences'),'selected_titles':titles,'affected_titles':count('titles_affected'),'original_tokens':tokens,'retained_tokens':count('retained_tokens'),'token_retention_fraction':round(count('retained_tokens')/tokens,6) if tokens else 0,'affected_profile_fraction':round(sum(int(x['masked_occurrences'])>0 for x in rows)/len(rows),6) if rows else 0,'affected_title_fraction':round(count('titles_affected')/titles,6) if titles else 0,'empty_or_fully_masked':len(rows)-len(usable),'empty_before_masking':sum(not int(x['original_tokens']) for x in rows),'emptied_by_masking':sum(int(x['original_tokens'])>0 and not int(x['retained_tokens']) for x in rows),'nearly_empty_under_five_tokens':sum(int(x['retained_tokens'])<5 for x in rows)})
    lengths=sorted(int(x['masked_characters']) for x in usable)
    completeness.append({'split':split,'source_titles':count('source_title_count'),'missing_titles':count('missing_title_count'),'within_key_duplicates':count('within_key_duplicate_count'),'cross_split_removed':count('cross_split_removed_count'),'selected_titles':titles,'profiles_with_selection_truncation':sum(x['selection_truncated']=='true' for x in rows),'masked_chars_min':lengths[0] if lengths else 0,'masked_chars_median':lengths[len(lengths)//2] if lengths else 0,'masked_chars_p90':lengths[int((len(lengths)-1)*.9)] if lengths else 0,'masked_chars_max':lengths[-1] if lengths else 0})
# Cross-key sharing is counted separately from within-key duplicates.
from collections import defaultdict
by_title=defaultdict(set)
for row in read_csv(b/'publication_titles.csv'):
    if row['overlap_key']: by_title[row['overlap_key']].add(row['profile_id'])
shared_keys=[keys for keys in by_title.values() if len(keys)>1]
overlaps.append({'pair':'all_assigned_keys__different_keys','stage':'before','shared_title_strings':len(shared_keys),'left_affected_keys':len(set().union(*shared_keys)) if shared_keys else 0,'right_affected_keys':''})
for name,rows in [('split_summary.csv',summary),('masking_analysis.csv',maskstats),('title_overlap_analysis.csv',overlaps),('profile_completeness_report.csv',completeness)]: write_csv(o/name,rows,list(rows[0]))
write_json(o/'candidate_vocabulary_summary.json',{'candidates':m['candidate_count'],'normalization_collisions':0,'vocabulary_source_sha256':m['source_sha256']['labels.txt'],'candidate_universe_sha256':digest(b/'candidate_interests.csv'),'split_distinct_labels':{r['split']:r['distinct_observed_labels'] for r in summary},'heavily_masked_terms':sorted(terms,key=lambda x:-int(x['occurrences']))[:30]})
write_json(o/'source_provenance.json',{'source_sha256':m['source_sha256'],'task013_manifest_sha256':m['task013_manifest_sha256'],'frozen_manifest_sha256':m['frozen_manifest_sha256'],'pilot_researchers_sha256':m['pilot_researchers_sha256'],'implementation_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in [ROOT/'src/researchpath/benchmarks/oag_interest.py',ROOT/'src/researchpath/benchmarks/oag_interest_loader.py',ROOT/'scripts/prepare_oag_interest_benchmark.py',ROOT/'scripts/validate_oag_interest_benchmark.py']},'note':'Local name keys are not verified identities. No source release identity verified.'})
write_json(o/'benchmark_manifest.json',m)
(o/'partial_label_protocol.md').write_text('# Partial-label protocol\n\nEach key has three source-observed positives. Every other candidate is unjudged, not negative. A future observed-interest recovery@3 is the count of the three recorded labels in the top three divided by three; recovery@5 uses top five and the same denominator. This recovers only observed annotations, not exhaustive relevance. The complete-pool direction evaluator is inapplicable without new justified judgments. No metrics were calculated.\n',encoding='utf-8')
(o/'model_compatibility_report.md').write_text('# Model compatibility\n\n`researchpath.benchmarks.oag_interest_loader.load_interest_model_views` supplies existing profile and candidate text schemas without loading annotations. The background column technically carries source paper-title text; it is not evidence of a degree. Interest, skill, project and preference inputs are empty. Candidate direction_id fields are interest namespace IDs, not the 11 research directions. TF-IDF and Sentence-BERT can consume the resulting text. Fixed hybrid weights remain unchanged; absent skill/interest inputs leave only its semantic contribution, potentially yielding identical rankings subject to clipping and ties. Candidate labels are unmasked while profiles are masked, causing a distribution shift. Fit any later model only on training data and tune only on validation. No models are fitted here.\n',encoding='utf-8')
(o/'benchmark_preparation_report.md').write_text('# OAG internal interest benchmark\n\nThe benchmark predicts historical source interests from local publication title text, not thesis suitability. It excludes all 84 pilot name keys, uses split-by-name-key, and preserves source titles and positive annotations separately. Exact title overlap is controlled as described in `docs/task014_benchmark_policy.md`. Candidate labels derive from the full local fixed vocabulary. Test-side records are unlabeled and not used as labeled profiles.\n\nRead the split, masking, overlap, completeness and vocabulary files for counts and the manifest for hashes. Masking is label-independent and exact under its declared matching rule; synonyms, variants and title-derived inference can remain. Name keys are not verified people; shared title strings are not verified publication identities. Prior pretrained-model exposure and exact source release provenance are unknown.\n',encoding='utf-8')
(o/'verification_report.md').write_text('# Reproducibility verification\n\nIndependent benchmark output directories were generated from the same source and seed and all '+str(len(files))+' files matched byte-for-byte, including manifests. Source and frozen dataset hashes were checked by both builds and validation. No model scores were calculated. Run `python -m unittest discover -s tests -v`, `python scripts/test_pilot.py`, and `python -m compileall -q src scripts tests` for software verification.\n',encoding='utf-8')
print('reports:',o,'matching files:',len(files))
