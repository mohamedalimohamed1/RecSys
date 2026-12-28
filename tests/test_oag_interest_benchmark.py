"""Synthetic-only unit tests for Task 014 benchmark construction safeguards."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from researchpath.benchmarks.oag_interest import candidates, load_mapping, mask, mask_pattern, norm, splits, stable

class InterestBenchmarkTests(unittest.TestCase):
    def test_valid_source_and_original_key(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'input.json'; p.write_text(json.dumps({'Key A':['Title']}),encoding='utf-8')
            self.assertEqual(load_mapping(p),{'Key A':['Title']})

    def test_malformed_and_duplicate_key(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'input.json'
            for text in ['[]','{"a": "not list"}','{"a": [], "a": []}','{"": []}']:
                p.write_text(text,encoding='utf-8')
                with self.assertRaises(ValueError): load_mapping(p)

    def test_candidate_stability_and_collision(self):
        a=candidates(['alpha','Beta'])
        self.assertEqual(a,candidates(['Beta','alpha']))
        self.assertEqual(a[0]['interest_id'],'interest:'+stable('alpha'))
        with self.assertRaises(ValueError): candidates([' A ','a'])

    def test_split_reproducible_and_pilot_excluded(self):
        a=splits(['a','b','c','d','e','f','g','h','i','j'],{'b'},14014)
        self.assertEqual(a,splits(reversed(list('abcdefghij')),{'b'},14014))
        self.assertNotIn('b',a)
        self.assertEqual(len(a),9)
        self.assertEqual(set(a.values()),{'train','validation','heldout'})

    def test_mask_full_fixed_vocabulary_not_own_labels(self):
        p=mask_pattern(['machine learning','deep learning'])
        a,terms=mask('Machine Learning and DEEP learning',p)
        self.assertEqual(len(terms),2); self.assertNotRegex(a,p)

    def test_longest_and_boundaries(self):
        p=mask_pattern(['learning','machine learning'])
        out,terms=mask('Machine learning, relearning and learning.',p)
        self.assertEqual(terms,['Machine learning','learning'])
        self.assertIn('relearning',out); self.assertIn(',',out)

    def test_normalization_and_fully_masked(self):
        self.assertEqual(norm('  Ａ\tB  '),'A B')
        text,terms=mask('learning',mask_pattern(['learning']))
        self.assertEqual(terms,['learning']); self.assertFalse(any(c.isalnum() for c in text))

    def test_nonmatching_punctuation_variant_documented(self):
        text,terms=mask('machine-learning',mask_pattern(['machine learning']))
        self.assertEqual(terms,[]); self.assertEqual(text,'machine-learning')

class AdapterTests(unittest.TestCase):
    def test_schema_and_no_annotation_reads(self):
        from researchpath.benchmarks.oag_interest_loader import load_interest_model_views
        from researchpath.data import profile_text, direction_text
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'profiles_masked.csv').write_text('profile_id,background,interests,skills,previous_projects,preferences\np1,source title,,,,\n',encoding='utf-8')
            (root/'candidate_interests.csv').write_text('interest_id,source_label\ninterest:1,alpha\n',encoding='utf-8')
            (root/'split_assignments.csv').write_text('profile_id,split\np1,train\n',encoding='utf-8')
            profiles,items=load_interest_model_views(root,split='train')
            self.assertIn('source title',profile_text(profiles.iloc[0]))
            self.assertIn('alpha',direction_text(items.iloc[0]))
            self.assertEqual(items.iloc[0]['direction_id'],'interest:1')
            self.assertEqual(len(load_interest_model_views(root,split='heldout')[0]),0)
            with self.assertRaises(ValueError): load_interest_model_views(root,representation='bad')
            with self.assertRaises(ValueError): load_interest_model_views(root,split='bad')

class SyntheticIntegrationTests(unittest.TestCase):
    def test_build_validation_reproducibility_and_tampering(self):
        import csv
        from unittest.mock import patch
        import researchpath.benchmarks.oag_interest as mod
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); raw=root/'raw'; raw.mkdir(); pilot=root/'pilot.csv'
            keys=['synthetic_key_%03d'%i for i in range(100)]
            with pilot.open('w',encoding='utf-8',newline='') as f:
                w=csv.writer(f);w.writerow(['source_author_name']);w.writerows([[k] for k in keys[:84]])
            papers={k:['synthetic unique history '+str(i),'shared synthetic publication'] for i,k in enumerate(keys)}
            labels={k:['alpha','beta','gamma'] for k in keys}
            for name,obj in [('t_author_paper.json',papers),('t_author_interest.json',labels),('p_author_paper_final.json',{'unlabeled_key':['external title']})]:
                (raw/name).write_text(json.dumps(obj),encoding='utf-8')
            (raw/'labels.txt').write_text('alpha\nbeta\ngamma\ndelta\n',encoding='utf-8')
            (raw/'training.txt').write_text('\n\n'.join(k+'\nalpha,beta,gamma' for k in keys),encoding='utf-8')
            hashes={name:mod.digest(raw/name) for name in mod.SOURCE_FILES}
            with patch.object(mod,'PILOT',pilot),patch.object(mod,'check_sources',return_value=hashes):
                first=mod.build(raw,root/'one',14014); mod.build(raw,root/'two',14014)
                self.assertEqual(first['candidate_count'],4)
                self.assertEqual(first['positive_count'],48)
                self.assertEqual({x.name:mod.digest(x) for x in (root/'one').iterdir()},{x.name:mod.digest(x) for x in (root/'two').iterdir()})
                self.assertEqual({name:mod.digest(raw/name) for name in mod.SOURCE_FILES},hashes)
                assigns=mod.read_csv(root/'one/split_assignments.csv')
                self.assertFalse(set(keys[:84]) & {x['source_key'] for x in assigns})
                positives=mod.read_csv(root/'one/source_label_positives.csv')
                self.assertTrue(all(x['other_labels_status']=='unjudged' for x in positives))
                self.assertTrue(all(x['source_label']!='delta' for x in positives))
                self.assertFalse(any('alpha' in x['background'] for x in mod.read_csv(root/'one/profiles_masked.csv')))
                overlaps=mod.read_csv(root/'one/publication_overlap_report.csv')
                self.assertTrue(any(int(x['shared_title_strings'])>0 for x in overlaps if x['stage']=='before'))
                self.assertTrue(all(int(x['shared_title_strings'])==0 for x in overlaps if x['stage']=='after'))
                target=root/'one/profiles_masked.csv';target.write_text(target.read_text(encoding='utf-8')+'changed',encoding='utf-8')
                with self.assertRaises(ValueError): mod.validate(root/'one',raw)

if __name__=='__main__': unittest.main()
