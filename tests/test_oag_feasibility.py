import csv,importlib.util,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_audit import discover_raw,load_mapping,load_training_text,summarize_annotations,normalized,mapping_candidate,coverage,validate_category

class FeasibilityTests(unittest.TestCase):
 def setUp(self):
  self.path=ROOT/'tests/fixtures/task013_synthetic_oag.json';self.mapping=load_mapping(self.path)
  self.direction={'direction_id':'synthetic-a','title':'Robot control','research_area_tags_json':'["Computer Vision"]'}
 def test_discovery_missing_and_schema(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(FileNotFoundError):discover_raw(d)
   bad=Path(d)/'bad.json';bad.write_text('{"synthetic-scholar": [1]}')
   with self.assertRaises(ValueError):load_mapping(bad)
   txt=Path(d)/'training.txt';txt.write_text('synthetic-scholar-1\nrobotics,vision\n\nsynthetic-scholar-2\nprivacy\n',encoding='utf-8')
   self.assertEqual(load_training_text(txt)['synthetic-scholar-1'],['robotics','vision'])
   txt.write_text('synthetic-scholar\na\n\nsynthetic-scholar\nb\n',encoding='utf-8')
   with self.assertRaises(ValueError):load_training_text(txt)
  self.assertEqual(len(discover_raw(ROOT/'data/collected/raw_data')),8)
 def test_counts_duplicates_and_identifiers(self):
  s=summarize_annotations(self.mapping);self.assertEqual(s['scholars'],3);self.assertEqual(s['annotation_rows'],5);self.assertEqual(s['duplicate_pairs'],1)
  self.assertEqual(s['frequency']['Robot Control'],2);self.assertEqual(s['label_scholars']['Robot Control'],{'synthetic-scholar-1','synthetic-scholar-2'})
  self.assertEqual(s['raw_frequency']['Robot Control'],3)
  self.assertEqual(normalized('  COMPUTer\u00a0 VISION!! '),'computer vision')
 def test_categories_and_unknown_not_negative(self):
  self.assertEqual(mapping_candidate('Robot Control',self.direction)[0],'direct_topical_correspondence')
  self.assertEqual(mapping_candidate('Computer Vision',self.direction)[0],'broader_or_narrower')
  self.assertEqual(mapping_candidate('Robot Planning',self.direction)[0],'ambiguous')
  kind,note=mapping_candidate('Unknown Topic',self.direction);self.assertEqual(kind,'no_demonstrated_correspondence');self.assertIn('not a negative',note)
  self.assertEqual(mapping_candidate('',self.direction)[0],'unavailable_evidence')
  with self.assertRaises(ValueError):validate_category('relevant')
  with self.assertRaises(ValueError):mapping_candidate('a',{**self.direction,'research_area_tags_json':'{'})
 def test_distinct_coverage_and_duplicate_handling(self):
  s=summarize_annotations(self.mapping);rows=[]
  for label in self.mapping['synthetic-scholar-1']:
   cat,_=mapping_candidate(label,self.direction);rows.append({'interest_label_original':label,'direction_id':'synthetic-a','mapping_category':cat})
  c=coverage(rows,s['label_scholars'],['synthetic-a'])['synthetic-a'];self.assertEqual(len(c['scholars']['direct_topical_correspondence']),2)
  self.assertEqual(c,coverage(list(reversed(rows)),s['label_scholars'],['synthetic-a'])['synthetic-a'])
  with self.assertRaises(ValueError):coverage(rows+rows,s['label_scholars'],['synthetic-a'])
 def test_actual_label_reuse_and_missing_truth(self):
  from researchpath.recommendation.dataset_adapter import load_dataset,load_model_views
  t=load_dataset(ROOT/'data/final/dataset_v1');profiles,_=load_model_views(ROOT/'data/model_ready/dataset_v1_task007')
  sid=profiles.iloc[0]['profile_id'];labels=set(t['research_interests.csv'].query('scholar_id == @sid')['interest_label_original']);self.assertEqual(labels,set(profiles.iloc[0]['interests'].split('; ')))
  self.assertNotIn('relevance',t['research_interests.csv'].columns)

if __name__=='__main__':unittest.main()
