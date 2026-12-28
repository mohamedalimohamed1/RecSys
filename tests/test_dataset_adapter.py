import copy,json,sys,tempfile,shutil,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.recommendation.dataset_adapter import load_dataset,validate_relationships,sha256,SCHEMAS

class DatasetAdapterTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.source=ROOT/'data/final/dataset_v1';cls.tables=load_dataset(cls.source)
 def test_source_counts_and_nullable_fields(self):
  t=self.tables;self.assertEqual([len(t[k]) for k in ('researchers.csv','research_interests.csv','researcher_publications.csv','publications.csv','research_directions.csv','direction_publications.csv')],[84,252,84,164,11,71])
  self.assertTrue(any(not y for y in t['publications.csv']['year']))
  self.assertEqual(sha256(self.source/'dataset_manifest.json'),'e3b5a819d1ea0412b7f04965902e79d2310a20553471018906a496a65a3c2570')
 def test_orphan_duplicate_and_changed_metadata(self):
  for case in ('orphan','duplicate','metadata'):
   t={k:v.copy(deep=True) for k,v in self.tables.items()}
   if case=='orphan':t['researcher_publications.csv'].loc[0,'scholar_id']='missing'
   elif case=='duplicate':t['researchers.csv']=__import__('pandas').concat([t['researchers.csv'],t['researchers.csv'].iloc[[0]]],ignore_index=True)
   else:t['direction_publications.csv'].loc[0,'title']='changed'
   with self.assertRaises(ValueError):validate_relationships(t)
 def test_missing_file_and_hash_mismatch(self):
  with tempfile.TemporaryDirectory() as folder:
   dst=Path(folder);shutil.copyfile(self.source/'dataset_manifest.json',dst/'dataset_manifest.json')
   with self.assertRaises(FileNotFoundError):load_dataset(dst)
   for name in SCHEMAS:shutil.copyfile(self.source/name,dst/name)
   (dst/'researchers.csv').write_text('damaged',encoding='utf-8')
   with self.assertRaisesRegex(ValueError,'hash mismatch'):load_dataset(dst)
 def test_invalid_nested_json_is_rejected_after_valid_hash(self):
  with tempfile.TemporaryDirectory() as folder:
   dst=Path(folder);shutil.copyfile(self.source/'dataset_manifest.json',dst/'dataset_manifest.json')
   for name in SCHEMAS:shutil.copyfile(self.source/name,dst/name)
   import pandas as pd
   f=dst/'research_directions.csv';t=pd.read_csv(f,dtype=str,keep_default_na=False);t.loc[0,'methods_json']='{bad';t.to_csv(f,index=False,encoding='utf-8',lineterminator='\n')
   m=json.loads((dst/'dataset_manifest.json').read_text(encoding='utf-8'));m['output_hashes_sha256']['research_directions.csv']=sha256(f);(dst/'dataset_manifest.json').write_text(json.dumps(m),encoding='utf-8')
   with self.assertRaisesRegex(ValueError,'malformed methods_json'):load_dataset(dst)

if __name__=='__main__':unittest.main()
