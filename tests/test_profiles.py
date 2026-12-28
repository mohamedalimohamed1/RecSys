import copy,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.recommendation.profiles import user_profile,oag_profiles,append_user_profiles
from researchpath.recommendation.dataset_adapter import load_dataset

class ProfileTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tables=load_dataset(ROOT/'data/final/dataset_v1')
  cls.example=json.loads((ROOT/'tests/fixtures/model_profile_synthetic.json').read_text(encoding='utf-8-sig'))['profile']
 def test_oag_missing_fields_and_authorship_provenance(self):
  rows=oag_profiles(self.tables);self.assertEqual(len(rows),84)
  for row in rows.to_dict('records'):
   self.assertTrue(row['profile_id'].startswith('oag:'))
   self.assertTrue(all(row[k]=='' for k in ('background','skills','previous_projects','preferences')))
   self.assertEqual(len(json.loads(row['interest_annotations_json'])),3)
   hist=json.loads(row['researcher_publications_json']);self.assertEqual(len(hist),1);self.assertEqual(hist[0]['match_status'],'accepted_automatic')
   self.assertEqual(json.loads(row['field_provenance_json'])['skills'],'not_documented')
 def test_user_profile_types_and_provenance(self):
  row=user_profile(self.example);self.assertEqual(row['interests'],'Machine Learning; Cybersecurity');self.assertEqual(row['preferences'],'');self.assertEqual(row['profile_source'],'user_self_reported')
  self.assertEqual(json.loads(row['field_provenance_json'])['background'],'user_self_reported')
  self.assertEqual(user_profile({'profile_id':'x'})['skills'],'')
  for bad in ({'profile_id':'x','skills':[123]},{'profile_id':'x','skills':['A; B']},{'profile_id':'x','background':['x']},{'profile_id':''},{'profile_id':'x','unknown':1}):
   with self.assertRaises(ValueError):user_profile(bad)
 def test_user_id_collision_rejected(self):
  oag=oag_profiles(self.tables)
  with self.assertRaises(ValueError):append_user_profiles(oag,[{'profile_id':oag.iloc[0]['profile_id']}])

if __name__=='__main__':unittest.main()
