import json,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.recommendation.pipeline import create_pipeline
from researchpath.recommendation.models.hybrid import HybridRanker
from researchpath.recommendation.profiles import user_profile

class FakeEncoder:
 def __init__(self,*args,**kwargs):self.calls=[]
 def encode(self,texts,normalize_embeddings,show_progress_bar):
  self.calls.append(list(texts));return np.array([[0.,1.] if 'vision' in x else [1.,0.] for x in texts])

class HybridTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  data=json.loads((ROOT/'tests/fixtures/task010_synthetic_catalogue.json').read_text());cls.d=pd.DataFrame(data['directions']);cls.e=pd.DataFrame(data['evidence'])
 def setUp(self):
  fake=types.ModuleType('sentence_transformers');fake.SentenceTransformer=FakeEncoder;self.patcher=patch.dict(sys.modules,{'sentence_transformers':fake});self.patcher.start();self.pipe=create_pipeline('hybrid',self.d,self.e)
 def tearDown(self):self.patcher.stop()
 def test_components_and_ties(self):
  profile=user_profile({'profile_id':'synthetic','interests':['ROBOTICS'],'skills':[' Python ']})
  result=self.pipe.recommend(profile,3);rows=result['recommendations'];self.assertEqual([x['direction_id'] for x in rows],['a','b','c'])
  a=rows[0];self.assertEqual(a['semantic_score'],1.0);self.assertEqual(a['skill_overlap'],0.5);self.assertEqual(a['interest_overlap'],0.5)
  self.assertAlmostEqual(a['score'],0.65+0.25*0.5+0.10*0.5);self.assertAlmostEqual(a['score'],sum(a['weighted_contributions'].values()))
  self.assertEqual(a['matched_skills'],['python']);self.assertEqual(a['matched_interests'],['robotics']);self.assertEqual(a['skill_status'],'overlap');self.assertEqual(len(a['supporting_publications']),1)
  self.pipe.recommend(profile,3);self.assertEqual(len(self.pipe.ranker.model.calls),3)
 def test_missing_no_overlap_and_empty(self):
  result=self.pipe.recommend(user_profile({'profile_id':'x','interests':['robotics']}),3)['recommendations'][0]
  self.assertEqual(result['skill_status'],'profile_unavailable');self.assertEqual(result['skill_overlap'],0);self.assertIn('no documented skills',result['explanation'])
  result=self.pipe.recommend(user_profile({'profile_id':'x','skills':['unknown']}),3)['recommendations'][0]
  self.assertEqual(result['skill_status'],'no_exact_overlap');self.assertEqual(result['interest_status'],'profile_unavailable')
  self.assertEqual(self.pipe.recommend(user_profile({'profile_id':'x'}),3)['status'],'insufficient_text')
  with self.assertRaises(ValueError):self.pipe.recommend(user_profile({'profile_id':'x'}),4)
  with self.assertRaises(ValueError):user_profile({'profile_id':'x','skills':3})
 def test_invalid_weights(self):
  for w in [(float('nan'),0,1),(float('inf'),0,1),(-1,1,1),('x',0,1),(True,0,0),(.5,.2,.2)]:
   with self.assertRaises(ValueError):HybridRanker(self.d,*w)
 def test_negative_semantic_is_clipped(self):
  p=user_profile({'profile_id':'synthetic','interests':['unmatched']})
  with patch.object(self.pipe.ranker,'score_all',return_value=np.array([-.5,0.,-.1])):
   rows=self.pipe.recommend(p,3)['recommendations']
  self.assertEqual([row['direction_id'] for row in rows],['a','b','c'])
  self.assertTrue(all(row['score']==0 and row['semantic_score']==0 for row in rows))

if __name__=='__main__':unittest.main()
