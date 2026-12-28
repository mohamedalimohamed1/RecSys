import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.recommendation.pipeline import TFIDFPipeline,load_inputs
from researchpath.recommendation.profiles import user_profile
from researchpath.recommendation.models.tfidf import TFIDFRanker


class PipelineTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  fixture=json.loads((ROOT/'tests/fixtures/task008_synthetic_catalogue.json').read_text())
  cls.directions=pd.DataFrame(fixture['directions']);cls.evidence=pd.DataFrame(fixture['evidence'])
  cls.pipeline=TFIDFPipeline(cls.directions,cls.evidence)
 def test_ranking_ties_terms_and_evidence(self):
  p=user_profile({'profile_id':'synthetic','interests':['robot control']})
  result=self.pipeline.recommend(p,3);rows=result['recommendations']
  self.assertEqual([x['direction_id'] for x in rows],['a','b','c'])
  self.assertEqual(rows[0]['score'],rows[1]['score']);self.assertEqual(rows[2]['score'],0)
  self.assertAlmostEqual(sum(x['contribution'] for x in rows[0]['contributing_terms']),rows[0]['score'])
  self.assertEqual([x['openalex_id'] for x in rows[0]['supporting_publications']],['synthetic-work-a'])
  self.assertEqual(rows[0]['publication_evidence_status'],'machine_screened_unverified')
  expected=TFIDFRanker(self.directions).rank(pd.Series(p),3)
  self.assertEqual([x.score for x in expected],[x['score'] for x in rows])
 def test_empty_zero_and_bounds(self):
  self.assertEqual(self.pipeline.recommend(user_profile({'profile_id':'empty'}),3)['status'],'insufficient_text')
  result=self.pipeline.recommend(user_profile({'profile_id':'nomatch','interests':['zyxwvuqplm']}),3)
  self.assertEqual(result['status'],'no_lexical_match');self.assertTrue(all(not x['contributing_terms'] for x in result['recommendations']))
  for k in (0,4):
   with self.assertRaises(ValueError):self.pipeline.recommend(user_profile({'profile_id':'x'}),k)
 def test_actual_inputs_and_missing(self):
  p,d,e,_=load_inputs(ROOT/'data/model_ready/dataset_v1_task007')
  self.assertEqual((len(p),len(d),len(e)),(84,11,71))
  with self.assertRaises(FileNotFoundError):load_inputs(ROOT/'tests/fixtures/not-a-directory')

if __name__=='__main__':unittest.main()
