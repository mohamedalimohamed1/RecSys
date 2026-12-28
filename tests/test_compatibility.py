"""Compatibility and pre-refactor numerical regression tests; no downloads."""
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.data import load_directions, load_profiles
from researchpath.models import Ranked,TFIDFRanker,SemanticRanker,HybridRanker
from researchpath.evaluation import evaluate_topk,evaluate_ranker

class MockEncoder:
 def __init__(self,name):self.name=name
 def encode(self,texts,normalize_embeddings=True,show_progress_bar=False):
  return np.array([[0.6,0.8] if 'network' in t.lower() else [1.,0.] for t in texts])

class CompatibilityTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.d=load_directions(ROOT/'data/sample/directions.csv');cls.p=load_profiles(ROOT/'data/sample/profiles.csv').iloc[0]
 def test_legacy_and_component_imports(self):
  from researchpath.recommendation.models import Ranked as R,TFIDFRanker as T,SemanticRanker as S,HybridRanker as H
  from researchpath.evaluation.metrics import evaluate_topk as top,evaluate_ranker as rank
  self.assertEqual((Ranked,TFIDFRanker,SemanticRanker,HybridRanker),(R,T,S,H));self.assertIs(top,evaluate_topk);self.assertIs(rank,evaluate_ranker)
  for name in ('normalization','catalogue','catalogue_expansion','evidence_acquisition','evidence_screening','review_packet','final_dataset'):
   self.assertIs(importlib.import_module('researchpath.'+name),importlib.import_module('researchpath.preparation.'+name))
 def test_tfidf_pre_refactor_scores(self):
  rows=TFIDFRanker(self.d).rank(self.p,k=8)
  self.assertEqual([r.direction_id for r in rows],['D01','D02','D07','D06','D03','D05','D04','D08'])
  expected=[0.4928936528652927,0.22912880628404986,0.22432198433853026,0.11996919627305683,0.11326649124113473,0.06464336131599678,0.06453932801276502,0.04732436088015015]
  np.testing.assert_allclose([r.score for r in rows],expected,rtol=1e-10,atol=1e-10)
 def test_mock_semantic_and_hybrid_pre_refactor_scores(self):
  with patch.dict(sys.modules,{'sentence_transformers':types.SimpleNamespace(SentenceTransformer=MockEncoder)}):
   semantic=SemanticRanker(self.d);hybrid=HybridRanker(self.d)
   self.assertEqual(semantic.model.name,'sentence-transformers/all-MiniLM-L6-v2')
   s=semantic.rank(self.p,k=8);h=hybrid.rank(self.p,k=8)
  self.assertEqual([r.direction_id for r in s],['D01','D02','D03','D04','D05','D06','D07','D08'])
  np.testing.assert_allclose([r.score for r in s],[1.,1.,1.,.6,.6,.6,.6,.6])
  self.assertEqual([r.direction_id for r in h],['D01','D02','D03','D07','D05','D04','D06','D08'])
  np.testing.assert_allclose([r.score for r in h],[1.,.95,.8666666666666667,.6066666666666667,.5566666666666666,.47333333333333333,.47333333333333333,.47333333333333333])
  np.testing.assert_allclose([r.semantic_score for r in h],[1.,1.,1.,.6,.6,.6,.6,.6])
  np.testing.assert_allclose([r.skill_overlap for r in h],[1.,1.,2/3,2/3,2/3,1/3,1/3,1/3])
  np.testing.assert_allclose([r.interest_overlap for r in h],[1.,.5,.5,.5,0.,0.,0.,0.])
 def test_metrics_pre_refactor_and_missing_guard(self):
  m=evaluate_topk(['a','b','c'],{'a':3,'b':1,'c':2},3)
  self.assertAlmostEqual(m['ndcg@3'],0.9721212198129313);self.assertAlmostEqual(m['precision@3'],2/3);self.assertEqual(m['recall@3'],1.)
  with self.assertRaises(ValueError):evaluate_topk(['a','b'],{'a':3},1)

if __name__=='__main__':unittest.main()
