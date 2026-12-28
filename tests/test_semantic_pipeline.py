import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.recommendation.pipeline import SemanticPipeline,create_pipeline
from researchpath.recommendation.profiles import user_profile


class FakeEncoder:
    """Synthetic deterministic encoder used only to test integration."""
    def __init__(self,*args,**kwargs):self.calls=[]
    def encode(self,texts,normalize_embeddings,show_progress_bar):
        self.calls.append((list(texts),normalize_embeddings))
        return np.array([[0.,1.] if 'image' in text else [1.,0.] for text in texts])


class SemanticPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture=json.loads((ROOT/'tests/fixtures/task008_synthetic_catalogue.json').read_text())
        cls.directions=pd.DataFrame(fixture['directions']);cls.evidence=pd.DataFrame(fixture['evidence'])
    def setUp(self):
        fake=types.ModuleType('sentence_transformers');fake.SentenceTransformer=FakeEncoder
        self.patch=patch.dict(sys.modules,{'sentence_transformers':fake});self.patch.start()
        self.pipeline=create_pipeline('semantic',self.directions,self.evidence)
    def tearDown(self):self.patch.stop()
    def test_cosine_rank_ties_reuse_and_evidence(self):
        profile=user_profile({'profile_id':'synthetic','interests':['robot']})
        r=self.pipeline.recommend(profile,3)
        self.assertEqual(r['model'],'semantic');self.assertEqual(r['status'],'ranked')
        self.assertEqual([x['direction_id'] for x in r['recommendations']],['a','b','c'])
        self.assertEqual([x['score'] for x in r['recommendations']],[1.,1.,0.])
        first=r['recommendations'][0]
        self.assertEqual(first['supporting_publications'][0]['openalex_id'],'synthetic-work-a')
        self.assertEqual(first['publication_evidence_status'],'machine_screened_unverified')
        self.assertIn('not a word-level attribution',first['explanation']);self.assertNotIn('contributing_terms',first)
        self.pipeline.recommend(profile,3)
        self.assertEqual(len(self.pipeline.ranker.model.calls),3)
        self.assertTrue(all(call[1] for call in self.pipeline.ranker.model.calls))
        self.assertEqual(self.pipeline.ranker.embeddings.shape,(3,2))
        self.assertTrue(np.allclose(np.linalg.norm(self.pipeline.ranker.embeddings,axis=1),1))
    def test_empty_no_overlap_and_invalid(self):
        self.assertEqual(self.pipeline.recommend(user_profile({'profile_id':'empty'}),3)['status'],'insufficient_text')
        self.assertEqual(self.pipeline.recommend(user_profile({'profile_id':'nomatch','interests':['zyxwvuqplm']}),3)['status'],'ranked')
        with self.assertRaises(ValueError):self.pipeline.recommend(user_profile({'profile_id':'x'}),4)
        with self.assertRaises(ValueError):user_profile({'profile_id':'x','skills':123})
        with self.assertRaises(ValueError):create_pipeline('unknown',self.directions,self.evidence)

if __name__=='__main__':unittest.main()
