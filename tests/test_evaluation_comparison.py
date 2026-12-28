import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.evaluation.comparison import evaluate_rankings
from researchpath.evaluation.metrics import evaluate_topk

class ComparisonTests(unittest.TestCase):
 def setUp(self):
  self.p=['synthetic-profile'];self.d=['a','b','c'];self.q=[{'profile_id':self.p[0],'direction_id':d,'relevance':g} for d,g in zip(self.d,[3,2,0])]
  self.r={'tfidf':{self.p[0]:['a','b','c']},'semantic':{self.p[0]:['b','a','c']},'hybrid':{self.p[0]:['a','b','c']}}
 def test_known_results_and_aggregation(self):
  rows,macro,paired=evaluate_rankings(self.r,self.q,self.p,self.d,ks=(1,2));x=next(r for r in rows if r['model']=='tfidf')
  self.assertEqual(x['ndcg@1'],1);self.assertEqual(x['precision@2'],1);self.assertEqual(x['recall@2'],1)
  self.assertEqual(len(macro),3);self.assertEqual(len(paired),18);self.assertEqual(next(r for r in macro if r['model']=='tfidf')['ndcg@2'],x['ndcg@2'])
  no_positive=evaluate_topk(['a','b','c'],{'a':0,'b':0,'c':0},2);self.assertEqual(no_positive['ndcg@2'],0);self.assertEqual(no_positive['recall@2'],0)
 def test_invalid_pools_and_k(self):
  with self.assertRaises(ValueError):evaluate_rankings(self.r,self.q[:-1],self.p,self.d,ks=(1,2))
  bad=dict(self.r);bad['semantic']={self.p[0]:['a','a','c']}
  with self.assertRaises(ValueError):evaluate_rankings(bad,self.q,self.p,self.d,ks=(1,2))
  for ks in [(0,), (4,), (True,), (1,1)]:
   with self.assertRaises(ValueError):evaluate_rankings(self.r,self.q,self.p,self.d,ks=ks)
 def test_macro_averages_profiles_not_recommendation_rows(self):
  profiles=['synthetic-profile','synthetic-profile-2']
  q=self.q+[{**x,'profile_id':profiles[1]} for x in self.q]
  rankings={name:{profiles[0]:['a','b','c'],profiles[1]:['c','b','a']} for name in ('tfidf','semantic','hybrid')}
  rows,macro,_=evaluate_rankings(rankings,q,profiles,self.d,ks=(1,2))
  by_profile={x['profile_id']:x['precision@1'] for x in rows if x['model']=='tfidf'}
  self.assertEqual(by_profile[profiles[0]],1);self.assertEqual(by_profile[profiles[1]],0)
  self.assertEqual(next(x for x in macro if x['model']=='tfidf')['precision@1'],0.5)

if __name__=='__main__':unittest.main()
