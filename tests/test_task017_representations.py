"""Synthetic tests for Task 017 title representation and baselines."""
import csv,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from researchpath.benchmarks.oag_title_representations import title_views,title_key,training_popularity,normalized_mean,score_order,surviving_titles

class ExperimentalRepresentationsTests(unittest.TestCase):
    def test_training_only_popularity_and_ties(self):
        split=[{'profile_id':'t','split':'train'},{'profile_id':'v','split':'validation'},{'profile_id':'h','split':'heldout'}]
        ref=[{'profile_id':'t','interest_id':c,'annotation_status':'source_observed'} for c in ('a','b','c')]+[{'profile_id':'v','interest_id':'x','annotation_status':'bad'},{'profile_id':'h','interest_id':'x','annotation_status':'bad'}]
        order,f=training_popularity(split,ref,['d','c','b','a']);self.assertEqual(order,['a','b','c','d']);self.assertEqual(f['d'],0)
        ref[-1]['interest_id']='a';self.assertEqual(training_popularity(split,ref,['d','c','b','a'])[0],order)
    def test_deterministic_selection_shared_by_representations(self):
        records={'p':[{'title':'Alpha systems','position':5,'overlap_key':'alpha systems'},{'title':'Beta networks','position':7,'overlap_key':'beta networks'},{'title':'Gamma theory','position':1,'overlap_key':'gamma theory'}]}
        a,_=title_views(records,['systems'],limit=2);b,_=title_views({'p':list(reversed(records['p']))},['systems'],limit=2)
        self.assertEqual(a,b);self.assertEqual(len(a['p']['selected']),2)
        for r in a['p']['selected']:
            self.assertIn('original_titles',r);self.assertIn('masked',r);self.assertNotIn('systems',r['masked'].casefold())
        self.assertEqual(title_key('a'),title_key('a'))
    def test_empty_after_mask_is_not_selected(self):
        rec={'p':[{'title':'systems','position':1,'overlap_key':'systems'}]}
        with self.assertRaises(ValueError):title_views(rec,['systems'])
    def test_mean_pool_and_zero(self):
        result=normalized_mean([[1,0],[0,1]]);np.testing.assert_allclose(result,[2**-.5,2**-.5]);self.assertAlmostEqual(np.linalg.norm(result),1.)
        for value in ([],[[0,0]],[[1,0],[-1,0]]):
            with self.assertRaises(ValueError):normalized_mean(value)
    def test_preserves_source_positions_and_existing_exclusions(self):
        records=[{'profile_id':'p','normalized_title':'Keep title','overlap_key':'keep title','source_title_position':'7','exclusion_reason':''},
                 {'profile_id':'p','normalized_title':'Exclude overlap','overlap_key':'exclude overlap','source_title_position':'9','exclusion_reason':'cross_split_title_overlap'}]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'titles.csv'
            with p.open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
            result=surviving_titles(p,['p']);self.assertEqual(result['p'][0]['title'],'Keep title');self.assertEqual(result['p'][0]['position'],7);self.assertEqual(len(result['p']),1)
            with self.assertRaises(ValueError):surviving_titles(p,['missing'])

    def test_training_duplicates_rejected(self):
        split=[{'profile_id':'t','split':'train'}];ref=[{'profile_id':'t','interest_id':'a','annotation_status':'source_observed'}]*3
        with self.assertRaises(ValueError):training_popularity(split,ref,['a','b','c'])

    def test_score_ties_stable_and_finite(self):
        self.assertEqual(score_order([[.3,.3,.1]]).tolist(),[[0,1,2]])
        with self.assertRaises(ValueError):score_order([[float('nan')]])

if __name__=='__main__':unittest.main()
