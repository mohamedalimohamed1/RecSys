"""Synthetic integration checks for Task 017 batching, gates, and comparisons."""
import sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from run_task017_improvements import encode_cached,execute_stage
from report_task017_improvements import bootstrap_rows,rank_changes

class FakeEncoder:
    def __init__(self):self.calls=[]
    def encode(self,texts,**kwargs):
        self.calls.append(list(texts));return np.array([[1.,0.] if x=='a' else [0.,1.] for x in texts])

class IntegrationTests(unittest.TestCase):
    def test_cache_deduplicates_and_batch_equivalence(self):
        encoder=FakeEncoder();cache={};diag={'requested_title_occurrences':0,'unique_cache_misses':0,'cache_reused_occurrences':0,'title_encoding_seconds':0.}
        result=encode_cached(encoder,['b','a','a'],cache,diag);self.assertEqual(encoder.calls,[['a','b']]);self.assertEqual(diag['unique_cache_misses'],2);self.assertEqual(diag['cache_reused_occurrences'],1)
        second=encode_cached(encoder,['a'],cache,diag);self.assertEqual(len(encoder.calls),1);np.testing.assert_array_equal(result[1],second[0])
    def test_heldout_requires_frozen_configuration(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as d:
            args=SimpleNamespace(benchmark_dir=Path(d),rankings_dir=Path(d),evaluation_dir=Path(d),output_dir=Path(d),smoke_profiles=0)
            with patch('run_task017_improvements.source_audit',return_value={}):
                with self.assertRaisesRegex(ValueError,'frozen configuration required'):execute_stage(args,'heldout')
    def test_paired_bootstrap_and_profile_alignment(self):
        def row(pid,r):return {'profile_id':pid,'recovery_at_3':r,'recovery_at_5':r,'proxy_ndcg_at_5':r,'hit_rate_at_5':r}
        left=[row('a',1.),row('b',0.)];right=[row('a',0.),row('b',0.)];idx=np.random.default_rng(16016).integers(0,2,(2000,2))
        a=bootstrap_rows(left,right,idx,'x','y','validation','masked');self.assertEqual(a,bootstrap_rows(left,right,idx,'x','y','validation','masked'))
        self.assertEqual(a[0]['absolute_difference'],.5);self.assertEqual((a[0]['improved_profiles'],a[0]['worsened_profiles'],a[0]['tied_profiles']),(1,0,1))
        with self.assertRaises(ValueError):bootstrap_rows(left,list(reversed(right)),idx,'x','y','validation','masked')
    def test_ranking_changes_validate_candidate_identity(self):
        a={'profile_ids':np.array(['p']),'candidate_ids':np.array(['a','b']),'candidate_index':np.array([[0,1]])}
        b={'profile_ids':np.array(['p']),'candidate_ids':np.array(['a','b']),'candidate_index':np.array([[1,0]])}
        self.assertEqual(rank_changes(a,b)['top1_changed'],1)
        b['candidate_ids']=np.array(['a','c'])
        with self.assertRaises(ValueError):rank_changes(a,b)

if __name__=='__main__':unittest.main()
