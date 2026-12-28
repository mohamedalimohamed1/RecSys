"""Synthetic-only partial annotation metric and alignment tests."""
import math,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from researchpath.evaluation.oag_partial_labels import observed_metrics,paired_bootstrap,aggregate
from researchpath.evaluation.metrics import evaluate_topk
from run_task016_oag_evaluation import read_rankings,compute_comparisons,compare_hybrid,subgroup,run

class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.c=list('abcdef');self.r=list('adbecf');self.p=['a','b','c']
    def test_exact_hits_and_metrics(self):
        x=observed_metrics(self.r,self.p,self.c)
        self.assertEqual((x['hits_at_3'],x['hits_at_5']),(2,3))
        self.assertAlmostEqual(x['recovery_at_3'],2/3);self.assertEqual(x['recovery_at_5'],1.)
        self.assertAlmostEqual(x['proxy_precision_at_3'],2/3);self.assertAlmostEqual(x['proxy_precision_at_5'],3/5)
        self.assertEqual(x['proxy_recall_at_3'],x['recovery_at_3']);self.assertEqual(x['proxy_recall_at_5'],x['recovery_at_5'])
        idcg=1+1/math.log2(3)+1/math.log2(4)
        self.assertAlmostEqual(x['proxy_ndcg_at_3'],(1+1/math.log2(4))/idcg)
        self.assertAlmostEqual(x['proxy_ndcg_at_5'],(1+1/math.log2(4)+1/math.log2(6))/idcg)
    def test_exact_ids_not_substrings(self):
        x=observed_metrics(['ab','a','b','c','d'],['a'],['a','ab','b','c','d']);self.assertEqual(x['hits_at_3'],1)
    def test_invalid_references_and_ranking(self):
        for p in ([],['a','a'],['unknown']):
            with self.assertRaises(ValueError):observed_metrics(self.r,p,self.c)
        for r in (self.r[:-1],['a','a','b','c','d','e']):
            with self.assertRaises(ValueError):observed_metrics(r,self.p,self.c)
        for ks in ((0,), (7,), (3,3)):
            with self.assertRaises(ValueError):observed_metrics(self.r,self.p,self.c,ks)
    def test_macro_micro_and_recovered_distribution(self):
        a=observed_metrics(self.r,self.p,self.c);b=observed_metrics(list('defabc'),self.p,self.c)
        result=aggregate([a,b],3);self.assertEqual(result['profiles'],2);self.assertEqual(result['observed_positives'],6)
        self.assertEqual(result['recovered_positives'],2);self.assertAlmostEqual(result['macro_recovery'],1/3);self.assertAlmostEqual(result['micro_recovery'],1/3)
        self.assertEqual(result['profiles_with_0_hits'],1);self.assertEqual(result['profiles_with_2_hits'],1)
    def test_complete_judgment_guard_remains(self):
        with self.assertRaises(ValueError):evaluate_topk(['a','b'],{'a':2},1)
    def test_deterministic_bootstrap(self):
        a=np.random.default_rng(16016).integers(0,3,size=(2000,3));b=np.random.default_rng(16016).integers(0,3,size=(2000,3))
        self.assertEqual(paired_bootstrap([1,0,-1],a),paired_bootstrap([1,0,-1],b))
        self.assertEqual(paired_bootstrap([0,0,0],a),(0.,0.))

class IntegrationTests(unittest.TestCase):
    def test_npz_index_semantics_and_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.npz';np.savez(p,profile_ids=np.array(['p']),candidate_ids=np.array(['a','b','c']),candidate_index=np.array([[2,0,1]],dtype=np.uint16),scores=np.array([[3.,2.,1.]]))
            x=read_rankings(p,['p'],{'a':'A','b':'B','c':'C'});self.assertEqual(x['candidates'][x['order'][0]].tolist(),['c','a','b'])
            with self.assertRaises(ValueError):read_rankings(p,['other'],{'a':'A','b':'B','c':'C'})
            with self.assertRaises(ValueError):read_rankings(p,['p'],{'a':'A','b':'B','d':'D'})
            np.savez(p,profile_ids=np.array(['p']),candidate_ids=np.array(['a','b','c']),candidate_index=np.array([[2,2,1]],dtype=np.uint16),scores=np.array([[3.,2.,1.]]))
            with self.assertRaises(ValueError):read_rankings(p,['p'],{'a':'A','b':'B','c':'C'})
    def test_clipping_rank_displacements(self):
        s={'profiles':np.array(['p']),'candidates':np.array(['a','b','c']),'order':np.array([[0,2,1]]),'scores':np.array([[.5,-.1,-.3]])}
        h={'profiles':np.array(['p']),'candidates':np.array(['a','b','c']),'order':np.array([[0,1,2]]),'scores':np.array([[.325,0,0]])}
        result=compare_hybrid(s,h);self.assertFalse(result[0]['full_identical']);self.assertEqual(result[0]['changed_candidate_positions'],2)
    def test_comparison_is_paired_and_bootstrap_deterministic(self):
        profile=[]
        for pid,ranking in [('p1',list('adbecf')),('p2',list('defabc'))]:
            profile.append({'profile_id':pid,**observed_metrics(ranking,['a','b','c'],list('abcdef'))})
        reversed_metrics=[{'profile_id':p['profile_id'],**observed_metrics(list('abcdef'),['a','b','c'],list('abcdef'))} for p in profile]
        pool={'tfidf':profile,'semantic':reversed_metrics,'hybrid':reversed_metrics}
        idx=np.random.default_rng(16016).integers(0,2,size=(2000,2));a=compute_comparisons(pool,idx);self.assertEqual(a,compute_comparisons(pool,idx))
        row=next(x for x in a if x['model_a']=='tfidf' and x['model_b']=='semantic' and x['metric']=='recovery_at_5')
        self.assertEqual((row['model_a_better'],row['model_b_better'],row['equal']),(0,1,1));self.assertAlmostEqual(row['mean_difference'],-1/6)
        pool['semantic']=list(reversed(pool['semantic']))
        with self.assertRaises(ValueError):compute_comparisons(pool,idx)

    def test_no_overwrite(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root/'outputs') as d:
            args=SimpleNamespace(benchmark_dir=Path(d)/'benchmark',rankings_dir=Path(d)/'rankings',output_dir=Path(d),validate_only=False)
            with patch('run_task016_oag_evaluation.audit_sources') as audit:
                with self.assertRaises(FileExistsError):run(args)
                audit.assert_not_called()

    def test_subgroups_prespecified(self):
        r={'total_tokens_with_special':300,'source_title_count':35,'selected_title_count':22,'retained_content_tokens':254,'truncation_fraction':.33,'zero_lexical_match':'true'}
        self.assertEqual(subgroup(r,'truncation'),'moderate_0_to_0.33');self.assertEqual(subgroup(r,'source_title_count'),'31_to_60');self.assertEqual(subgroup(r,'tfidf_candidate_feature_match'),'none')
        r['truncation_fraction']=.34;self.assertEqual(subgroup(r,'truncation'),'heavy_above_0.33')

if __name__=='__main__':unittest.main()
