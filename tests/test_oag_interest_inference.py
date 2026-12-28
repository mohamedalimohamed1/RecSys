"""Task 015 software tests; all records and scores here are synthetic."""
import builtins
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from researchpath.benchmarks.oag_interest_inference import (sha,load_inference_inputs,budget_text,rank_matrices,verify_existing_rankers,verify_ranking,write_budget_profiles)
from researchpath.recommendation.models.tfidf import TFIDFRanker
from researchpath.recommendation.models.hybrid import HybridRanker

class FakeTokenizer:
    def num_special_tokens_to_add(self,pair=False): return 2
    def __call__(self,text,add_special_tokens=False,truncation=False,return_offsets_mapping=False):
        spans=[m.span() for m in re.finditer(r'\w+',text)]
        return {'input_ids':list(range(len(spans))),'offset_mapping':spans}


def profile(pid='p'):
    return {'profile_id':pid,'background':'alpha title','interests':'','skills':'','previous_projects':'','preferences':''}


def candidates():
    return pd.DataFrame([{'direction_id':'interest:'+c*64,'title':label,'description':'','methods':'','skills':'','topics':'','supporting_works':''} for c,label in [('1','alpha'),('2','beta'),('3','gamma')]])


class InferenceTests(unittest.TestCase):
    def test_budget_uses_offsets_and_special_tokens(self):
        text,info=budget_text('one two three four five',FakeTokenizer(),5)
        self.assertEqual(text,'one two three');self.assertEqual(info['discarded_content_tokens'],2);self.assertTrue(info['truncated'])
        with self.assertRaises(ValueError):budget_text('   ',FakeTokenizer(),5)

    def test_vectorized_rankers_match_existing_and_ties(self):
        c=candidates(); tf=TFIDFRanker(c); hy=object.__new__(HybridRanker);hy.directions=c;hy.weights=[.65,.25,.10]
        hy.embeddings=np.array([[1.,0.],[-1.,0.],[0.,1.]])
        row=pd.Series(profile());query=np.array([.8,.6]);m,clip=rank_matrices(tf,hy,[row.background],np.array([query]))
        verify_existing_rankers(tf,hy,row,query,m)
        self.assertEqual(m['semantic'][0][0].tolist(),[0,2,1]);self.assertEqual(m['hybrid'][1][0,1],0)
        for order,values in m.values():verify_ranking(order,np.take_along_axis(values,order,axis=1),3)
        self.assertEqual(float(clip[0,1]),0)

    def test_zero_lexical_and_deterministic_ties(self):
        c=candidates();tf=TFIDFRanker(c);hy=object.__new__(HybridRanker);hy.directions=c;hy.weights=[.65,.25,.10];hy.embeddings=np.eye(3)
        m,_=rank_matrices(tf,hy,['unrelated'],np.array([[1.,0.,0.]]))
        self.assertTrue((m['tfidf'][1]==0).all());self.assertEqual(m['tfidf'][0].tolist(),[[0,1,2]])
        self.assertEqual(m['tfidf'][0][:,:2].tolist(),[[0,1]])

    def test_invalid_ranking(self):
        for indices,scores in [(np.array([[0,0]]),np.array([[1.,0.]])),(np.array([[0,1]]),np.array([[0.,1.]])),(np.array([[1,0]]),np.array([[0.,0.]])),(np.array([[0,1]]),np.array([[float('nan'),0.]]))]:
            with self.assertRaises(ValueError):verify_ranking(indices,scores,2)

    def test_hybrid_fast_path_rejects_available_candidate_skills(self):
        c=candidates();c.loc[0,'skills']='alpha';tf=TFIDFRanker(c);hy=object.__new__(HybridRanker);hy.directions=c;hy.weights=[.65,.25,.10];hy.embeddings=np.eye(3)
        with self.assertRaises(ValueError):rank_matrices(tf,hy,['alpha'],np.array([[1.,0.,0.]]))


class SeparationTests(unittest.TestCase):
    def create_fixture(self,root):
        c=candidates();pd.DataFrame({'interest_id':c.direction_id,'source_label':c.title}).to_csv(root/'candidate_interests.csv',index=False)
        pd.DataFrame([{'profile_id':'p1','source_key':'key1','split':'validation'},{'profile_id':'p2','source_key':'key2','split':'heldout'}]).to_csv(root/'split_assignments.csv',index=False)
        p=pd.DataFrame([profile('p1'),profile('p2')]);p.to_csv(root/'profiles_masked.csv',index=False);p.to_csv(root/'profiles_original_titles.csv',index=False)
        names=['candidate_interests.csv','split_assignments.csv','profiles_masked.csv','profiles_original_titles.csv']
        (root/'manifest.json').write_text(json.dumps({'output_sha256':{x:sha(root/x) for x in names}}),encoding='utf-8')
        (root/'source_label_positives.csv').write_text('profile_id,interest_id\np1,first\n',encoding='utf-8')

    def test_reference_changes_cannot_affect_inference(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.create_fixture(root);real_open=builtins.open
            def guard(path,*a,**kw):
                if str(path).endswith('source_label_positives.csv'):raise AssertionError('Inference accessed labels')
                return real_open(path,*a,**kw)
            with patch('builtins.open',side_effect=guard):
                a,c,_=load_inference_inputs(root,'validation','masked',3)
                first=[(r.direction_id,r.score) for r in TFIDFRanker(c).rank(a.iloc[0],3)]
            (root/'source_label_positives.csv').write_text('completely changed references',encoding='utf-8')
            with patch('builtins.open',side_effect=guard):
                b,c2,_=load_inference_inputs(root,'validation','masked',3)
                second=[(r.direction_id,r.score) for r in TFIDFRanker(c2).rank(b.iloc[0],3)]
            self.assertEqual(first,second);self.assertEqual(list(a.profile_id),['p1'])
            # All three scoring paths are driven solely by the unchanged model inputs.
            def three_views(profiles,items):
                tf=TFIDFRanker(items);hy=object.__new__(HybridRanker);hy.directions=items;hy.weights=[.65,.25,.10];hy.embeddings=np.eye(3)
                return rank_matrices(tf,hy,[profiles.iloc[0].background],np.array([[.8,.1,.1]]))[0]
            left,right=three_views(a,c),three_views(b,c2)
            for name in ('tfidf','semantic','hybrid'):
                np.testing.assert_array_equal(left[name][0],right[name][0]);np.testing.assert_array_equal(left[name][1],right[name][1])
            self.assertEqual(list(load_inference_inputs(root,'heldout','original_titles',3)[0].profile_id),['p2'])

    def test_duplicate_profiles_and_invalid_candidate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.create_fixture(root)
            assignments=pd.read_csv(root/'split_assignments.csv',dtype=str);assignments.loc[1,'profile_id']='p1';assignments.to_csv(root/'split_assignments.csv',index=False)
            manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'));manifest['output_sha256']['split_assignments.csv']=sha(root/'split_assignments.csv');(root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            with self.assertRaises(ValueError):load_inference_inputs(root,'validation','masked',3)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.create_fixture(root)
            table=pd.read_csv(root/'candidate_interests.csv',dtype=str);table.loc[0,'interest_id']='invalid';table.to_csv(root/'candidate_interests.csv',index=False)
            manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'));manifest['output_sha256']['candidate_interests.csv']=sha(root/'candidate_interests.csv');(root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            with self.assertRaises(ValueError):load_inference_inputs(root,'validation','masked',3)

    def test_budget_profile_serialization_is_deterministic(self):
        import gzip,csv
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); rows=pd.DataFrame([profile('p1')])
            write_budget_profiles(root/'a.gz',rows,['a title']);write_budget_profiles(root/'b.gz',rows,['a title'])
            self.assertEqual(sha(root/'a.gz'),sha(root/'b.gz'))
            with gzip.open(root/'a.gz','rt',encoding='utf-8',newline='') as f: output=list(csv.DictReader(f))
            self.assertEqual(output[0]['background'],'a title');self.assertEqual(output[0]['interests'],'')

    def test_integrity_and_unknown_split_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.create_fixture(root)
            with self.assertRaises(ValueError):load_inference_inputs(root,'unknown','masked',3)
            (root/'candidate_interests.csv').write_text('tampered',encoding='utf-8')
            with self.assertRaises(ValueError):load_inference_inputs(root,'validation','masked',3)

class ReferenceInterfaceTests(unittest.TestCase):
    def test_positive_only_and_unjudged(self):
        from researchpath.benchmarks.oag_interest_references import load_observed_interest_references
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source_label_positives.csv'
            p.write_text('profile_id,interest_id,source_label,annotation_status,other_labels_status\np1,i1,synthetic,source_observed,unjudged\n',encoding='utf-8')
            rows=load_observed_interest_references(d)
            self.assertEqual(len(rows),1);self.assertEqual(rows.iloc[0]['other_labels_status'],'unjudged')
            p.write_text(p.read_text(encoding='utf-8').replace('unjudged','negative'),encoding='utf-8')
            with self.assertRaises(ValueError):load_observed_interest_references(d)

if __name__=='__main__':unittest.main()
