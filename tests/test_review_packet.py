import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.review_packet import EDGE_HUMAN,SCOPE_HUMAN,load_inputs,make_packet

class ReviewPacketTests(unittest.TestCase):
    def setUp(self):
        f=json.loads((ROOT/'tests/fixtures/review_packet_synthetic.json').read_text(encoding='utf-8-sig'))
        self.d,self.e,self.q,self.w=(f[k] for k in ('directions','edges','queue','works'))
    def build(self): return make_packet(self.d,self.e,self.q,self.w)
    def test_exact_nullable_unicode_fields_and_empty_review(self):
        s,e,f=self.build(); self.assertEqual(e[0]['work_title'],'Étude α'); self.assertEqual(e[0]['abstract'],''); self.assertEqual(e[0]['year'],''); self.assertEqual(e[0]['doi'],'doi:one')
        self.assertTrue(all(not s[0][k] for k in SCOPE_HUMAN)); self.assertTrue(all(not e[0][k] for k in EDGE_HUMAN))
    def test_zero_and_one_paper_and_duplicate_title(self):
        _,_,f=self.build(); kinds=[x['flag_type'] for x in f]
        self.assertIn('insufficient_candidate_works',kinds);self.assertIn('same_title_different_doi',kinds);self.assertIn('missing_year',kinds);self.assertIn('missing_abstract',kinds)
        self.e=[];self.q=[];s,e,f=self.build();self.assertEqual(s[0]['candidate_work_count'],'0');self.assertEqual(len(e),0);self.assertEqual(f[0]['flag_type'],'insufficient_candidate_works')
    def test_duplicate_edge_or_missing_fk_rejected(self):
        for mode in ('duplicate','orphan'):
            e=copy.deepcopy(self.e);q=copy.deepcopy(self.q)
            if mode=='duplicate':e.append(copy.deepcopy(e[0]));q.append(copy.deepcopy(q[0]))
            else:e[0]['openalex_id']='missing';q[0]['openalex_id']='missing'
            with self.assertRaises(ValueError):make_packet(self.d,e,q,self.w)
    def test_source_metadata_tampering_and_review_rejected(self):
        for mode in ('title','review'):
            e=copy.deepcopy(self.e);q=copy.deepcopy(self.q)
            if mode=='title':e[0]['work_title']='different'
            else:q[0]['reviewer_id']='someone'
            with self.assertRaises(ValueError):make_packet(self.d,e,q,self.w)
    def test_deterministic_and_doi_preserved(self):
        self.assertEqual(self.build(),self.build())
        s,e,f=self.build(); pair=[x for x in f if x['flag_type']=='same_title_different_doi'][0]
        self.assertEqual({pair['openalex_id'],pair['related_id']},{'https://openalex.org/W1','https://openalex.org/W2'})
    def test_manifest_hash_mismatch(self):
        with patch('researchpath.review_packet.sha',return_value='wrong'):
            with self.assertRaisesRegex(ValueError,'mismatched'):load_inputs(ROOT/'data/processed/direction_catalogue_pilot',ROOT/'data/processed/normalized_pilot')
    def test_actual_snapshot_all_evidence_matches_source(self):
        d,e,q,w,_=load_inputs(ROOT/'data/processed/direction_catalogue_pilot',ROOT/'data/processed/normalized_pilot')
        s,ev,flags=make_packet(d,e,q,w); by={x['work_id']:x for x in w}
        self.assertEqual((len(s),len(ev)),(6,15)); self.assertEqual(len({(x['direction_id'],x['openalex_id']) for x in ev}),15)
        for x in ev:
            source=by[x['openalex_id']]
            for key,field in [('work_title','title'),('year','year'),('doi','doi'),('abstract','abstract')]:self.assertEqual(x[key],source[field])
            self.assertTrue(all(not x[k] for k in EDGE_HUMAN))

if __name__=='__main__':unittest.main()
