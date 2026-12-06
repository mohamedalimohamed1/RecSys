import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.catalogue import build, load_source, summarize, validate_works

class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.works=json.loads((ROOT/'tests/fixtures/catalogue_synthetic.json').read_text(encoding='utf-8-sig'))['works']
        self.dirs=[('test','Synthetic direction','Synthetic scope','include','exclude',['t'],['m'],['s'])]
        self.maps=[('test','W1','abstract','Synthetic reason'),('test','W2','title_only','Synthetic title reason')]
    def test_source_values_unicode_missing_year_and_duplicate_titles(self):
        d,e,q=build(self.works,self.dirs,self.maps)
        self.assertEqual(e[0]['work_title'],'Étude α'); self.assertEqual(e[0]['year'],'')
        self.assertEqual(e[0]['doi'],'doi:one'); self.assertEqual(len(e),2)
        self.assertEqual(summarize(self.works,d,e)['duplicate_title_different_doi_groups'],1)
        self.assertTrue(all(x['review_status']=='pending' and not x['reviewer_id'] and not x['review_decision'] for x in q))
        self.assertTrue(all(x['candidate_decision']=='needs_review' for x in e))
    def test_missing_and_duplicate_work_and_direction_edges(self):
        for maps in (self.maps+[self.maps[0]], [('missing','W1','abstract','x')], [('test','W3','abstract','x')]):
            with self.assertRaises(ValueError): build(self.works,self.dirs,maps)
        duplicate=copy.deepcopy(self.works); duplicate.append(copy.deepcopy(duplicate[0]))
        with self.assertRaises(ValueError): validate_works(duplicate)
    def test_invalid_json_and_unsupported_abstract(self):
        bad=copy.deepcopy(self.works); bad[0]['authors_json']='[bad'
        with self.assertRaisesRegex(ValueError,'malformed'): validate_works(bad)
        with self.assertRaises(ValueError): build(self.works,self.dirs,[('test','W2','abstract','invented')])
    def test_insufficient_evidence_and_determinism(self):
        a=build(self.works,self.dirs,self.maps[:1]); b=build(self.works,self.dirs,self.maps[:1])
        self.assertEqual(a,b); self.assertEqual(a[0][0]['evidence_status'],'evidence_insufficient')
    def test_missing_manifest_or_source_file(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            with self.assertRaises(FileNotFoundError): load_source(p,p)
            (p/'data_manifest.json').write_text(json.dumps({'outputs':{'publications.csv':{'sha256':'0'}}}),encoding='utf-8')
            with self.assertRaises(FileNotFoundError): load_source(p,p)
    def test_provenance_and_tamper(self):
        works, hashes=load_source(ROOT/'data/processed/normalized_pilot',ROOT)
        self.assertEqual(len(works),114); self.assertEqual(len(hashes['publications.csv']),64)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); (p/'data_manifest.json').write_text(json.dumps({'outputs':{'publications.csv':{'sha256':'bad'}}}),encoding='utf-8')
            (p/'publications.csv').write_text('tampered',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'hash mismatch'): load_source(p,ROOT)

if __name__=='__main__': unittest.main()
