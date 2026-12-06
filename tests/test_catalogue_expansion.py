import copy,json,sys,tempfile,subprocess,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.catalogue_expansion import validate,build,coverage,sha
from researchpath.review_packet import load_inputs

class ExpansionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  d,e,q,w,_=load_inputs(ROOT/'data/processed/direction_catalogue_pilot',ROOT/'data/processed/normalized_pilot')
  cls.d,cls.w,cls.e=build(d,e,w,{})
 def test_offline_candidate_status_and_integrity(self):
  self.assertTrue(validate(self.d,self.w,self.e));self.assertEqual((len(self.d),len(self.e)),(11,21))
  self.assertTrue(all(e['human_review_status']=='unreviewed' and e['relationship_status']=='candidate_unverified' for e in self.e))
 def test_reject_orphans_duplicates_and_false_approval(self):
  for issue in ('orphan','duplicate','approval'):
   d,w,e=copy.deepcopy((self.d,self.w,self.e))
   if issue=='orphan':e[0]['openalex_id']='missing'
   elif issue=='duplicate':e.append(copy.deepcopy(e[0]))
   else:e[0]['human_review_status']='approved'
   with self.assertRaises(ValueError):validate(d,w,e)
 def test_schema_json_and_missing_year(self):
  d,w,e=copy.deepcopy((self.d,self.w,self.e));self.assertTrue(any(not x['year'] for x in w))
  d[0]['methods_json']='{}'
  with self.assertRaises(ValueError):validate(d,w,e)
 def test_coverage_counts_only_screened_not_search_hits(self):
  d,w,e=copy.deepcopy((self.d,self.w,self.e)); target=e[0]['direction_id'];e[0]['evidence_basis']='search_result'
  row=next(r for r in coverage(d,w,e) if r['direction_id']==target)
  self.assertEqual(row['search_only_candidates'],1)
 def test_cache_manifest_hashes_and_exact_output(self):
  p=ROOT/'data/processed/direction_catalogue_expansion_v1';m=json.loads((p/'manifest.json').read_text(encoding='utf-8'))
  for path,h in {**m['input_sha256'],**m['cache_sha256']}.items():self.assertEqual(sha(ROOT/path),h)
  for name,h in m['output_sha256'].items():self.assertEqual(sha(p/name),h)
  with tempfile.TemporaryDirectory() as t:
   out=Path(t)/'output';subprocess.run([sys.executable,str(ROOT/'scripts/build_catalogue_expansion.py'),'--output-dir',str(out)],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
   for name in ('directions.csv','publications.csv','direction_publication_candidates.csv','direction_coverage.csv','quality_report.json','collection_log.json'):self.assertEqual((p/name).read_bytes(),(out/name).read_bytes(),name)

if __name__=='__main__':unittest.main()
