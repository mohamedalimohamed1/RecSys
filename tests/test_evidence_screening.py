import copy,json,sys,tempfile,subprocess,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.evidence_screening import aggregate,classify,identities,load_csv,screen,filehash

class ScreeningTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.f=json.loads((ROOT/'tests/fixtures/evidence_screening_synthetic.json').read_text(encoding='utf-8-sig'))
  p=ROOT/'data/processed/direction_catalogue_expansion_v1'
  cls.d=load_csv(p/'directions.csv',['direction_id']);cls.w=load_csv(p/'publications.csv',['openalex_id']);cls.e=load_csv(p/'direction_publication_candidates.csv',['direction_id','openalex_id'])
 def test_direct_survey_offtopic_and_title_only(self):
  for name,status in [('direct','direct_candidate'),('survey','background_candidate'),('offtopic','off_topic'),('title_only','insufficient_evidence')]:
   x=self.f[name];result=classify(x['direction_id'],x['title'],x['abstract']);self.assertEqual(result[0],status,name)
   if result[3]:self.assertIn(result[3],x[result[4]])
 def test_same_title_different_doi_and_missing_metadata(self):
  issues,queue=identities(self.f['works']);self.assertTrue(issues['https://openalex.org/W1']);self.assertEqual(issues['https://openalex.org/W1'],issues['https://openalex.org/W2'])
  row=next(r for r in queue if r['openalex_id'].endswith('W1'));self.assertEqual(row['year'],'');self.assertIn('missing_abstract',json.loads(row['issue_types_json']))
 def test_unmatched_and_duplicate_edges_rejected(self):
  edges=copy.deepcopy(self.e);edges[0]['openalex_id']='unknown'
  with self.assertRaisesRegex(ValueError,'orphan'):screen(self.d,self.w,edges)
  with self.assertRaisesRegex(ValueError,'duplicate'):screen(self.d,self.w,self.e+[self.e[0]])
 def test_one_row_per_edge_verbatim_and_aggregation(self):
  rows,q=screen(self.d,self.w,self.e);self.assertEqual(len(rows),len(self.e));self.assertEqual(len({(x['direction_id'],x['openalex_id']) for x in rows}),len(self.e))
  for r in rows:
   if r['evidence_excerpt']:self.assertIn(r['evidence_excerpt'],r[r['evidence_field']])
   self.assertEqual(r['human_review_status'],'unreviewed')
  cov=aggregate(self.d,rows);self.assertEqual(sum(x['screened_candidates'] for x in cov),71)
  for c in cov:
   source=[r for r in rows if r['direction_id']==c['direction_id']]
   self.assertEqual(c['independent_direct_candidates'],sum(x['machine_evidence_status']=='direct_candidate' and x['identity_review_required']=='false' for x in source))
 def test_manifest_and_deterministic_offline_rebuild(self):
  p=ROOT/'data/processed/catalogue_evidence_screen_v1';m=json.loads((p/'screening_manifest.json').read_text(encoding='utf-8'))
  for n,h in m['input_sha256'].items():self.assertEqual(filehash(ROOT/n),h)
  for n,h in m['output_sha256'].items():self.assertEqual(filehash(p/n),h)
  with tempfile.TemporaryDirectory() as t:
   out=Path(t)/'screen';subprocess.run([sys.executable,str(ROOT/'scripts/screen_catalogue_evidence.py'),'--output-dir',str(out)],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
   for n in m['output_sha256']:self.assertEqual((p/n).read_bytes(),(out/n).read_bytes(),n)

if __name__=='__main__':unittest.main()
