import copy,json,sys,tempfile,subprocess,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.final_dataset import consolidate,digest,load

class FinalDatasetTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  n=ROOT/'data/processed/normalized_pilot';c=ROOT/'data/processed/direction_catalogue_expansion_v1';s=ROOT/'data/processed/catalogue_evidence_screen_v1'
  cls.paths=[n/'scholars.csv',n/'scholar_interests.csv',n/'scholar_publications.csv',n/'publications.csv',c/'publications.csv',c/'directions.csv',s/'screened_direction_publications.csv',n/'pending_match_review.csv',s/'publication_identity_review.csv']
  cls.args=[load(p)[0] for p in cls.paths]
 def test_real_counts_keys_and_source_roundtrip(self):
  t=consolidate(*self.args)
  self.assertEqual([len(t[k]) for k in ('researchers.csv','research_interests.csv','researcher_publications.csv','publications.csv','research_directions.csv','direction_publications.csv','pending_match_review.csv','publication_identity_review.csv')],[84,252,84,164,11,71,16,15])
  norm={r['work_id']:r for r in self.args[3]};cat={r['openalex_id']:r for r in self.args[4]}
  for row in t['publications.csv']:
   wid=row['openalex_id']
   if wid in norm:self.assertEqual(json.loads(row['normalized_source_json']),norm[wid])
   if wid in cat:self.assertEqual(json.loads(row['catalogue_source_json']),cat[wid])
  self.assertEqual(sum(r['identity_review_required']=='true' for r in t['publications.csv']),5)
 def test_reject_duplicate_id_conflicting_metadata_and_orphan(self):
  for case in ('duplicate','conflict','orphan'):
   args=copy.deepcopy(self.args)
   if case=='duplicate':args[3].append(copy.deepcopy(args[3][0]))
   if case=='conflict':
    wid=args[4][0]['openalex_id'];target=next(x for x in args[3] if x['work_id']==wid);target['title']+=' corrupted'
   if case=='orphan':args[2][0]['scholar_id']='missing'
   with self.assertRaises(ValueError):consolidate(*args)
 def test_machine_and_unresolved_rows_preserved(self):
  t=consolidate(*self.args)
  self.assertEqual(t['direction_publications.csv'],sorted(self.args[6],key=lambda x:(x['direction_id'],x['openalex_id'])))
  self.assertEqual(t['pending_match_review.csv'],sorted(self.args[7],key=lambda x:x['sample_id']))
  self.assertTrue(all(x['human_review_status']=='unreviewed' for x in t['direction_publications.csv']))
 def test_manifest_and_offline_rebuild(self):
  out=ROOT/'data/final/dataset_v1';m=json.loads((out/'dataset_manifest.json').read_text(encoding='utf-8'))
  for name,h in m['source_hashes_sha256'].items():self.assertEqual(digest(ROOT/name),h)
  for name,h in m['output_hashes_sha256'].items():self.assertEqual(digest(out/name),h)
  with tempfile.TemporaryDirectory() as t:
   dst=Path(t)/'dataset';subprocess.run([sys.executable,str(ROOT/'scripts/build_final_dataset.py'),'--output-dir',str(dst)],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
   for name in m['output_hashes_sha256']:self.assertEqual((out/name).read_bytes(),(dst/name).read_bytes(),name)
   retry=subprocess.run([sys.executable,str(ROOT/'scripts/build_final_dataset.py'),'--output-dir',str(dst)],cwd=ROOT,capture_output=True,text=True)
   self.assertNotEqual(retry.returncode,0)

if __name__=='__main__':unittest.main()
