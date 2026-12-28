import json,sys,tempfile,subprocess,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.data import load_profiles,load_directions,PROFILE_COLS,DIRECTION_COLS
from researchpath.recommendation.dataset_adapter import load_dataset,load_model_views,sha256
from researchpath.recommendation.features import model_directions,profile_model_text,direction_model_text
from researchpath.recommendation.evidence import direction_evidence,researcher_publications,default_supporting_evidence

class EvidenceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.source=ROOT/'data/final/dataset_v1';cls.t=load_dataset(cls.source)
 def test_candidate_evidence_never_promoted(self):
  e=direction_evidence(self.t);d=model_directions(self.t['research_directions.csv'],e);selected=default_supporting_evidence(e)
  self.assertTrue(set(DIRECTION_COLS).issubset(d.columns))
  self.assertTrue(selected['machine_evidence_status'].eq('direct_candidate').all());self.assertTrue(selected['identity_review_required'].eq('false').all());self.assertTrue(selected['support_selection_status'].eq('machine_screened_unverified').all())
  self.assertEqual(sum(len(json.loads(x)) for x in d['supporting_works_json']),len(selected))
  self.assertTrue(all(link['support_selection_status']=='machine_screened_unverified' for x in d['supporting_works_json'] for link in json.loads(x)))
  self.assertEqual(len(e),71);self.assertTrue(e['human_review_status'].eq('unreviewed').all());self.assertEqual(set(e['machine_evidence_status']),{'direct_candidate','background_candidate','off_topic','insufficient_evidence'})
  self.assertEqual(sum(e['identity_review_required']=='true'),5);self.assertEqual(len(researcher_publications(self.t)),84)
 def test_generated_views_compatible_and_reproducible(self):
  output=ROOT/'data/model_ready/dataset_v1_task007';manifest=json.loads((output/'model_data_manifest.json').read_text(encoding='utf-8'))
  self.assertEqual(len(load_profiles(output/'profiles.csv')),84);self.assertEqual(len(load_directions(output/'directions.csv')),11)
  for name,h in manifest['output_sha256'].items():self.assertEqual(sha256(output/name),h)
  with tempfile.TemporaryDirectory() as td:
   dst=Path(td)/'model';subprocess.run([sys.executable,str(ROOT/'scripts/prepare_model_data.py'),'--output-dir',str(dst)],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
   for name in [*manifest['output_sha256'],'model_data_manifest.json']:self.assertEqual((output/name).read_bytes(),(dst/name).read_bytes(),name)
   retry=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_model_data.py'),'--output-dir',str(dst)],cwd=ROOT,capture_output=True,text=True);self.assertNotEqual(retry.returncode,0)
 def test_dry_run_and_text(self):
  with tempfile.TemporaryDirectory() as td:
   out=Path(td)/'not-created'; result=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_model_data.py'),'--dry-run','--output-dir',str(out)],cwd=ROOT,capture_output=True,text=True,check=True)
   self.assertFalse(out.exists());self.assertEqual(json.loads(result.stdout)['output_counts']['direction_evidence.csv'],71)
  self.assertNotIn('nan',profile_model_text({'interests':'machine learning','skills':float('nan')}).lower())
  self.assertIn('machine learning',direction_model_text({'topics':'machine learning'}))
 def test_models_receive_same_directions_without_fitting(self):
  import types
  from unittest.mock import MagicMock,patch
  from researchpath.models import TFIDFRanker,SemanticRanker,HybridRanker
  d=model_directions(self.t['research_directions.csv'],direction_evidence(self.t))
  encoder=MagicMock();encoder.encode.return_value=[]
  fake=types.ModuleType('sentence_transformers');fake.SentenceTransformer=MagicMock(return_value=encoder)
  with patch('researchpath.recommendation.models.tfidf.TfidfVectorizer') as vectorizer, patch.dict(sys.modules,{'sentence_transformers':fake}):
   models=[TFIDFRanker(d),SemanticRanker(d),HybridRanker(d)]
  for model in models:self.assertEqual(model.directions['direction_id'].tolist(),d['direction_id'].tolist())
  self.assertEqual(vectorizer.return_value.fit_transform.call_count,1)
 def test_explicit_user_profile_cli(self):
  example=json.loads((ROOT/'tests/fixtures/model_profile_synthetic.json').read_text(encoding='utf-8-sig'))['profile'];example['preferences']='NA'
  with tempfile.TemporaryDirectory() as td:
   input_path=Path(td)/'profile.json';input_path.write_text(json.dumps(example),encoding='utf-8');out=Path(td)/'view'
   subprocess.run([sys.executable,str(ROOT/'scripts/prepare_model_data.py'),'--user-profiles-json',str(input_path),'--output-dir',str(out)],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
   p=load_profiles(out/'profiles.csv');self.assertEqual(len(p),85);row=p[p['profile_id']=='example-user'].iloc[0];self.assertEqual(row['skills'],'Python; Scikit-learn');self.assertEqual(row['profile_source'],'user_self_reported'); lossless,_=load_model_views(out); self.assertEqual(lossless[lossless['profile_id']=='example-user'].iloc[0]['preferences'],'NA')

if __name__=='__main__':unittest.main()
