import csv,importlib.util,io,json,sys,tempfile,types,unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
packet=module('task011_packet','scripts/prepare_evaluation_packet.py');runner=module('task011_runner','scripts/run_task011_evaluation.py')

class ProtocolTests(unittest.TestCase):
 def test_packet_and_synthetic_judgment_workflow(self):
  with tempfile.TemporaryDirectory() as temp:
   d=Path(temp);example=json.loads((ROOT/'tests/fixtures/model_profile_synthetic.json').read_text(encoding='utf-8-sig'))['profile']
   inputs=d/'profiles.json';inputs.write_text(json.dumps([example]),encoding='utf-8')
   for target in ('packet1','packet2'):
    with patch.object(sys,'argv',['prepare','--profiles-json',str(inputs),'--output-dir',str(d/target),'--seed','111']),redirect_stdout(io.StringIO()):packet.main()
   one=d/'packet1';two=d/'packet2'
   for name in ['profiles.csv','directions.csv','assignments.csv','judgments_template.csv','packet_manifest.json']:
    self.assertEqual((one/name).read_bytes(),(two/name).read_bytes())
   text=(one/'assignments.csv').read_text(encoding='utf-8');self.assertNotIn('score',text);self.assertNotIn('ranking',text)
   with (one/'judgments_template.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
   self.assertEqual(len(rows),11);self.assertTrue(all(not x['relevance'] and not x['annotator_id'] for x in rows))
   att=d/'attestation.json';att.write_text(json.dumps({'cohort_id':'synthetic-test','cohort_type':'constructed_scenarios','profile_provenance':'synthetic fixture','judgment_provenance':'synthetic test fixtures only','independent_human_judgments':True,'blind_to_model_outputs':True,'consent_or_authorized_scenario_use':True}),encoding='utf-8')
   # Synthetic attestation and ratings exercise software only; they are not human judgments.
   blank=d/'blank.csv';blank.write_bytes((one/'judgments_template.csv').read_bytes());out=d/'pending'
   args=['run','--packet',str(one),'--judgments',str(blank),'--attestation',str(att),'--output-dir',str(out)]
   with patch.object(sys,'argv',args),patch.object(runner,'create_pipeline',side_effect=AssertionError('must not rank')),redirect_stdout(io.StringIO()):runner.main()
   self.assertFalse((out/'quality').exists());self.assertEqual(json.loads((out/'validation/coverage_report.json').read_text())['unresolved_pairs'],11)
   for index,row in enumerate(rows):row.update(annotator_id='synthetic-judge',relevance=str(index%4),unable_to_judge='false')
   judged=d/'synthetic_judgments.csv'
   with judged.open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
   class FakePipeline:
    def __init__(self,model,directions):
     self.model=model;self.directions=directions
     self.ranker=types.SimpleNamespace(weights=[.65,.25,.10],model=types.SimpleNamespace(device='cpu',get_sentence_embedding_dimension=lambda:384))
    def recommend(self,profile,k):
     return {'status':'ranked','recommendations':[{'direction_id':did} for did in sorted(self.directions.direction_id)]}
   fake_st=types.ModuleType('sentence_transformers');fake_st.__version__='synthetic'
   fake_torch=types.ModuleType('torch');fake_torch.__version__='synthetic'
   fake_hub=types.ModuleType('huggingface_hub');fake_hub.snapshot_download=lambda *a,**k:'synthetic-snapshot'
   args=['run','--packet',str(one),'--judgments',str(judged),'--attestation',str(att),'--output-dir',str(d/'result')]
   with patch.object(sys,'argv',args),patch.object(runner,'create_pipeline',side_effect=lambda m,ds,e:FakePipeline(m,ds)),patch.dict(sys.modules,{'sentence_transformers':fake_st,'torch':fake_torch,'huggingface_hub':fake_hub}),redirect_stdout(io.StringIO()):runner.main()
   result=d/'result';self.assertTrue((result/'quality/qrels.csv').exists());self.assertEqual(json.loads((result/'evaluation_manifest.json').read_text())['status'],'quality_results_available')
   with (result/'quality/per_profile_metrics.csv').open(encoding='utf-8',newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),3)
   self.assertEqual((result/'validation/judgments_raw.csv').read_bytes(),judged.read_bytes())
   with self.assertRaises(FileExistsError),patch.object(sys,'argv',args),redirect_stdout(io.StringIO()):runner.main()
 def test_attestation_required(self):
  with tempfile.TemporaryDirectory() as d:
   args=['run','--packet',str(Path(d)/'missing'),'--output-dir',str(Path(d)/'output')]
   with patch.object(sys,'argv',args),self.assertRaises(ValueError):runner.main()

if __name__=='__main__':unittest.main()
