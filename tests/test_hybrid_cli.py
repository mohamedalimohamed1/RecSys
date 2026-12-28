import csv,importlib.util,io,json,sys,tempfile,types,unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('hybrid_cli_test',ROOT/'scripts/recommend.py');cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
class FakeEncoder:
 def __init__(self,*a,**k):pass
 def encode(self,texts,normalize_embeddings,show_progress_bar):return np.tile([1.,0.],(len(texts),1))

class CLITests(unittest.TestCase):
 def test_hybrid_json_csv_and_overwrite(self):
  fake=types.ModuleType('sentence_transformers');fake.SentenceTransformer=FakeEncoder
  with tempfile.TemporaryDirectory() as td:
   inp=Path(td)/'profile.json';inp.write_text(json.dumps({'profile_id':'synthetic','interests':['robotics']}),encoding='utf-8')
   for ext in ('json','csv'):
    out=Path(td)/('result.'+ext);args=['recommend.py','--model','hybrid','--profile-json',str(inp),'--top-k','3','--output',str(out)]
    with patch.dict(sys.modules,{'sentence_transformers':fake}),patch.object(sys,'argv',args),redirect_stdout(io.StringIO()):
     self.assertEqual(cli.main(),0)
     with self.assertRaises(FileExistsError):cli.main()
    if ext=='json':
     result=json.loads(out.read_text(encoding='utf-8'));self.assertEqual(result['model'],'hybrid');self.assertEqual(len(result['recommendations']),3);self.assertEqual(result['recommendations'][0]['skill_status'],'profile_unavailable')
    else:
     with out.open(encoding='utf-8',newline='') as f:row=next(csv.DictReader(f))
     self.assertEqual(row['model'],'hybrid');self.assertIn('semantic',json.loads(row['weighted_contributions']))

if __name__=='__main__':unittest.main()
