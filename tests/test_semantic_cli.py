import csv
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('recommend_cli_task009',ROOT/'scripts/recommend.py')
cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)

class SemanticCLITests(unittest.TestCase):
 def test_model_selection_json_csv_and_overwrite(self):
  class FakePipe:
   def recommend(self,profile,k):
    return {'profile_id':profile['profile_id'],'model':'semantic','status':'ranked','recommendations':[{'profile_id':profile['profile_id'],'rank':1,'direction_id':'synthetic-direction','title':'Synthetic direction','description':'Synthetic','score':0.5,'methods':'','skills':'','explanation':'embedding similarity, not suitability','supporting_publications':[],'publication_evidence_status':'unavailable'}]}
  with tempfile.TemporaryDirectory() as td:
   profile=Path(td)/'profile.json';profile.write_text(json.dumps({'profile_id':'synthetic','interests':['robot']}),encoding='utf-8')
   for suffix in ('json','csv'):
    out=Path(td)/('result.'+suffix);argv=['recommend.py','--model','semantic','--profile-json',str(profile),'--top-k','3','--output',str(out)]
    with patch.object(sys,'argv',argv),patch.object(cli,'create_pipeline',return_value=FakePipe()) as factory,redirect_stdout(io.StringIO()):
     self.assertEqual(cli.main(),0);self.assertEqual(factory.call_args.args[0],'semantic')
     with self.assertRaises(FileExistsError):cli.main()
    if suffix=='json':self.assertEqual(json.loads(out.read_text(encoding='utf-8'))['model'],'semantic')
    else:
     with out.open(encoding='utf-8',newline='') as f:self.assertEqual(next(csv.DictReader(f))['model'],'semantic')

if __name__=='__main__':unittest.main()
