import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts/recommend.py'

class CLITests(unittest.TestCase):
 def run_cli(self,*args):return subprocess.run([sys.executable,str(SCRIPT),*map(str,args)],cwd=ROOT,text=True,capture_output=True)
 def test_example_json_and_overwrite(self):
  with tempfile.TemporaryDirectory() as td:
   output=Path(td)/'result.json'
   result=self.run_cli('--profile-json',ROOT/'tests/fixtures/model_profile_synthetic.json','--output',output)
   # This fixture wraps the profile, so use its inner object as actual CLI input.
   self.assertNotEqual(result.returncode,0)
   profile=json.loads((ROOT/'tests/fixtures/model_profile_synthetic.json').read_text(encoding='utf-8-sig'))['profile']
   inp=Path(td)/'input.json';inp.write_text(json.dumps(profile),encoding='utf-8')
   self.assertEqual(self.run_cli('--profile-json',inp,'--top-k','3','--output',output).returncode,0)
   data=json.loads(output.read_text(encoding='utf-8'));self.assertEqual(len(data['recommendations']),3)
   self.assertNotEqual(self.run_cli('--profile-json',inp,'--output',output).returncode,0)
   self.assertEqual(self.run_cli('--profile-json',inp,'--output',output,'--overwrite').returncode,0)
 def test_unknown_and_missing(self):
  self.assertNotEqual(self.run_cli('--profile-id','not-a-profile').returncode,0)
  self.assertNotEqual(self.run_cli('--profile-id','x','--dataset-dir',ROOT/'tests/fixtures/nope').returncode,0)
 def test_csv_empty_status_and_known_profile(self):
  with tempfile.TemporaryDirectory() as td:
   inp=Path(td)/'input.json';out=Path(td)/'out.csv'
   inp.write_text(json.dumps({'profile_id':'synthetic-empty'}),encoding='utf-8')
   self.assertEqual(self.run_cli('--profile-json',inp,'--output',out).returncode,0)
   with out.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
   self.assertEqual(rows[0]['status'],'insufficient_text');self.assertEqual(rows[0]['rank'],'')
   profiles=ROOT/'data/model_ready/dataset_v1_task007/profiles.csv'
   with profiles.open(encoding='utf-8',newline='') as f:pid=next(csv.DictReader(f))['profile_id']
   result=self.run_cli('--profile-id',pid,'--top-k','3')
   self.assertEqual(result.returncode,0);self.assertIn('3.',result.stdout)

if __name__=='__main__':unittest.main()
