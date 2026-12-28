import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock,patch

ROOT=Path(__file__).resolve().parents[1]

class ComparisonTests(unittest.TestCase):
 def test_overlap_and_agreement(self):
  # The experiment module imports optional runtime dependencies; provide a stub for offline tests.
  fake=MagicMock()
  with patch.dict(sys.modules,{'sentence_transformers':fake}):
   spec=importlib.util.spec_from_file_location('task009_script',ROOT/'scripts/run_task009_experiments.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  make=lambda ids:[{'direction_id':x} for x in ids]
  value=module.comparison(make(['a','c','d','e','f']),make(['b','a','c','e','g']))
  self.assertEqual(value['top3_overlap'],2);self.assertEqual(value['top5_overlap'],3);self.assertFalse(value['top1_agreement'])

if __name__=='__main__':unittest.main()
