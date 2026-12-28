import importlib.util,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('task010_script',ROOT/'scripts/run_task010_experiments.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class ComparisonTests(unittest.TestCase):
 def test_pairwise(self):
  x=module.overlap(['a','b','c','d','e'],['a','e','c','z','k'])
  self.assertTrue(x['top1_agree']);self.assertEqual(x['top3_overlap'],2);self.assertEqual(x['top5_overlap'],3)
 def test_distribution(self):
  x=module.distribution([0,.5,1]);self.assertEqual(x['median'],.5);self.assertEqual(x['zero_count'],1)
if __name__=='__main__':unittest.main()
