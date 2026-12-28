"""Validate the locally constructed OAG interest benchmark."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest import validate
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1')
a=p.parse_args()
m=validate(a.benchmark_dir)
print('Validated:',m['split_counts'], 'candidates:',m['candidate_count'],'observed positives:',m['positive_count'])
