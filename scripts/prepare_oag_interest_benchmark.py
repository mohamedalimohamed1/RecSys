"""Prepare a local, deterministic OAG interest benchmark; no network or models."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest import build
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source-dir',type=Path,default=ROOT/'data/collected/raw_data')
p.add_argument('--output-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1')
p.add_argument('--seed',type=int,default=14014)
a=p.parse_args()
print(build(a.source_dir,a.output_dir,a.seed))
