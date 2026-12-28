#!/usr/bin/env python3
"""Offline tokenizer-only diagnostics for the Task 014 training profiles."""
import argparse,os,sys,json,csv,platform
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.data import profile_text
from researchpath.benchmarks.oag_interest_inference import load_inference_inputs,budget_text,write_csv,write_json
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1/diagnostics');args=parser.parse_args()
p=Path(snapshot_download('sentence-transformers/all-MiniLM-L6-v2',revision='c9745ed1d9f207416be6d2e6f8de32d1f16199bf',local_files_only=True))
tok=AutoTokenizer.from_pretrained(str(p),local_files_only=True)
out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
if (out/'training_profile_token_lengths.csv').exists():raise FileExistsError('Training diagnostics already exist')
records=[];summaries={}
for rep in ('masked','original_titles'):
    profiles,_,_=load_inference_inputs(args.benchmark_dir,'train',rep)
    rows=[]
    for _,row in profiles.iterrows():
        _,info=budget_text(profile_text(row),tok,256);rows.append({'split':'train','representation':rep,'profile_id':row.profile_id,**info})
    records.extend(rows);lengths=np.array([r['total_tokens_with_special'] for r in rows]);total=sum(r['content_tokens'] for r in rows);discard=sum(r['discarded_content_tokens'] for r in rows)
    summaries['train/'+rep]={'profiles':len(rows),'within_limit':sum(not r['truncated'] for r in rows),'exceeding_limit':sum(r['truncated'] for r in rows),'token_length_min':int(lengths.min()),'token_length_median':float(np.median(lengths)),'token_length_p90':float(np.percentile(lengths,90)),'token_length_max':int(lengths.max()),'content_tokens_discarded':discard,'content_tokens_total':total,'fraction_tokens_discarded':discard/total,'empty_profiles':0,'nearly_empty_under_five_content_tokens':sum(r['retained_content_tokens']<5 for r in rows)}
write_csv(out/'training_profile_token_lengths.csv',records,list(records[0]));write_json(out/'training_truncation_summary.json',summaries)
print(json.dumps(summaries,indent=2))
