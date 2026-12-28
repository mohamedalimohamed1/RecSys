#!/usr/bin/env python3
"""Record the actual Task 015 model configuration used by Task 016."""
import argparse,importlib.metadata,json,platform,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest_inference import sha,write_json
from validate_task016_oag_evaluation import verify

def hashes(path):return {p.relative_to(path).as_posix():sha(p) for p in path.rglob('*') if p.is_file()}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_v1');p.add_argument('--comparison-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_repro_v1');a=p.parse_args();out=a.output_dir.resolve();other=a.comparison_dir.resolve();allowed=(ROOT/'outputs').resolve()
    if out==other or allowed not in out.parents or allowed not in other.parents or hashes(out)!=hashes(other):raise ValueError('Expected matching distinct output directories')
    source=ROOT/'outputs/task015_oag_models_v1/manifests/model_configuration.json';raw=source.read_bytes();config=json.loads(raw)
    software={'python':platform.python_version(),**{name:importlib.metadata.version(name) for name in ('numpy','pandas','matplotlib','scikit-learn')}}
    for directory in (out,other):
        mp=directory/'manifests/evaluation_manifest.json';m=json.loads(mp.read_text(encoding='utf-8'));dest=directory/'manifests/task015_model_configuration.json';versions=directory/'manifests/evaluation_software_versions.json'
        if dest.exists() or versions.exists():raise FileExistsError('Model provenance already recorded')
        if m['source_hashes']['ranking_manifest_sha256']!=sha(ROOT/'outputs/task015_oag_models_v1/manifests/experiment_manifest.json'):raise ValueError('Ranking manifest changed')
        dest.write_bytes(raw);write_json(versions,software)
        report=directory/'final_evaluation_report.md'
        with report.open('a',encoding='utf-8') as f:f.write(f"\n## Model provenance\n\nTF-IDF used candidate-only fitting with English stop words and unigrams/bigrams. Sentence-BERT used `{config['model_identifier']}` at revision `{config['model_revision']}` on {config['device']} with normalized {config['embedding_dimension']}-dimensional embeddings. Hybrid used the unchanged weights {config['hybrid_weights']}. The full Task 015 configuration and evaluation software versions are copied into `manifests/`.\n")
        for item in (dest,versions,report):m['output_sha256'][item.relative_to(directory).as_posix()]=sha(item)
        m['implementation_sha256']['scripts/record_task016_model_provenance.py']=sha(Path(__file__));write_json(mp,m)
    if hashes(out)!=hashes(other):raise ValueError('Output trees diverged')
    verify(out,ROOT/'data/benchmarks/oag_interest_v1',ROOT/'outputs/task015_oag_models_v1');verify(other,ROOT/'data/benchmarks/oag_interest_v1',ROOT/'outputs/task015_oag_models_v1')
    print('Model provenance recorded; both outputs match across',len(hashes(out)),'files.')
if __name__=='__main__':main()
