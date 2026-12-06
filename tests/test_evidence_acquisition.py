import copy,sys,unittest,json,subprocess,tempfile,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from researchpath.evidence_acquisition import read,plan,normalize_doi,build,coverage
from researchpath.evidence_screening import identities

class AcquisitionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  a=ROOT/'data/processed/direction_catalogue_expansion_v1';b=ROOT/'data/processed/catalogue_evidence_screen_v1'
  cls.d=read(a/'directions.csv');cls.w=read(a/'publications.csv');cls.e=read(b/'screened_direction_publications.csv');cls.c=read(b/'direction_coverage_after_screening.csv')
 def test_plan_limits_and_priority(self):
  p=plan(self.d,self.c);s=[r for r in p if r['query_id']];self.assertEqual(len(s),14);self.assertEqual(len({x['direction_id'] for x in s}),7);self.assertTrue(all(x['prior_coverage_status']!='provisional_candidate_coverage' for x in s));self.assertTrue(all(int(x['per_page'])<=20 for x in s))
 def test_preserve_all_prior_rows_and_statuses(self):
  w,n,l,rows,identity,disc,skip=build(self.d,self.w,self.e,[]);self.assertEqual((len(w),len(rows),len(n),len(l)),(71,71,0,0))
  old={(x['direction_id'],x['openalex_id']):x for x in self.e}
  for r in rows:
   origin=old[(r['direction_id'],r['openalex_id'])]
   for k in origin:self.assertEqual(r[k],origin[k])
   self.assertEqual(r['previous_machine_evidence_status'],origin['machine_evidence_status'])
 def test_identity_and_doi_normalization(self):
  self.assertEqual(normalize_doi('https://doi.org/10.1000/ABC'),'10.1000/abc');self.assertEqual(normalize_doi('doi:10.1000/abc'),'10.1000/abc')
  w,n,l,rows,identity,disc,skip=build(self.d,self.w,self.e,[]);self.assertEqual(sum(x['current_identity_review_required']=='true' for x in rows),5)
 def test_coverage_does_not_count_identity_or_retracted(self):
  w,n,l,rows,identity,disc,skip=build(self.d,self.w,self.e,[]);cov=coverage(self.d,rows,self.c)
  for row in cov:
   eligible=[x for x in rows if x['direction_id']==row['direction_id'] and x['machine_evidence_status']=='direct_candidate' and x['current_identity_review_required']=='false' and x['current_retraction_status'].casefold() not in ('true','1') and x['evidence_type']=='abstract']
   self.assertEqual(row['after_provisional_independent_direct'],len(eligible))

 def test_cache_dedup_and_source_lineage(self):
  cache=ROOT/'data/collected/openalex_task005';meta=json.loads((cache/'q01.meta.json').read_text(encoding='utf-8'));raw=json.loads((cache/'q01.json').read_text(encoding='utf-8'))
  works,news,links,rows,identity,discovery,skip=build(self.d,self.w,self.e,[(meta,raw),(meta,raw)])
  self.assertEqual(len(news),17);self.assertEqual(len(links),17);self.assertEqual(len(works),len({w['openalex_id'] for w in works}));self.assertEqual(skip,0)
  self.assertTrue(all(x['human_review_status']=='unreviewed' for x in rows));self.assertTrue(all(x['source_task']=='task004' or x['discovery_query_id']=='q01' for x in rows))
 def test_partial_cache_reproducible_and_manifest_hashes(self):
  out=ROOT/'data/processed/catalogue_evidence_expansion_v2';m=json.loads((out/'task005_manifest.json').read_text(encoding='utf-8'));q=json.loads((out/'task005_quality_report.json').read_text(encoding='utf-8'))
  self.assertFalse(q['collection_complete']);self.assertEqual(len(q['missing_query_ids']),13)
  from researchpath.evidence_acquisition import sha
  for name,h in m['source_sha256'].items():self.assertEqual(sha(ROOT/name),h)
  for name,h in m['cache_sha256'].items():self.assertEqual(sha(ROOT/name),h)
  for name,h in m['output_sha256'].items():self.assertEqual(sha(out/name),h)
  with tempfile.TemporaryDirectory() as t:
   dst=Path(t)
   for name in ('collection_plan.csv','preflight.json','collection_progress.json','collection_attempt_history.jsonl','budget_preflight.json'):
    shutil.copyfile(out/name,dst/name)
   subprocess.run([sys.executable,str(ROOT/'scripts/acquire_catalogue_evidence.py'),'--build','--allow-partial','--output-dir',str(dst)],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
   for name in m['output_sha256']:self.assertEqual((out/name).read_bytes(),(dst/name).read_bytes(),name)

if __name__=='__main__':unittest.main()
