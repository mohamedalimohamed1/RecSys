import sys,unittest
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.evaluation.judgments import resolve_judgments

class JudgmentTests(unittest.TestCase):
 def setUp(self):self.raw=pd.read_csv(ROOT/'tests/fixtures/task011_synthetic_judgments.csv',dtype=str,keep_default_na=False);self.p=['synthetic-profile'];self.d=['a','b','c']
 def test_complete_grades_and_unanimous(self):
  second=self.raw.copy();second['annotator_id']='synthetic-judge-2';rows,report=resolve_judgments(pd.concat([self.raw,second]),self.p,self.d)
  self.assertEqual(report['complete_profiles'],self.p);self.assertTrue(all(x['resolution']=='unanimous' for x in rows));self.assertEqual([x['relevance'] for x in rows],[3,2,0])
 def test_incomplete_unable_and_adjudication(self):
  row=self.raw.copy();row.loc[1,'relevance']='';row.loc[1,'unable_to_judge']='true'
  resolved,report=resolve_judgments(row,self.p,self.d);self.assertEqual(report['complete_profiles'],[]);self.assertEqual(report['unresolved'][0]['reason'],'unable_to_judge');self.assertEqual(len(resolved),2)
  adjudication=pd.DataFrame([{'profile_id':self.p[0],'direction_id':'b','relevance':'1','adjudicator_id':'synthetic-adjudicator','rationale':'synthetic test'}])
  resolved,report=resolve_judgments(row,self.p,self.d,adjudication);self.assertEqual(report['complete_profiles'],self.p);self.assertEqual(resolved[1]['resolution'],'explicit_human_adjudication')
  _,report=resolve_judgments(self.raw.iloc[:2],self.p,self.d);self.assertEqual(report['unresolved'][0]['reason'],'missing')
 def test_disagreement_and_blank(self):
  second=self.raw.iloc[[0]].copy();second['annotator_id']='second';second['relevance']='1'
  blank=self.raw.iloc[[1]].copy();blank['annotator_id']='';blank['relevance']='';blank['unable_to_judge']=''
  _,report=resolve_judgments(pd.concat([self.raw,second,blank]),self.p,self.d);self.assertTrue(report['unresolved'][0]['has_disagreement']);self.assertEqual(report['blank_template_rows'],1)
  blank['annotator_id']='synthetic-judge';_,report=resolve_judgments(blank,self.p,self.d)
  self.assertEqual(report['blank_template_rows'],1);self.assertEqual(report['observed_judgments'],0);self.assertEqual(report['unresolved_pairs'],3)
 def test_invalid(self):
  for field,value in [('relevance','4'),('relevance','1.5'),('profile_id','unknown'),('direction_id','unknown'),('unable_to_judge','yes'),('rubric_version','wrong')]:
   data=self.raw.copy();data.loc[0,field]=value
   with self.subTest(field=field,value=value),self.assertRaises(ValueError):resolve_judgments(data,self.p,self.d)
  with self.assertRaises(ValueError):resolve_judgments(pd.concat([self.raw,self.raw]),self.p,self.d)
  data=self.raw.copy();data.loc[0,'unable_to_judge']='true'
  with self.assertRaises(ValueError):resolve_judgments(data,self.p,self.d)

if __name__=='__main__':unittest.main()
