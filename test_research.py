"""Offline verification of the database and training pipeline (synthetic fixture only)."""
import tempfile, unittest, itertools, threading, json
from pathlib import Path
from urllib.request import urlopen
import pandas as pd
from knowledge_base import KnowledgeBase
from research import init_db,catalogue,report,save_experiment,FEATURES
from train_research import read_data,benchmark
from main import Server,make_handler
from engine import InferenceEngine

class ResearchTests(unittest.TestCase):
    def test_catalogue(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'db.sqlite3';init_db(KnowledgeBase(),path);init_db(KnowledgeBase(),path)
            result=catalogue(path);self.assertEqual(result['counts']['diseases'],4);self.assertEqual(result['counts']['symptoms'],9);self.assertEqual(result['counts']['rules'],10);self.assertEqual(result['counts']['rule_symptoms'],25);self.assertEqual(result['records'],0);self.assertEqual(report(path)['status'],'not_trained')
    def test_training_fixture(self):
        # Artificial records exclusively for pipeline testing; never shipped as clinical data.
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);rows=[]
            for day in pd.date_range('2020-01-01',periods=10):
                for bits in itertools.product([0,1],repeat=5):
                    for repeat in range(3):
                        rows.append(dict(test_date=day,**dict(zip(FEATURES,bits)),corona_result='positive' if sum(bits)>=3 else 'negative'))
            rows.append(dict(rows[0],corona_result='other'));rows.append(dict(rows[0],cough=None))
            p=folder/'test.csv';pd.DataFrame(rows).to_csv(p,index=False)
            df,original,sha=read_data(p);self.assertEqual(original-len(df),2)
            result,counts,models=benchmark(df,original,sha,'SYNTHETIC TEST FIXTURE ONLY')
            self.assertLess(result['train_end'],result['test_start']);self.assertEqual(result['train']+result['test'],len(df));self.assertEqual(len(models),3)
            for m in result['metrics']:self.assertEqual(sum(sum(row) for row in m['confusion']),result['test'])
            path=folder/'db.sqlite3';init_db(KnowledgeBase(),path);save_experiment(counts,result,path)
            self.assertEqual(catalogue(path)['records'],len(df));self.assertEqual(report(path)['origin'],'SYNTHETIC TEST FIXTURE ONLY')
    def test_new_endpoints(self):
        with Server(('127.0.0.1',0),make_handler(InferenceEngine())) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                url=f'http://127.0.0.1:{server.server_port}'
                with urlopen(url+'/api/database',timeout=10) as r: self.assertEqual(json.load(r)['counts']['rules'],10)
                with urlopen(url+'/api/research',timeout=10) as r: self.assertIn(json.load(r)['status'],('not_trained','trained'))
                with urlopen(url+'/',timeout=10) as r:
                    html=r.read().decode();self.assertNotIn('id="warning"',html);self.assertIn('Машинное обучение',html);self.assertNotIn('Пример ЛР №3',html)
            finally: server.shutdown();thread.join()
if __name__=='__main__':unittest.main(verbosity=2)
