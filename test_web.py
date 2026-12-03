"""Проверки HTTP API на искусственных входах без Tkinter."""
import json, threading, unittest, platform, sys
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from main import Server, make_handler, EXAMPLES
from engine import InferenceEngine

class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=Server(('127.0.0.1',0),make_handler(InferenceEngine()))
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.url='http://127.0.0.1:'+str(cls.server.server_port)
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def get(self,path):
        with urlopen(self.url+path,timeout=10) as r: return r.read()
    def post(self,data):
        req=Request(self.url+'/api/analyse',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=10) as r:return json.load(r)
    def test_index(self): self.assertIn(b'DiagnosisAI',self.get('/'))
    def test_info(self):
        d=json.loads(self.get('/api/info'));self.assertEqual(len(d['rules']),10);self.assertEqual(len(d['symptoms']),8);self.assertEqual(d['statistics']['classes'],10)
    def test_example(self):
        r=self.post(EXAMPLES[0]);self.assertEqual({x['title']:x['score'] for x in r['candidates']},{'COVID-19':4,'Грипп':1});self.assertEqual(r['leaders'],['COVID-19'])
    def test_tie(self): self.assertEqual(self.post(EXAMPLES[1])['status'],'R9')
    def test_no_match(self):self.assertEqual(self.post(EXAMPLES[2])['status'],'R10')
    def test_bad_temperature(self):
        with self.assertRaises(HTTPError) as e:self.post({'temperature':'abc','selected':[]})
        self.assertEqual(e.exception.code,400)
    def test_unknown_symptom(self):
        with self.assertRaises(HTTPError) as e:self.post({'temperature':'36.6','selected':['unknown']})
        self.assertEqual(e.exception.code,400)
    def test_reports(self):self.assertIn('desktop',json.loads(self.get('/api/tests')))
    def test_diagram(self):self.assertTrue(self.get('/ontology.png').startswith(b'\x89PNG'))
    def test_not_found(self):
        with self.assertRaises(HTTPError) as e:self.get('/unknown')
        self.assertEqual(e.exception.code,404)

class RecordingResult(unittest.TextTestResult):
    def __init__(self,*a,**kw):super().__init__(*a,**kw);self.cases=[]
    def addSuccess(self,test):super().addSuccess(test);self.cases.append({'name':test._testMethodName,'status':'Pass'})
    def addFailure(self,test,err):super().addFailure(test,err);self.cases.append({'name':test._testMethodName,'status':'Fail'})
    def addError(self,test,err):super().addError(test,err);self.cases.append({'name':str(test),'status':'Fail'})
if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(WebTests)
    result=unittest.TextTestRunner(verbosity=2,resultclass=RecordingResult).run(suite)
    report={'total':result.testsRun,'passed':sum(c['status']=='Pass' for c in result.cases),'cases':result.cases,'platform':platform.platform(),'python':platform.python_version()}
    (Path(__file__).parent/'results/web_test_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    sys.exit(not result.wasSuccessful())
