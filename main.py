"""Локальный веб-интерфейс учебной экспертной системы DiagnosisAI."""
import argparse
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import webbrowser
from engine import InferenceEngine
from constants import SYMPTOMS, LABELS, WARNING
from research import init_db, catalogue, report

ROOT = Path(__file__).resolve().parent
CATEGORIES = ['ОРВИ', 'Грипп', 'Ангина', 'COVID-19']
EXAMPLES = [
    {'name':'Демонстрационный сценарий', 'temperature':'38,0', 'selected':['cough','headache','weakness','muscle_pain','loss_smell']},
    {'name':'Равенство баллов · R9', 'temperature':'36,6', 'selected':['cough','runny_nose','sore_throat','loss_smell']},
    {'name':'Нет совпадений · R10', 'temperature':'36,6', 'selected':[]},
]

def make_handler(engine):
    init_db(engine.knowledge)
    class Handler(BaseHTTPRequestHandler):
        def send_data(self, content, status=200, mime='application/json; charset=utf-8'):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(content)

        def reply(self, obj, status=200):
            self.send_data(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(), status)

        def do_GET(self):
            paths = {'/':(ROOT/'web/index.html','text/html; charset=utf-8'),
                     '/architecture.png':(ROOT/'docs/architecture.png','image/png'),
                     '/ontology.png':(ROOT/'docs/ontology.png','image/png')}
            if self.path in paths:
                path,mime = paths[self.path]
                self.send_data(path.read_bytes(),mime=mime)
            elif self.path == '/api/info':
                k = engine.knowledge
                self.reply({'warning':WARNING, 'categories':CATEGORIES,
                    'symptoms':[{'id':s,'label':LABELS[s]} for s in SYMPTOMS],
                    'examples':EXAMPLES,'statistics':k.statistics(),
                    'rules':[{'code':r.code,'title':r.title,'weight':r.weight,'condition':r.condition} for r in k.rules]})
            elif self.path == '/api/database':
                self.reply(catalogue())
            elif self.path == '/api/research':
                self.reply(report())
            elif self.path == '/api/tests':
                data=json.loads((ROOT/'results/test_results.json').read_text(encoding='utf-8'))
                p=ROOT/'results/web_test_results.json'
                self.reply({'desktop':data,'web':json.loads(p.read_text(encoding='utf-8')) if p.exists() else None})
            else: self.reply({'error':'Ресурс не найден'},404)

        def do_POST(self):
            if self.path != '/api/analyse':
                self.reply({'error':'Ресурс не найден'},404); return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=8192: raise ValueError('Некорректный размер запроса.')
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict) or not isinstance(data.get('selected'),list) or not all(isinstance(s,str) for s in data['selected']):
                    raise ValueError('Некорректные входные признаки.')
                r=engine.analyse(data.get('temperature',''),data['selected'])
                self.reply({'temperature':str(r.temperature),'status':r.status,'leaders':r.leaders,
                    'candidates':[{'title':c.title,'score':c.score,'matches':[{'code':m.code,'weight':m.weight,'condition':m.condition,'names':m.names} for m in c.matches]} for c in r.candidates], 'warning':WARNING})
            except (ValueError,TypeError,UnicodeError) as e: self.reply({'error':str(e)},400)
    return Handler

class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1],(ConnectionResetError,BrokenPipeError)): return
        super().handle_error(request,client_address)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8501)
    p.add_argument('--no-browser',action='store_true')
    a=p.parse_args()
    engine=InferenceEngine()
    with Server(('127.0.0.1',a.port),make_handler(engine)) as server:
        url=f'http://127.0.0.1:{server.server_port}'
        print(f'DiagnosisAI — учебная экспертная система\n{url}\nCtrl+C — завершение',flush=True)
        if not a.no_browser: webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass

if __name__=='__main__': main()
