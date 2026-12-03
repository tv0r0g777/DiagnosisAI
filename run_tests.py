"""Повтор 17 сценариев ЛР7 и исчерпывающая проверка 512 входов.
Запуск требует Tk и доступного графического дисплея; данные искусственные.
"""
import itertools,json,platform,sys,time,traceback
from pathlib import Path
import tkinter as tk
import rdflib
from app import Application
from constants import SYMPTOMS,WARNING
from engine import InferenceEngine
from knowledge_base import DX

ROOT=Path(__file__).parent

def main():
    root=tk.Tk();root.geometry('1100x780');root.title('DiagnosisAI — испытания')
    app=Application(root); root.update()
    engine=app.engine; records=[]
    def enter(t,keys=()):
        app.clear_button.invoke();app.temperature.set(t)
        for k in keys:app.flags[k].set(True)
        app.analyse_button.invoke();root.update();return app.last_result
    def scores(r): return {c.title:c.score for c in r.candidates}
    def check(t,keys,expected,codes,status='OK'):
        r=enter(t,keys);assert r is not None
        assert scores(r)==expected,(scores(r),expected)
        assert {m.code for c in r.candidates for m in c.matches}==set(codes)
        assert r.status==status
        if status=='R9':assert set(r.leaders)==set(expected)
        assert WARNING in app.output.get('1.0','end')
        return f'{r.status}: {scores(r)}; правила {codes}'
    def invalid(t,expected,keys=()):
        assert enter(t,keys) is None;assert expected in app.error.get();assert app.error_label.winfo_ismapped();assert app.error_label.winfo_height()>1;assert not app.output.get('1.0','end').strip()
        return app.error.get()
    def initial():
        assert len(app.checkbuttons)==8 and all(x.winfo_ismapped() for x in app.checkbuttons.values())
        assert app.temperature_entry.winfo_ismapped() and app.analyse_button.winfo_ismapped() and app.clear_button.winfo_ismapped()
        assert app.warning.winfo_ismapped() and app.warning.cget('text')==WARNING
        assert not app.temperature.get() and not any(x.get() for x in app.flags.values())
        return 'Поле, 8 флажков, кнопки и предупреждение видимы.'
    def ontology():
        s=engine.knowledge.statistics();assert s=={'classes':10,'object_properties':7,'data_properties':10,'rules':10,'categories':4,'features':9,'rule_feature_links':25},s
        q='SELECT ?sym WHERE { dx:Правило_R7 dx:используетСимптом ?sym }'
        assert DX.ПотеряОбоняния in {row.sym for row in engine.knowledge.graph.query(q,initNs={'dx':DX})}
        return str(s)
    def repeat():
        check('36,6',['cough','runny_nose'],{'ОРВИ':1},['R1']);app.flags['runny_nose'].set(False);app.analyse_button.invoke();root.update()
        assert app.last_result.status=='R10' and 'ОРВИ' not in app.output.get('1.0','end');return 'ОРВИ → R10; старый вывод заменён.'
    def clear():
        app.clear_button.invoke();root.update();assert not app.temperature.get() and not any(x.get() for x in app.flags.values()) and not app.error.get() and not app.output.get('1.0','end').strip() and app.last_result is None
        return 'Форма очищена.'
    cases=[('Исходное окно',initial),('Пустой набор',lambda:check('36,6',[],{},[],'R10')),('Кашель и насморк',lambda:check('36,6',['cough','runny_nose'],{'ОРВИ':1},['R1'])),('Озноб и мышечная боль',lambda:check('38,0',['chills','muscle_pain'],{'Грипп':2},['R3'])),('Боль в горле',lambda:check('38,0',['sore_throat'],{'Ангина':2},['R5'])),('Кашель и потеря обоняния',lambda:check('36,6',['cough','loss_smell'],{'COVID-19':2},['R7'])),('Равенство',lambda:check('36,6',['cough','runny_nose','sore_throat','loss_smell'],{'COVID-19':2,'ОРВИ':2},['R7','R1','R2'],'R9')),('Нечисловая температура',lambda:invalid('abc','числом')),('Температура вне диапазона',lambda:invalid('99','диапазон')),('Ниже порога',lambda:check('37,49',['chills','muscle_pain'],{},[],'R10')),('Ровно порог',lambda:check('37,5',['chills','muscle_pain'],{'Грипп':2},['R3'])),('Альтернатива R6',lambda:check('38,0',['runny_nose','sore_throat'],{'Ангина':1},['R6'])),('Пример ЛР3',lambda:check('38,0',['cough','headache','weakness','muscle_pain','loss_smell'],{'COVID-19':4,'Грипп':1},['R4','R7','R8'])),('Пропущенная температура',lambda:invalid('','числом',['cough'])),('OWL и SPARQL',ontology),('Повторный расчёт',repeat),('Очистка',clear)]
    for i,(name,fn) in enumerate(cases):
        try: actual=fn();status='Pass'
        except Exception as e:actual=repr(e);status='Fail';traceback.print_exc()
        record={'id':f'TC-{i:02}','name':name,'status':status,'actual':actual};records.append(record);print(f"{record['id']}  {status:4}  {name}")
    # Независимый эталон: булевы формулы из таблицы 4 ЛР2, не чтение JSON.
    start=time.perf_counter(); combos=0; mismatches=[]; distribution={}
    for t,h in [('36,6',False),('37,5',True)]:
        for bits in itertools.product((False,True),repeat=8):
            c,n,s,g,w,z,m,l=bits
            expected={'ОРВИ':int(c and n)+int(c and n and s),'Грипп':2*int(h and z and m)+int(h and c and g and w),'Ангина':2*int(h and s and not c and not n)+int(h and s and (c or n)),'COVID-19':2*int(l and c)+2*int(l and h and w)}
            expected={k:v for k,v in expected.items() if v}
            r=engine.analyse(t,{k for k,b in zip(SYMPTOMS,bits) if b});combos+=1
            lead={k for k,v in expected.items() if v==max(expected.values())} if expected else set()
            if scores(r)!=expected or set(r.leaders)!=lead or r.status!=('R10' if not lead else 'R9' if len(lead)>1 else 'OK'):mismatches.append({'temperature':t,'bits':bits})
            distribution[r.status]=distribution.get(r.status,0)+1
    elapsed=(time.perf_counter()-start)*1000
    passed=sum(r['status']=='Pass' for r in records)
    report={'environment':{'platform':platform.platform(),'python':platform.python_version(),'tk':root.tk.call('info','patchlevel'),'rdflib':rdflib.__version__},'synthetic_only':True,'passed':passed,'failed':len(records)-passed,'cases':records,'exhaustive':{'total':combos,'mismatches':len(mismatches),'details':mismatches,'status_counts':distribution,'elapsed_ms':elapsed},'ontology':engine.knowledge.statistics()}
    root.destroy();out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'test_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    text='\n'.join(f"{r['id']} {r['status']} {r['name']} — {r['actual']}" for r in records)+f'\n\nИтого: {passed}/{len(records)} Pass.\nИсчерпывающая проверка: {combos-len(mismatches)}/{combos}, {elapsed:.3f} мс.\nТолько искусственные данные; не клиническая точность.\n'
    (out/'test-results.txt').write_text(text,encoding='utf-8');print(f'\n{passed}/{len(records)} Pass; {combos-len(mismatches)}/{combos} комбинаций совпали с эталоном; {elapsed:.3f} ms')
    return int(passed!=len(records) or bool(mismatches))
if __name__=='__main__':sys.exit(main())
