"""Download the original public archive and compare models on historical test results."""
import argparse, io, zipfile, hashlib, json
from pathlib import Path
from urllib.request import urlopen,Request
import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,balanced_accuracy_score,confusion_matrix
from knowledge_base import KnowledgeBase
from research import ROOT,DB,FEATURES,FEATURE_LABELS,SOURCE,PAPER,init_db,save_experiment

URL='https://raw.githubusercontent.com/nshomron/covidpred/master/data/corona_tested_individuals_ver_006.english.csv.zip'

def read_data(path):
    raw=Path(path).read_bytes()
    if zipfile.is_zipfile(io.BytesIO(raw)):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names=[n for n in z.namelist() if n.lower().endswith('.csv') and not n.startswith('__MACOSX/')]
            if len(names)!=1: raise ValueError('Ожидается один CSV в архиве.')
            df=pd.read_csv(z.open(names[0]),low_memory=False)
    else: df=pd.read_csv(io.BytesIO(raw),low_memory=False)
    df.columns=df.columns.str.strip().str.lower()
    needed=['test_date',*FEATURES,'corona_result']
    if not set(needed)<=set(df.columns): raise ValueError('Не найдены поля оригинального набора: '+str(set(needed)-set(df.columns)))
    original=len(df)
    df=df[needed].copy()
    df['test_date']=pd.to_datetime(df.test_date,errors='coerce').dt.normalize()
    for key in FEATURES: df[key]=pd.to_numeric(df[key],errors='coerce')
    df['target']=df.corona_result.astype(str).str.strip().str.lower().map({'positive':1,'negative':0})
    df=df[df[list(FEATURES)].isin([0,1]).all(axis=1)&df.target.notna()&df.test_date.notna()].drop(columns='corona_result').copy()
    df[[*FEATURES,'target']]=df[[*FEATURES,'target']].astype(int)
    return df,original,hashlib.sha256(raw).hexdigest()

def benchmark(df,original,sha,origin):
    dates=sorted(df.test_date.unique())
    if len(dates)<5: raise ValueError('Недостаточно дат для независимого хронологического разделения.')
    cutoff=dates[max(1,int(len(dates)*.8))]
    train=df[df.test_date<cutoff].copy();test=df[df.test_date>=cutoff].copy()
    if train.target.nunique()!=2 or test.target.nunique()!=2: raise ValueError('В обеих выборках требуются оба класса.')
    X=train[list(FEATURES)].to_numpy();y=train.target.to_numpy();Xt=test[list(FEATURES)].to_numpy();yt=test.target.to_numpy()
    models={'Baseline':DummyClassifier(strategy='most_frequent'),'Random Forest':RandomForestClassifier(n_estimators=100,max_depth=5,min_samples_leaf=20,random_state=42,n_jobs=2),'MLP':MLPClassifier(hidden_layer_sizes=(16,8),activation='relu',solver='adam',max_iter=100,random_state=42,early_stopping=True,validation_fraction=.15,n_iter_no_change=10)}
    scores=[];fitted={}
    for name,m in models.items():
        print('Обучение:',name,flush=True);m.fit(X,y);pred=m.predict(Xt);prob=m.predict_proba(Xt)[:,1]
        scores.append({'model':name,'accuracy':accuracy_score(yt,pred),'balanced_accuracy':balanced_accuracy_score(yt,pred),'precision':precision_score(yt,pred,zero_division=0),'recall':recall_score(yt,pred,zero_division=0),'f1':f1_score(yt,pred,zero_division=0),'roc_auc':roc_auc_score(yt,prob),'confusion':confusion_matrix(yt,pred,labels=[0,1]).tolist()})
        fitted[name]=m
    result={'status':'trained','source':SOURCE,'paper':PAPER,'file_sha256':sha,'origin':origin,'original_rows':original,'rows':len(df),'excluded':original-len(df),'train':len(train),'test':len(test),'train_positive':int(y.sum()),'test_positive':int(yt.sum()),'train_start':str(train.test_date.min().date()),'train_end':str(train.test_date.max().date()),'test_start':str(test.test_date.min().date()),'test_end':str(test.test_date.max().date()),'features':list(FEATURE_LABELS),'metrics':scores,'mlp_iterations':int(fitted['MLP'].n_iter_),'mlp_architecture':'5 → 16 → 8 → 1','limitation':'Историческая бинарная классификация результатов тестирования COVID-19. Не классифицирует ОРВИ, грипп или ангину; клиническая валидация отсутствует.'}
    counts=[]
    for split,d in [('train',train),('test',test)]:
        g=d.groupby(['test_date',*FEATURES,'target']).size()
        counts.extend((split,str(row[0].date()),*(int(v) for v in row[1:]),int(n)) for row,n in g.items())
    return result,counts,fitted

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--file',type=Path,help='Оригинальный CSV или ZIP, если скачан вручную');a=p.parse_args()
    path=a.file or ROOT/'data'/'source_covid.zip'
    if not a.file and not path.exists():
        path.parent.mkdir(exist_ok=True)
        print('Загрузка оригинального архива:',URL,flush=True)
        try:
            with urlopen(Request(URL,headers={'User-Agent':'DiagnosisAI research project'}),timeout=90) as r: raw=r.read(100_000_001)
            if len(raw)>100_000_000 or not zipfile.is_zipfile(io.BytesIO(raw)): raise ValueError('Ответ не является ожидаемым ZIP.')
            path.write_bytes(raw)
        except Exception as e: raise SystemExit(f'Не удалось скачать набор: {e}\nСкачайте архив по адресу {URL} и запустите train_research.py --file ПУТЬ_К_АРХИВУ')
    df,original,sha=read_data(path);print(f'Строк после очистки: {len(df)} из {original}',flush=True)
    result,counts,models=benchmark(df,original,sha,URL if not a.file else 'Локальный файл: '+path.name+' (происхождение проверяет пользователь)')
    init_db(KnowledgeBase());save_experiment(counts,result)
    folder=ROOT/'models';folder.mkdir(exist_ok=True)
    for name,m in models.items():joblib.dump(m,folder/(name.lower().replace(' ','_')+'.joblib'))
    (ROOT/'results'/'research_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2));print('ГОТОВО. Откройте раздел Машинное обучение.')
if __name__=='__main__':main()
