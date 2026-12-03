"""Second, research-only benchmark: class weighting and temporal validation.
No patient-facing inference; no clinical validation. Original files are preserved.
"""
import argparse
import json
from pathlib import Path
import shutil
from datetime import datetime

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve)

from train_research import read_data, URL
from knowledge_base import KnowledgeBase
from research import ROOT, DB, FEATURES, FEATURE_LABELS, SOURCE, PAPER, init_db, save_experiment


def choose_threshold(y, scores):
    # Maximize validation balanced accuracy. If tied, prefer the higher threshold.
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    valid = np.isfinite(thresholds) & (thresholds >= 0) & (thresholds <= 1)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return 0.5
    return float(thresholds[indices[np.argmax((tpr-fpr)[indices])]])


def evaluate(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return dict(accuracy=accuracy_score(y,pred),
        balanced_accuracy=balanced_accuracy_score(y,pred),
        precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0),roc_auc=roc_auc_score(y,scores),
        confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())


def benchmark(df, original, sha, origin):
    dates=sorted(df.test_date.unique())
    if len(dates)<10: raise ValueError('Необходимо минимум 10 дат.')
    # Preserve the original test dates. Reserve the last 20% of development dates.
    test_cut=dates[int(len(dates)*.8)]
    dev_dates=[d for d in dates if d<test_cut]
    val_cut=dev_dates[int(len(dev_dates)*.8)]
    splits={'train':df[df.test_date<val_cut],
            'validation':df[(df.test_date>=val_cut)&(df.test_date<test_cut)],
            'test':df[df.test_date>=test_cut]}
    for name,d in splits.items():
        if d.target.nunique()!=2: raise ValueError(f'В выборке {name} необходимы оба класса.')
    def xy(d): return d[list(FEATURES)].to_numpy(),d.target.to_numpy()
    X,y=xy(splits['train']); Xv,yv=xy(splits['validation']); Xt,yt=xy(splits['test'])
    weights=compute_sample_weight('balanced',y)
    models={'Baseline':DummyClassifier(strategy='most_frequent'),
        'Random Forest':RandomForestClassifier(n_estimators=100,max_depth=5,min_samples_leaf=20,random_state=42,n_jobs=2),
        'MLP':MLPClassifier(hidden_layer_sizes=(16,8),activation='relu',solver='adam',max_iter=100,random_state=42,early_stopping=False,n_iter_no_change=10)}
    metrics=[]; validation_metrics=[]; thresholds={}
    for name,m in models.items():
        print('Обучение:',name,flush=True)
        if name=='Baseline': m.fit(X,y)
        else: m.fit(X,y,sample_weight=weights)
        pv=m.predict_proba(Xv)[:,1]
        threshold=0.5 if name=='Baseline' else choose_threshold(yv,pv)
        thresholds[name]=threshold
        validation_metrics.append(dict(model=name,threshold=threshold,**evaluate(yv,pv,threshold)))
        metrics.append(dict(model=name,threshold=threshold,**evaluate(yt,m.predict_proba(Xt)[:,1],threshold)))
        print(f'Порог: {threshold:.6f}; validation balanced accuracy: {validation_metrics[-1]["balanced_accuracy"]:.4f}',flush=True)
    result=dict(status='trained',experiment='balanced_weights_temporal_validation',source=SOURCE,paper=PAPER,file_sha256=sha,origin=origin,original_rows=original,rows=len(df),excluded=original-len(df),features=list(FEATURE_LABELS),metrics=metrics,validation_metrics=validation_metrics,thresholds=thresholds,mlp_iterations=int(models['MLP'].n_iter_),mlp_architecture='5 → 16 → 8 → 1',limitation='Историческая бинарная классификация COVID-19; не классифицирует ОРВИ, грипп или ангину. Повторный исследовательский эксперимент: исходный тест уже изучался. Клиническая валидация отсутствует. Порог выбран только на валидации; веса рассчитаны только на обучении.')
    counts=[]
    for name,d in splits.items():
        result[name]=len(d);result[name+'_positive']=int(d.target.sum())
        result[name+'_start']=str(d.test_date.min().date());result[name+'_end']=str(d.test_date.max().date())
        for row,n in d.groupby(['test_date',*FEATURES,'target']).size().items():
            counts.append((name,str(row[0].date()),*(int(v) for v in row[1:]),int(n)))
    return result,counts,models


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file',type=Path)
    args=parser.parse_args()
    path=args.file or ROOT/'data'/'source_covid.zip'
    if not path.is_file(): raise SystemExit('Не найден исходный архив: '+str(path)+'; укажите --file ПУТЬ')
    df,original,sha=read_data(path)
    print(f'Строк после очистки: {len(df)} из {original}',flush=True)
    result,counts,models=benchmark(df,original,sha,URL if not args.file else 'Локальный файл: '+path.name)
    # Preserve the original report, database and fitted estimators before replacing the UI report.
    backup=ROOT/'results'/('before_balance_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    backup.mkdir(parents=True)
    for f in (DB,ROOT/'results'/'research_metrics.json'):
        if f.is_file(): shutil.copy2(f,backup/f.name)
    if (ROOT/'models').is_dir(): shutil.copytree(ROOT/'models',backup/'models')
    folder=ROOT/'models';folder.mkdir(exist_ok=True)
    for name,m in models.items(): joblib.dump(m,folder/(name.lower().replace(' ','_')+'_balanced.joblib'))
    (folder/'balanced_thresholds.json').write_text(json.dumps(result['thresholds'],ensure_ascii=False,indent=2),encoding='utf-8')
    init_db(KnowledgeBase());save_experiment(counts,result)
    (ROOT/'results'/'research_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False));print('Резервная копия:',backup);print('ГОТОВО. Перезапустите сайт.')

if __name__=='__main__': main()
