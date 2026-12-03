"""Research-only COVID-19 benchmark and local SQLite catalogue."""
from pathlib import Path
import sqlite3, json
from contextlib import closing
from datetime import datetime, timezone
from constants import LABELS

ROOT=Path(__file__).resolve().parent
DB=ROOT/'data'/'diagnosis.sqlite3'
SOURCE='https://github.com/nshomron/covidpred'
PAPER='https://doi.org/10.1038/s41746-020-00372-6'
FEATURES=('cough','fever','sore_throat','shortness_of_breath','head_ache')
FEATURE_LABELS=('Кашель','Лихорадка (бинарная)','Боль в горле','Одышка','Головная боль')
CATEGORIES=('ОРВИ','Грипп','Ангина','COVID-19')
CATALOGUE={
 'ОРВИ': ('Обобщённая категория острых респираторных вирусных инфекций; в проекте условная группа простудных синдромов. Пересекается с другими категориями.', 'https://www.cdc.gov/flu/about/coldflu.html'),
 'Грипп': ('Респираторная инфекция, вызванная вирусами гриппа.', 'https://www.cdc.gov/flu/signs-symptoms/index.html'),
 'Ангина': ('В учебной модели — острый тонзиллит: воспаление миндалин, возможное при вирусной или бактериальной инфекции.', 'https://www.nhs.uk/conditions/tonsillitis/'),
 'COVID-19': ('Инфекция, вызванная SARS-CoV-2. По одним симптомам её нельзя надёжно отличить от гриппа.', 'https://www.cdc.gov/flu/about/flu-vs-covid19.html'),
}

def connect(path=DB):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(path,timeout=20);conn.row_factory=sqlite3.Row
    conn.execute('PRAGMA foreign_keys=ON')
    return conn

def init_db(knowledge, path=DB):
    with closing(connect(path)) as c,c:
        c.executescript('''
        CREATE TABLE IF NOT EXISTS diseases(id INTEGER PRIMARY KEY,name TEXT UNIQUE NOT NULL, scope TEXT NOT NULL, description TEXT NOT NULL, source TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS symptoms(id TEXT PRIMARY KEY,label TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS rules(code TEXT PRIMARY KEY,disease_id INTEGER REFERENCES diseases(id),weight INTEGER,condition TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS rule_symptoms(rule_code TEXT REFERENCES rules(code),symptom_id TEXT REFERENCES symptoms(id),relation TEXT,PRIMARY KEY(rule_code,symptom_id,relation));
        CREATE TABLE IF NOT EXISTS research_counts(split TEXT NOT NULL,test_date TEXT NOT NULL,cough INTEGER NOT NULL,fever INTEGER NOT NULL,sore_throat INTEGER NOT NULL,shortness_of_breath INTEGER NOT NULL,head_ache INTEGER NOT NULL,target INTEGER NOT NULL,n INTEGER NOT NULL CHECK(n>0));
        CREATE TABLE IF NOT EXISTS experiments(id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, report TEXT NOT NULL);
        ''')
        c.executemany('INSERT OR IGNORE INTO diseases(name,scope,description,source) VALUES (?,?,?,?)',[(n,'Учебная категория онтологии, не клиническая классификация',*CATALOGUE[n]) for n in CATEGORIES])
        c.executemany('INSERT OR REPLACE INTO symptoms VALUES (?,?)',list(LABELS.items()))
        c.execute('DELETE FROM rule_symptoms');c.execute('DELETE FROM rules')
        for r in knowledge.rules:
            did=c.execute('SELECT id FROM diseases WHERE name=?',(r.title,)).fetchone() if r.title else None
            c.execute('INSERT INTO rules VALUES (?,?,?,?)',(r.code,did[0] if did else None,r.weight,r.condition))
            c.executemany('INSERT INTO rule_symptoms VALUES (?,?,?)',[(r.code,s,rel) for rel,items in [('AND',r.all_of),('OR',r.any_of),('NOT',r.none_of)] for s in sorted(items)])

def catalogue(path=DB):
    with closing(connect(path)) as c:
        diseases=[dict(r) for r in c.execute('SELECT d.name,d.scope,d.description,d.source,COUNT(r.code) AS rule_count FROM diseases d LEFT JOIN rules r ON d.id=r.disease_id GROUP BY d.id ORDER BY d.id')]
        counts={t:c.execute('SELECT COUNT(*) FROM '+t).fetchone()[0] for t in ('diseases','symptoms','rules','rule_symptoms','research_counts','experiments')}
        records=c.execute('SELECT COALESCE(SUM(n),0) FROM research_counts').fetchone()[0]
        rows=[dict(r) for r in c.execute('SELECT * FROM research_counts ORDER BY test_date,split,target LIMIT 40')]
        return {'diseases':diseases,'counts':counts,'records':records,'preview':rows,'source':SOURCE,'paper':PAPER}

def report(path=DB):
    with closing(connect(path)) as c:
        rows = c.execute(
            'SELECT report FROM experiments ORDER BY id DESC'
        ).fetchall()

        if not rows:
            return {
                'status': 'not_trained',
                'source': SOURCE,
                'paper': PAPER,
                'features': list(FEATURE_LABELS)
            }

        data = json.loads(rows[0][0])

        for row in rows[1:]:
            previous = json.loads(row[0])

            if (
                data.get('experiment')
                == 'balanced_weights_temporal_validation'
                and not previous.get('experiment')
                and previous.get('file_sha256')
                == data.get('file_sha256')
                and previous.get('test_start')
                == data.get('test_start')
                and previous.get('test_end')
                == data.get('test_end')
                and previous.get('test')
                == data.get('test')
            ):
                data['before_balance_metrics'] = previous.get(
                    'metrics', []
                )
                break

        curve = ROOT / 'results' / 'mlp_loss_curve.json'

        if Path(path) == DB and curve.is_file():
            try:
                record = json.loads(
                    curve.read_text(encoding='utf-8')
                )

                if (
                    record.get('file_sha256')
                    == data.get('file_sha256')
                    and record.get('experiment')
                    == data.get('experiment')
                    and len(record.get('loss', []))
                    == data.get('mlp_iterations')
                ):
                    data['mlp_loss_curve'] = record['loss']

            except (OSError, ValueError, TypeError):
                pass

        return data
def save_experiment(counts, result, path=DB):
    with closing(connect(path)) as c,c:
        c.execute('DELETE FROM research_counts')
        c.executemany('INSERT INTO research_counts VALUES (?,?,?,?,?,?,?,?,?)',counts)
        c.execute('INSERT INTO experiments(created_at,report) VALUES (?,?)',(datetime.now(timezone.utc).isoformat(),json.dumps(result,ensure_ascii=False,allow_nan=False)))
