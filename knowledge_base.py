"""Адаптер OWL/JSON: чтение SPARQL и проверка согласованности ресурсов."""
from dataclasses import dataclass
from pathlib import Path
import json
from rdflib import Graph, Namespace, RDF, OWL
from constants import IRI, URI_NAMES, LABELS

DX = Namespace(IRI)

@dataclass(frozen=True)
class Rule:
    code: str
    title: str | None
    weight: int | None
    condition: str
    all_of: frozenset[str]
    any_of: frozenset[str]
    none_of: frozenset[str]

class KnowledgeBase:
    def __init__(self, resources=None):
        resources = Path(resources) if resources else Path(__file__).parent / 'resources'
        self.graph = Graph()
        self.graph.parse(resources / 'Онтология_диагностика_по_симптомам.owl', format='xml')
        with (resources / 'rules.json').open(encoding='utf-8') as file:
            specs = json.load(file)
        self.labels = dict(LABELS)
        self.rules = self.read_rules(specs)
        self.scoring_rules = tuple(r for r in self.rules if r.weight is not None)

    def read_rules(self, specs):
        query = '''SELECT ?rule ?code ?condition ?title ?weight WHERE {
          ?rule a dx:ПравилоДиагностики ; dx:кодПравила ?code ; dx:текстУсловия ?condition .
          OPTIONAL { ?rule dx:оцениваетЗаболевание ?disease ; dx:весПравила ?weight .
                     ?disease dx:названиеЗаболевания ?title . }
        }'''
        rows = list(self.graph.query(query, initNs={'dx': DX}))
        expected = {f'R{i}' for i in range(1,11)}
        if set(specs) != expected or {str(row.code) for row in rows} != expected or len(rows) != 10:
            raise ValueError('Ожидаются уникальные правила R1–R10 в OWL и JSON.')
        rules = []
        for row in rows:
            code = str(row.code); spec = specs[code]
            if set(spec) != {'all','any','none'} or any(not isinstance(v,list) or any(not isinstance(k,str) for k in v) for v in spec.values()):
                raise ValueError(f'{code}: неверный формат условий.')
            a,b,c = (frozenset(spec[k]) for k in ('all','any','none'))
            keys = a | b | c
            if not keys <= URI_NAMES.keys() or (a & c) or (b & c):
                raise ValueError(f'{code}: неизвестные или противоречивые признаки.')
            if {DX[URI_NAMES[k]] for k in keys} != set(self.graph.objects(row.rule, DX.используетСимптом)):
                raise ValueError(f'{code}: связи OWL не совпадают с JSON.')
            title = str(row.title) if row.title is not None else None
            weight = int(row.weight) if row.weight is not None else None
            if code in ('R9','R10'):
                if title is not None or weight is not None or keys: raise ValueError(f'{code}: служебное правило не начисляет баллы.')
            elif title not in {'ОРВИ','Грипп','Ангина','COVID-19'} or weight not in (1,2) or not keys:
                raise ValueError(f'{code}: неверная категория или вес.')
            rules.append(Rule(code,title,weight,str(row.condition),a,b,c))
        return tuple(sorted(rules,key=lambda r:int(r.code[1:])))

    def statistics(self):
        return {'classes':len(set(self.graph.subjects(RDF.type,OWL.Class))),
                'object_properties':len(set(self.graph.subjects(RDF.type,OWL.ObjectProperty))),
                'data_properties':len(set(self.graph.subjects(RDF.type,OWL.DatatypeProperty))),
                'rules':len(self.rules), 'categories':len(set(self.graph.subjects(DX.названиеЗаболевания,None))),
                'features':len(set(self.graph.subjects(RDF.type,DX.Симптом))),
                'rule_feature_links':len(list(self.graph.triples((None,DX.используетСимптом,None))))}
