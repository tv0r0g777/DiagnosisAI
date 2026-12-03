"""Детерминированная машина вывода для искусственных учебных сценариев."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from collections import defaultdict
from constants import SYMPTOMS, FEVER, WARNING
from knowledge_base import KnowledgeBase

@dataclass(frozen=True)
class Match:
    code: str
    weight: int
    condition: str
    names: tuple[str,...]

@dataclass(frozen=True)
class Candidate:
    title: str
    score: int
    matches: tuple[Match,...]

@dataclass(frozen=True)
class Result:
    candidates: tuple[Candidate,...]
    leaders: tuple[str,...]
    status: str
    temperature: Decimal
    facts: frozenset[str]

    def display(self):
        if not self.candidates:
            return 'R10. Данных недостаточно для предварительной учебной оценки.\n\n' + WARNING
        lines = []
        if self.status == 'R9': lines.append('R9. Несколько кандидатов имеют одинаковый максимальный балл.')
        lines += ['Кандидаты с максимальным баллом: '+', '.join(self.leaders)+'.', '', 'Условные баллы совпадения и пояснения:']
        for candidate in self.candidates:
            lines.append(f'{candidate.title} — {candidate.score}')
            for m in candidate.matches:
                lines += [f'  {m.code} (+{m.weight}). {m.condition}', '  Признаки: '+', '.join(m.names)+'.']
            lines.append('')
        return '\n'.join(lines+[WARNING])

class InferenceEngine:
    def __init__(self, knowledge=None):
        self.knowledge = knowledge if knowledge is not None else KnowledgeBase()

    @staticmethod
    def parse_temperature(value):
        try: t = Decimal(str(value).strip().replace(',','.'))
        except (InvalidOperation, ValueError): raise ValueError('Введите температуру числом, например 36,6.') from None
        if not t.is_finite(): raise ValueError('Введите конечное числовое значение температуры.')
        if not Decimal('30') <= t <= Decimal('45'): raise ValueError('Допустимый технический диапазон: от 30 до 45 °C.')
        return t

    def analyse(self, temperature, selected):
        t = self.parse_temperature(temperature)
        facts = set(selected)
        if not facts <= set(SYMPTOMS): raise ValueError('Неизвестный входной признак.')
        if t >= Decimal('37.5'): facts.add(FEVER)
        by_disease = defaultdict(list)
        for rule in self.knowledge.scoring_rules:
            alternative = rule.any_of & facts
            if rule.all_of <= facts and (not rule.any_of or alternative) and not rule.none_of & facts:
                names = tuple(self.knowledge.labels[k] for k in (*SYMPTOMS,FEVER) if k in rule.all_of or k in alternative)
                names += tuple('Нет: '+self.knowledge.labels[k] for k in SYMPTOMS if k in rule.none_of)
                by_disease[rule.title].append(Match(rule.code,rule.weight,rule.condition,names))
        candidates = tuple(sorted((Candidate(title,sum(m.weight for m in matches),tuple(matches)) for title,matches in by_disease.items()),key=lambda c:(-c.score,c.title)))
        leaders = tuple(c.title for c in candidates if c.score == candidates[0].score) if candidates else ()
        status = 'R10' if not leaders else 'R9' if len(leaders)>1 else 'OK'
        return Result(candidates,leaders,status,t,frozenset(facts))
