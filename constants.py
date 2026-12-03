"""Идентификаторы признаков учебной модели."""
IRI = 'https://example.org/diagnosis-ai#'
URI_NAMES = {'cough': 'Кашель', 'runny_nose': 'Насморк', 'sore_throat': 'БольВГорле', 'headache': 'ГоловнаяБоль', 'weakness': 'Слабость', 'chills': 'Озноб', 'muscle_pain': 'БольВМышцах', 'loss_smell': 'ПотеряОбоняния', 'fever': 'ПовышеннаяТемпература'}
LABELS = {'cough': 'Кашель', 'runny_nose': 'Насморк', 'sore_throat': 'Боль в горле', 'headache': 'Головная боль', 'weakness': 'Слабость', 'chills': 'Озноб', 'muscle_pain': 'Боль в мышцах', 'loss_smell': 'Потеря обоняния', 'fever': 'Повышенная температура'}
SYMPTOMS = tuple(k for k in LABELS if k != "fever")
FEVER = "fever"
WARNING = "Учебная демонстрация на искусственных данных. Баллы не являются вероятностями или диагнозом. Не используйте для решений о здоровье; при жалобах обратитесь к специалисту."
