"""Экспорт истории обучения нейронной сети MLP."""

import json
import math
import joblib

from research import ROOT, report


def main():
    data = report()

    if data.get('experiment') != 'balanced_weights_temporal_validation':
        raise SystemExit(
            'Сначала необходимо выполнить improve_research.py.'
        )

    path = ROOT / 'models' / 'mlp_balanced.joblib'

    if not path.is_file():
        raise SystemExit(
            'Нет сохранённой модели: ' + str(path)
        )

    # Загружаем только модель,
    # самостоятельно обученную на локальном компьютере.
    model = joblib.load(path)

    loss = [float(v) for v in model.loss_curve_]

    if (
        len(loss) != data['mlp_iterations']
        or not all(math.isfinite(v) for v in loss)
    ):
        raise SystemExit(
            'История модели не соответствует отчёту.'
        )

    dest = ROOT / 'results' / 'mlp_loss_curve.json'

    result = {
        'file_sha256': data['file_sha256'],
        'experiment': data['experiment'],
        'loss': loss
    }

    dest.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding='utf-8'
    )

    print('=' * 60)
    print('DiagnosisAI — история обучения MLP')
    print('=' * 60)

    print('Сохранено итераций:', len(loss))
    print('Файл:', dest)

    print('ГОТОВО!')


if __name__ == '__main__':
    main()