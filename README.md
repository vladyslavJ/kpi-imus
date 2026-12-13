# Імітаційна модель ділянки обробного цеху з доробкою деталей

Курсова робота з дисципліни «Імітаційне моделювання управляючих систем», тема №30.
Виконав: Жуков В. В., група ІС-33. Керівник: Цьопа Н. В.

Дискретно-подієва модель ділянки з двома верстатами, контролем якості та одноразовою доробкою відбракованих деталей.

## Файли

- `workshop_rework_simulation.py` — програма імітаційної моделі
- `КР_Жуков_ІС-33.pdf` — пояснювальна записка

## Запуск

Потрібен Python 3.10+.

```bash
pip install -r requirements.txt
python workshop_rework_simulation.py test          # верифікаційні тести
python workshop_rework_simulation.py run           # контрольний прогін
python workshop_rework_simulation.py run --runs 100  # серія прогонів
python workshop_rework_simulation.py experiments   # усі експерименти → results/results.json
```
