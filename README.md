# Імітаційна модель ділянки обробного цеху з доробкою деталей

Курсова робота з дисципліни «Імітаційне моделювання управляючих систем», тема №30.
Виконав: Жуков В. В., група ІС-33. Керівник: Цьопа Н. В.

Дискретно-подієва модель ділянки з двома верстатами, контролем якості та одноразовою доробкою відбракованих деталей.

## Файли

- `workshop_rework_simulation.py` — програма імітаційної моделі

## Запуск

Потрібен Python 3.10+.

```bash
sudo apt install python3-venv      # лише якщо venv ще не встановлено (Ubuntu/Debian)
python3 -m venv .venv              # створити середовище (один раз)
source .venv/bin/activate          # активувати (у кожному новому терміналі; Windows: .venv\Scripts\activate)
pip install -r requirements.txt    # встановити numpy і scipy
```

Після активації команда `python` вказує на Python із `.venv`:

```bash
python workshop_rework_simulation.py test          # верифікаційні тести
python workshop_rework_simulation.py run           # контрольний прогін
python workshop_rework_simulation.py run --runs 100  # серія прогонів
python workshop_rework_simulation.py experiments   # усі експерименти → results/results.json
```
