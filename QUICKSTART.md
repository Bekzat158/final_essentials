# Быстрый старт

## Если у вас НЕТ uv

```bash
# 1. Создать окружение
python3 -m venv .venv

# 2. Активировать (выберите вашу систему)
source .venv/bin/activate          # Linux/Mac
.venv\Scripts\activate.bat         # Windows CMD
.venv\Scripts\Activate.ps1         # Windows PowerShell

# 3. Установить пакеты
pip install -r requirements.txt

# 4. Обучить модель
python main.py

# 5. Использовать
python interactive_predictor.py
```

## Если у вас ЕСТЬ uv

```bash
# 1. Установить зависимости
uv sync

# 2. Обучить модель
uv run python main.py

# 3. Использовать
uv run python interactive_predictor.py
```

Подробности в README.md