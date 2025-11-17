# 🏥 Система Диагностики Заболеваний на основе Симптомов

Проект по машинному обучению для предсказания заболеваний на основе введенных симптомов. Использует Random Forest и другие алгоритмы классификации для анализа 131 симптома и 41 заболевания.

## 📋 Описание проекта

Этот проект реализует систему диагностики заболеваний, которая:
- 🔬 Анализирует введенные пользователем симптомы
- 🎯 Предсказывает наиболее вероятное заболевание
- 📊 Сравнивает различные модели машинного обучения
- 💾 Сохраняет историю диагностики
- 📈 Визуализирует результаты и важность признаков

### 🎓 Выполнено для курса
**Курс:** Programming for AI (AAI-2501)  
**Студент:** Bekzat Sundetkhan, Almas Dossymbekov  
**Задание:** Disease Prediction from Symptoms

## 🗂️ Структура проекта

```
final/
├── data/                           # Датасеты
│   ├── dataset.csv                 # Основной датасет (болезни и симптомы)
│   ├── symptom_Description.csv     # Описания заболеваний
│   ├── symptom_precaution.csv      # Рекомендации по лечению
│   └── Symptom-severity.csv        # Веса серьезности симптомов
├── main.py                         # Обучение модели
├── interactive_predictor.py        # Интерактивная диагностика
├── compare_models.py               # Сравнение моделей ML
├── dataset_analysis.py             # Анализ датасета
├── requirements.txt                # Зависимости Python
├── pyproject.toml                  # Конфигурация проекта (uv)
├── README.md                       # Этот файл
└── QUICKSTART.md                   # Краткое руководство
```

## 🚀 Быстрый старт

### Установка зависимостей

**Вариант 1: С использованием uv (рекомендуется)**
```bash
# Установка uv (если еще не установлен)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Установка зависимостей
uv sync
```

**Вариант 2: С использованием pip**
```bash
# Создание виртуального окружения
python3 -m venv .venv

# Активация окружения
source .venv/bin/activate          # Linux/Mac
# или
.venv\Scripts\activate             # Windows

# Установка зависимостей
pip install -r requirements.txt
```

### Запуск проекта

#### 1️⃣ Обучение модели
```bash
# С uv
uv run python main.py

# Или с обычным Python
python main.py
```

**Что происходит:**
- Загружаются датасеты из папки `data/`
- Создается бинарная матрица симптомов (feature engineering)
- Обучается Random Forest классификатор
- Сохраняются модель и энкодеры (`.pkl` файлы)
- Создаются визуализации:
  - `confusion_matrix.png` - матрица ошибок
  - `feature_importance.png` - важность признаков

#### 2️⃣ Интерактивная диагностика
```bash
# С uv
uv run python interactive_predictor.py

# Или с обычным Python
python interactive_predictor.py
```

**Возможности:**
- 🏥 Провести диагностику по симптомам
- 📋 Посмотреть список всех симптомов
- 📜 Просмотреть историю диагностики
- 💾 Сохранить результаты в `.txt` и `.json`

#### 3️⃣ Сравнение моделей
```bash
# С uv
uv run python compare_models.py

# Или с обычным Python
python compare_models.py
```

**Сравниваемые модели:**
- 🌲 Random Forest
- 🚀 Gradient Boosting
- 🌳 Decision Tree
- 📍 K-Nearest Neighbors (KNN)
- 📊 Naive Bayes
- 🎯 Support Vector Machine (SVM)

**Результаты:**
- `model_comparison.csv` - таблица с метриками
- `model_comparison_plots.png` - визуализация сравнения

#### 4️⃣ Анализ датасета
```bash
# С uv
uv run python dataset_analysis.py

# Или с обычным Python
python dataset_analysis.py
```

**Создаваемые визуализации:**
- `symptom_frequency.png` - частота симптомов
- `symptoms_distribution.png` - распределение количества симптомов

## 📊 Данные

### Датасет симптомов и заболеваний
- **Источник:** [Kaggle - Disease Symptom Description Dataset](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset)
- **Записей:** 4,920
- **Заболеваний:** 41
- **Симптомов:** 131

### Примеры заболеваний
- Fungal infection
- Allergy
- GERD
- Chronic cholestasis
- Drug Reaction
- Diabetes
- Hypertension
- и другие...

### Примеры симптомов
```
itching, skin_rash, nodal_skin_eruptions, high_fever,
headache, stomach_pain, vomiting, fatigue, weight_loss,
restlessness, lethargy, irregular_sugar_level, ...
```

## 🛠️ Технологии

### Основные библиотеки
- **scikit-learn** - машинное обучение
- **pandas** - обработка данных
- **numpy** - численные вычисления
- **matplotlib** - визуализация
- **seaborn** - статистическая визуализация
- **joblib** - сохранение моделей

### Алгоритмы ML
- Random Forest Classifier (основная модель)
- Gradient Boosting
- Decision Tree
- K-Nearest Neighbors
- Naive Bayes
- Support Vector Machine

## 📈 Метрики качества

Модели оцениваются по следующим метрикам:
- **Accuracy** - точность классификации
- **F1-Score** - гармоническое среднее precision и recall
- **Precision** - доля правильных положительных предсказаний
- **Recall** - доля найденных положительных случаев

### Типичные результаты Random Forest
```
Accuracy:  ~100%
F1-Score:  ~100%
Precision: ~100%
Recall:    ~100%
```

## 💡 Примеры использования

### Пример 1: Диагностика через интерактивный интерфейс
```bash
uv run python interactive_predictor.py
```

Введите симптомы:
```
itching, skin_rash, nodal_skin_eruptions
```

Результат:
```
