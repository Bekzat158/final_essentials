import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Загрузка данных
def load_data():
    """Загрузка всех датасетов"""
    dataset = pd.read_csv('data/dataset.csv')
    descriptions = pd.read_csv('data/symptom_Description.csv')
    precautions = pd.read_csv('data/symptom_precaution.csv')
    severity = pd.read_csv('data/Symptom-severity.csv')
    
    return dataset, descriptions, precautions, severity

# Предобработка данных
def preprocess_data(dataset):
    """Преобразование данных в формат для ML"""
    # Получаем список всех уникальных симптомов
    all_symptoms = set()
    for col in dataset.columns[1:]:
        symptoms = dataset[col].dropna().str.strip()
        all_symptoms.update(symptoms)
    
    all_symptoms = sorted(list(all_symptoms))
    
    # Создаем бинарную матрицу симптомов
    symptom_matrix = pd.DataFrame(0, 
                                   index=range(len(dataset)), 
                                   columns=all_symptoms)
    
    # Заполняем матрицу
    for idx, row in dataset.iterrows():
        symptoms = [row[col].strip() for col in dataset.columns[1:] 
                   if pd.notna(row[col])]
        for symptom in symptoms:
            if symptom in all_symptoms:
                symptom_matrix.loc[idx, symptom] = 1
    
    # Добавляем целевую переменную
    symptom_matrix['Disease'] = dataset['Disease']
    
    return symptom_matrix, all_symptoms

# Обучение модели
def train_model(X_train, X_test, y_train, y_test):
    """Обучение Random Forest классификатора"""
    model = RandomForestClassifier(n_estimators=100, 
                                   random_state=42, 
                                   max_depth=10)
    model.fit(X_train, y_train)
    
    # Предсказания
    y_pred = model.predict(X_test)
    
    # Метрики
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    return model, y_pred

# Визуализация результатов
def visualize_results(y_test, y_pred, model, feature_names):
    """Визуализация метрик и важности признаков"""
    # Confusion matrix
    plt.figure(figsize=(12, 8))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm[:20, :20], annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix (первые 20 классов)')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    # Feature importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[-20:]  # топ-20 признаков
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title('Топ-20 важных симптомов')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()

# Функция предсказания по симптомам
def predict_disease(symptoms_list, model, all_symptoms, label_encoder):
    """Предсказание заболевания по списку симптомов"""
    # Создаем вектор симптомов
    symptom_vector = pd.DataFrame(
        np.zeros((1, len(all_symptoms))),
        columns=all_symptoms
    )
    
    for symptom in symptoms_list:
        if symptom in all_symptoms:
            symptom_vector[symptom] = 1
    
    # Предсказание
    prediction = model.predict(symptom_vector)
    disease = label_encoder.inverse_transform(prediction)[0]
    
    # Вероятности
    probabilities = model.predict_proba(symptom_vector)[0]
    top_5_idx = np.argsort(probabilities)[-5:][::-1]
    top_5_diseases = label_encoder.inverse_transform(top_5_idx)
    top_5_probs = probabilities[top_5_idx]
    
    return disease, list(zip(top_5_diseases, top_5_probs))

# Основная функция
def main():
    print("Загрузка данных...")
    dataset, descriptions, precautions, severity = load_data()
    
    print(f"Количество записей: {len(dataset)}")
    print(f"Количество уникальных заболеваний: {dataset['Disease'].nunique()}")
    
    print("\nПредобработка данных...")
    symptom_matrix, all_symptoms = preprocess_data(dataset)
    
    print(f"Количество уникальных симптомов: {len(all_symptoms)}")
    
    # Разделение на признаки и целевую переменную
    X = symptom_matrix.drop('Disease', axis=1)
    y = symptom_matrix['Disease']
    
    # Кодирование целевой переменной
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Разделение на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"\nРазмер обучающей выборки: {len(X_train)}")
    print(f"Размер тестовой выборки: {len(X_test)}")
    
    print("\nОбучение модели...")
    model, y_pred = train_model(X_train, X_test, y_train, y_test)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                                target_names=label_encoder.classes_,
                                zero_division=0))
    
    print("\nВизуализация результатов...")
    visualize_results(y_test, y_pred, model, all_symptoms)
    
    # Сохранение модели
    print("\nСохранение модели...")
    joblib.dump(model, 'disease_predictor_model.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    joblib.dump(all_symptoms, 'all_symptoms.pkl')
    
    print("\n=== Пример предсказания ===")
    test_symptoms = ['itching', 'skin_rash', 'nodal_skin_eruptions']
    disease, top_5 = predict_disease(test_symptoms, model, all_symptoms, label_encoder)
    
    print(f"\nСимптомы: {test_symptoms}")
    print(f"Предсказанное заболевание: {disease}")
    print("\nТоп-5 вероятных заболеваний:")
    for d, prob in top_5:
        print(f"  {d}: {prob:.4f}")
        
    # Показываем меры предосторожности
    if disease in precautions['Disease'].values:
        prec = precautions[precautions['Disease'] == disease].iloc[0]
        print(f"\nРекомендации для {disease}:")
        for i in range(1, 5):
            if pd.notna(prec[f'Precaution_{i}']):
                print(f"  {i}. {prec[f'Precaution_{i}']}")

if __name__ == "__main__":
    main()