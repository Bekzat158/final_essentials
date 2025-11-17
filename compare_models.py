import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
import time

def preprocess_data(dataset):
    """Преобразование данных в формат для ML"""
    all_symptoms = set()
    for col in dataset.columns[1:]:
        symptoms = dataset[col].dropna().str.strip()
        all_symptoms.update(symptoms)
    
    all_symptoms = sorted(list(all_symptoms))
    
    symptom_matrix = pd.DataFrame(0, 
                                   index=range(len(dataset)), 
                                   columns=all_symptoms)
    
    for idx, row in dataset.iterrows():
        symptoms = [row[col].strip() for col in dataset.columns[1:] 
                   if pd.notna(row[col])]
        for symptom in symptoms:
            if symptom in all_symptoms:
                symptom_matrix.loc[idx, symptom] = 1
    
    symptom_matrix['Disease'] = dataset['Disease']
    
    return symptom_matrix, all_symptoms

def compare_models():
    """Сравнение нескольких классификаторов"""
    print("=== СРАВНЕНИЕ МОДЕЛЕЙ КЛАССИФИКАЦИИ ===\n")
    
    # Загрузка и подготовка данных
    print("Загрузка данных...")
    dataset = pd.read_csv('data/dataset.csv')
    
    print("Предобработка данных...")
    symptom_matrix, all_symptoms = preprocess_data(dataset)
    
    X = symptom_matrix.drop('Disease', axis=1)
    y = symptom_matrix['Disease']
    
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"Размер обучающей выборки: {len(X_train)}")
    print(f"Размер тестовой выборки: {len(X_test)}")
    print(f"Количество классов: {len(label_encoder.classes_)}\n")
    
    # Определение моделей
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, random_state=42, max_depth=5),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB(),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42, max_iter=1000)
    }
    
    results = []
    
    print("="*80)
    for name, model in models.items():
        print(f"\n🔄 Обучение модели: {name}")
        
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        start_time = time.time()
        y_pred = model.predict(X_test)
        predict_time = time.time() - start_time
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted')
        
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'F1-Score': f1,
            'Precision': precision,
            'Recall': recall,
            'Train Time (s)': train_time,
            'Predict Time (s)': predict_time
        })
        
        print(f"   ✓ Accuracy:  {accuracy:.4f}")
        print(f"   ✓ F1-Score:  {f1:.4f}")
        print(f"   ✓ Precision: {precision:.4f}")
        print(f"   ✓ Recall:    {recall:.4f}")
        print(f"   ⏱ Train time: {train_time:.2f}s")
        print(f"   ⏱ Predict time: {predict_time:.4f}s")
    
    print("\n" + "="*80)
    
    # Создание таблицы результатов
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Accuracy', ascending=False)
    
    print("\n📊 ИТОГОВЫЕ РЕЗУЛЬТАТЫ (отсортированы по Accuracy):\n")
    print(results_df.to_string(index=False))
    
    # Сохранение результатов
    results_df.to_csv('model_comparison.csv', index=False)
    print("\n💾 Результаты сохранены в 'model_comparison.csv'")
    
    # Визуализация результатов
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Accuracy
    axes[0, 0].barh(results_df['Model'], results_df['Accuracy'], color='skyblue')
    axes[0, 0].set_xlabel('Accuracy')
    axes[0, 0].set_title('Точность моделей')
    axes[0, 0].set_xlim([0, 1])
    
    # F1-Score
    axes[0, 1].barh(results_df['Model'], results_df['F1-Score'], color='lightgreen')
    axes[0, 1].set_xlabel('F1-Score')
    axes[0, 1].set_title('F1-мера')
    axes[0, 1].set_xlim([0, 1])
    
    # Training Time
    axes[1, 0].barh(results_df['Model'], results_df['Train Time (s)'], color='salmon')
    axes[1, 0].set_xlabel('Время (секунды)')
    axes[1, 0].set_title('Время обучения')
    
    # Comparison of all metrics
    metrics_df = results_df.set_index('Model')[['Accuracy', 'F1-Score', 'Precision', 'Recall']]
    metrics_df.plot(kind='bar', ax=axes[1, 1])
    axes[1, 1].set_title('Сравнение всех метрик')
    axes[1, 1].set_ylabel('Значение')
    axes[1, 1].legend(loc='lower right')
    axes[1, 1].set_ylim([0, 1])
    plt.setp(axes[1, 1].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig('model_comparison_plots.png', dpi=300, bbox_inches='tight')
    print("💾 Графики сохранены в 'model_comparison_plots.png'")
    plt.close()
    
    # Определение лучшей модели
    best_model = results_df.iloc[0]
    print(f"\n🏆 ЛУЧШАЯ МОДЕЛЬ: {best_model['Model']}")
    print(f"   Accuracy: {best_model['Accuracy']:.4f}")
    print(f"   F1-Score: {best_model['F1-Score']:.4f}")
    
    print("\n✅ Анализ завершен!")

if __name__ == "__main__":
    compare_models()