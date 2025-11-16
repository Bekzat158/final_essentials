import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

def analyze_dataset():
    """Анализ датасета с симптомами и заболеваниями"""
    # Загрузка данных
    dataset = pd.read_csv('data/dataset.csv')
    severity = pd.read_csv('data/Symptom-severity.csv')
    
    print("=== АНАЛИЗ ДАТАСЕТА ===\n")
    
    # Базовая статистика
    print(f"📊 Общая статистика:")
    print(f"  • Всего записей: {len(dataset)}")
    print(f"  • Уникальных заболеваний: {dataset['Disease'].nunique()}")
    print(f"  • Столбцов с симптомами: {len(dataset.columns) - 1}")
    
    # Распределение заболеваний
    disease_counts = dataset['Disease'].value_counts()
    print(f"\n📈 Распределение заболеваний:")
    print(f"  • Записей на заболевание: {disease_counts.iloc[0]}")
    print(f"  • Все заболевания имеют одинаковое количество записей: {disease_counts.nunique() == 1}")
    
    # Статистика по симптомам
    all_symptoms = []
    for col in dataset.columns[1:]:
        symptoms = dataset[col].dropna().str.strip()
        all_symptoms.extend(symptoms)
    
    symptom_counter = Counter(all_symptoms)
    print(f"\n🔬 Статистика по симптомам:")
    print(f"  • Всего уникальных симптомов: {len(set(all_symptoms))}")
    print(f"  • Среднее использование симптома: {sum(symptom_counter.values()) / len(symptom_counter):.1f} раз")
    
    print(f"\n🔝 Топ-10 самых частых симптомов:")
    for symptom, count in symptom_counter.most_common(10):
        print(f"  • {symptom}: {count} раз")
    
    # Визуализация топ-20 симптомов
    plt.figure(figsize=(12, 6))
    top_symptoms = dict(symptom_counter.most_common(20))
    plt.barh(list(top_symptoms.keys()), list(top_symptoms.values()))
    plt.xlabel('Частота появления')
    plt.title('Топ-20 самых частых симптомов')
    plt.tight_layout()
    plt.savefig('symptom_frequency.png', dpi=300, bbox_inches='tight')
    print(f"\n💾 График сохранен в 'symptom_frequency.png'")
    plt.close()
    
    # Анализ серьезности симптомов
    if not severity.empty:
        print(f"\n⚠️  Анализ серьезности симптомов:")
        print(f"  • Средний вес серьезности: {severity['weight'].mean():.2f}")
        print(f"  • Минимальный вес: {severity['weight'].min()}")
        print(f"  • Максимальный вес: {severity['weight'].max()}")
        
        print(f"\n🚨 Топ-10 самых серьезных симптомов:")
        top_severe = severity.nlargest(10, 'weight')
        for _, row in top_severe.iterrows():
            print(f"  • {row['Symptom']}: {row['weight']}")
    
    # Статистика по количеству симптомов на заболевание
    symptoms_per_disease = []
    for _, row in dataset.iterrows():
        count = sum(pd.notna(row[col]) for col in dataset.columns[1:])
        symptoms_per_disease.append(count)
    
    print(f"\n📋 Количество симптомов на заболевание:")
    print(f"  • Среднее: {sum(symptoms_per_disease) / len(symptoms_per_disease):.1f}")
    print(f"  • Минимум: {min(symptoms_per_disease)}")
    print(f"  • Максимум: {max(symptoms_per_disease)}")
    
    # Распределение количества симптомов
    plt.figure(figsize=(10, 6))
    plt.hist(symptoms_per_disease, bins=range(min(symptoms_per_disease), max(symptoms_per_disease) + 2), 
             edgecolor='black', alpha=0.7)
    plt.xlabel('Количество симптомов')
    plt.ylabel('Частота')
    plt.title('Распределение количества симптомов на запись')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('symptoms_distribution.png', dpi=300, bbox_inches='tight')
    print(f"💾 График сохранен в 'symptoms_distribution.png'")
    plt.close()
    
    print(f"\n{'='*50}")
    print("✅ Анализ завершен!")

if __name__ == "__main__":
    analyze_dataset()