import joblib
import pandas as pd
import numpy as np

def show_available_symptoms(all_symptoms):
    """Показать список доступных симптомов"""
    print("\n=== Доступные симптомы ===")
    for i, symptom in enumerate(sorted(all_symptoms), 1):
        print(f"{i:3d}. {symptom}")
    print(f"\nВсего симптомов: {len(all_symptoms)}")

def interactive_prediction():
    """Интерактивное предсказание заболевания"""
    # Загрузка сохраненной модели
    model = joblib.load('disease_predictor_model.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
    all_symptoms = joblib.load('all_symptoms.pkl')
    
    # Загрузка дополнительных данных
    descriptions = pd.read_csv('data/symptom_Description.csv')
    precautions = pd.read_csv('data/symptom_precaution.csv')
    
    print("=== Система диагностики заболеваний ===\n")
    print(f"Доступно {len(all_symptoms)} симптомов")
    
    # Спрашиваем, хочет ли пользователь увидеть список симптомов
    show_list = input("\nПоказать список всех симптомов? (y/n): ").lower()
    if show_list == 'y':
        show_available_symptoms(all_symptoms)
    
    print("\nВведите ваши симптомы (через запятую):")
    print("Например: itching, skin_rash, high_fever")
    print("Совет: Чем больше симптомов вы укажете, тем точнее будет диагноз")
    
    user_input = input("\nВаши симптомы: ")
    symptoms_list = [s.strip() for s in user_input.split(',')]
    
    # Проверка валидности симптомов
    valid_symptoms = [s for s in symptoms_list if s in all_symptoms]
    invalid_symptoms = [s for s in symptoms_list if s not in all_symptoms]
    
    if invalid_symptoms:
        print(f"\n⚠️  Неизвестные симптомы (будут проигнорированы): {invalid_symptoms}")
        print("Проверьте правильность написания симптомов")
    
    if not valid_symptoms:
        print("❌ Нет валидных симптомов для анализа!")
        return
    
    print(f"\n✓ Используется симптомов: {len(valid_symptoms)}")
    
    # Предсказание
    symptom_vector = pd.DataFrame(
        np.zeros((1, len(all_symptoms))),
        columns=all_symptoms
    )
    
    for symptom in valid_symptoms:
        symptom_vector[symptom] = 1
    
    prediction = model.predict(symptom_vector)
    probabilities = model.predict_proba(symptom_vector)[0]
    
    disease = label_encoder.inverse_transform(prediction)[0]
    top_5_idx = np.argsort(probabilities)[-5:][::-1]
    top_5_diseases = label_encoder.inverse_transform(top_5_idx)
    top_5_probs = probabilities[top_5_idx]
    
    print(f"\n{'='*60}")
    print(f"РЕЗУЛЬТАТ ДИАГНОСТИКИ")
    print(f"{'='*60}")
    print(f"\n🏥 Наиболее вероятное заболевание: {disease}")
    print(f"📊 Вероятность: {probabilities[top_5_idx[0]]:.2%}")
    
    # Предупреждение о низкой уверенности
    if probabilities[top_5_idx[0]] < 0.2:
        print("\n⚠️  ВНИМАНИЕ: Низкая уверенность модели!")
        print("   Рекомендуется указать больше симптомов для точного диагноза")
    
    print("\n--- Альтернативные диагнозы ---")
    for d, prob in zip(top_5_diseases[1:], top_5_probs[1:]):
        print(f"  • {d}: {prob:.2%}")
    
    # Описание заболевания
    if disease in descriptions['Disease'].values:
        desc = descriptions[descriptions['Disease'] == disease]['Description'].iloc[0]
        print(f"\n--- 📖 Описание ---")
        print(desc)
    
    # Меры предосторожности
    if disease in precautions['Disease'].values:
        prec = precautions[precautions['Disease'] == disease].iloc[0]
        print(f"\n--- 💊 Рекомендации ---")
        for i in range(1, 5):
            if pd.notna(prec[f'Precaution_{i}']):
                print(f"  {i}. {prec[f'Precaution_{i}']}")
    
    print(f"\n{'='*60}")
    print("⚠️  ВНИМАНИЕ: Это не медицинский диагноз!")
    print("   Обратитесь к врачу для профессиональной консультации.")
    print(f"{'='*60}")

if __name__ == "__main__":
    interactive_prediction()