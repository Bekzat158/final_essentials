import joblib
import pandas as pd
import numpy as np
import json
from datetime import datetime

def show_available_symptoms(all_symptoms):
    """Показать список доступных симптомов"""
    print("\n=== Доступные симптомы ===")
    symptoms_sorted = sorted(all_symptoms)
    
    # Выводим в 3 колонки для удобства
    for i in range(0, len(symptoms_sorted), 3):
        row = symptoms_sorted[i:i+3]
        for j, symptom in enumerate(row):
            print(f"{i+j+1:3d}. {symptom:30s}", end="")
        print()
    
    print(f"\nВсего симптомов: {len(all_symptoms)}")

def save_diagnosis_to_file(symptoms, disease, probabilities, filename='diagnosis_history.txt'):
    """Сохранение результатов диагностики в файл"""
    with open(filename, 'a', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write(f"Дата и время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("-"*80 + "\n")
        f.write(f"Введенные симптомы: {', '.join(symptoms)}\n")
        f.write(f"Диагноз: {disease}\n")
        f.write(f"Вероятность: {probabilities[0][1]:.2%}\n")
        f.write("\nАльтернативные диагнозы:\n")
        for i, (d, p) in enumerate(probabilities[1:], 2):
            f.write(f"  {i}. {d}: {p:.2%}\n")
        f.write("="*80 + "\n\n")

def save_diagnosis_to_json(symptoms, disease, probabilities, filename='diagnosis_history.json'):
    """Сохранение результатов диагностики в JSON"""
    diagnosis_record = {
        'timestamp': datetime.now().isoformat(),
        'symptoms': symptoms,
        'primary_diagnosis': disease,
        'probability': float(probabilities[0][1]),
        'alternative_diagnoses': [
            {'disease': d, 'probability': float(p)} 
            for d, p in probabilities[1:]
        ]
    }
    
    # Читаем существующие записи или создаем новый список
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            history = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        history = []
    
    history.append(diagnosis_record)
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=4, ensure_ascii=False)

def show_menu():
    """Отображение интерактивного меню"""
    print("\n" + "="*60)
    print("🏥 СИСТЕМА ДИАГНОСТИКИ ЗАБОЛЕВАНИЙ")
    print("="*60)
    print("\nВыберите действие:")
    print("  1 - Провести диагностику")
    print("  2 - Показать список всех симптомов")
    print("  3 - Посмотреть историю диагностики")
    print("  4 - Выход")
    print("="*60)

def view_diagnosis_history():
    """Просмотр истории диагностики"""
    try:
        with open('diagnosis_history.txt', 'r', encoding='utf-8') as f:
            content = f.read()
            if content:
                print("\n" + "="*80)
                print("📋 ИСТОРИЯ ДИАГНОСТИКИ")
                print("="*80)
                print(content)
            else:
                print("\n📋 История диагностики пуста")
    except FileNotFoundError:
        print("\n📋 История диагностики не найдена. Проведите первую диагностику.")

def interactive_prediction():
    """Интерактивное предсказание заболевания"""
    try:
        # Загрузка сохраненной модели
        print("\n⏳ Загрузка модели...")
        model = joblib.load('disease_predictor_model.pkl')
        label_encoder = joblib.load('label_encoder.pkl')
        all_symptoms = joblib.load('all_symptoms.pkl')
        
        # Загрузка дополнительных данных
        descriptions = pd.read_csv('data/symptom_Description.csv')
        precautions = pd.read_csv('data/symptom_precaution.csv')
        
        print(f"✓ Модель загружена. Доступно {len(all_symptoms)} симптомов\n")
        
        while True:
            show_menu()
            
            try:
                choice = input("\nВаш выбор (1-4): ").strip()
            except KeyboardInterrupt:
                print("\n\n❌ Прервано пользователем")
                break
            
            if choice == '1':
                # Диагностика
                print("\n" + "-"*60)
                print("Введите ваши симптомы (через запятую):")
                print("Например: itching, skin_rash, high_fever")
                print("Совет: Чем больше симптомов, тем точнее диагноз")
                print("-"*60)
                
                user_input = input("\nВаши симптомы: ").strip()
                
                if not user_input:
                    print("❌ Не введено ни одного симптома!")
                    continue
                
                symptoms_list = [s.strip() for s in user_input.split(',')]
                
                # Проверка валидности симптомов
                valid_symptoms = [s for s in symptoms_list if s in all_symptoms]
                invalid_symptoms = [s for s in symptoms_list if s not in all_symptoms]
                
                if invalid_symptoms:
                    print(f"\n⚠️  Неизвестные симптомы (будут проигнорированы):")
                    for sym in invalid_symptoms:
                        print(f"   • {sym}")
                    print("\n💡 Проверьте правильность написания симптомов")
                
                if not valid_symptoms:
                    print("❌ Нет валидных симптомов для анализа!")
                    continue
                
                print(f"\n✓ Используется симптомов: {len(valid_symptoms)}")
                print(f"  Симптомы: {', '.join(valid_symptoms)}")
                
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
                print(f"📊 РЕЗУЛЬТАТ ДИАГНОСТИКИ")
                print(f"{'='*60}")
                print(f"\n🏥 Наиболее вероятное заболевание: {disease}")
                print(f"📈 Вероятность: {probabilities[top_5_idx[0]]:.2%}")
                
                # Предупреждение о низкой уверенности
                if probabilities[top_5_idx[0]] < 0.2:
                    print("\n⚠️  ВНИМАНИЕ: Низкая уверенность модели!")
                    print("   Рекомендуется указать больше симптомов для точного диагноза")
                elif probabilities[top_5_idx[0]] > 0.8:
                    print("\n✅ Высокая уверенность модели")
                
                print("\n--- 🔄 Альтернативные диагнозы ---")
                for i, (d, prob) in enumerate(zip(top_5_diseases[1:], top_5_probs[1:]), 2):
                    print(f"  {i}. {d}: {prob:.2%}")
                
                # Описание заболевания
                if disease in descriptions['Disease'].values:
                    desc = descriptions[descriptions['Disease'] == disease]['Description'].iloc[0]
                    print(f"\n--- 📖 Описание ---")
                    print(f"  {desc}")
                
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
                
                # Сохранение результатов
                save_choice = input("\n💾 Сохранить результаты? (y/n): ").lower()
                if save_choice == 'y':
                    # Формируем данные правильно
                    probs_data = [(disease, probabilities[top_5_idx[0]])] + \
                                 list(zip(top_5_diseases[1:], top_5_probs[1:]))
                    
                    save_diagnosis_to_file(valid_symptoms, disease, probs_data)
                    save_diagnosis_to_json(valid_symptoms, disease, probs_data)
                    print("✓ Результаты сохранены в diagnosis_history.txt и diagnosis_history.json")
            
            elif choice == '2':
                # Показать список симптомов
                show_available_symptoms(all_symptoms)
            
            elif choice == '3':
                # Просмотр истории
                view_diagnosis_history()
            
            elif choice == '4':
                # Выход
                print("\n👋 До свидания!")
                break
            
            else:
                print("\n❌ Неверный выбор. Попробуйте снова.")
    
    except FileNotFoundError as e:
        print(f"\n❌ Ошибка: файл не найден - {e}")
        print("💡 Сначала запустите main.py для обучения модели")
    except Exception as e:
        print(f"\n❌ Произошла ошибка: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    interactive_prediction()