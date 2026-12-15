import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=== 1. COMPRENSIÓN DEL PROBLEMA Y CARGA DE DATOS ===")
    # Enlace de descarga directa del dataset pre-consolidado
    export_url = 'https://drive.google.com/uc?export=download&id=166hTJ6qTM23YFtQY4g3dBkUgHaJdRqEG'
    df = pd.read_csv(export_url)
    print(f"Dataset cargado exitosamente. Dimensiones originales: {df.shape}")

    print("\n=== 2. LIMPIEZA Y PREPROCESAMIENTO DE DATOS ===")
    # Eliminación de duplicados para evitar data leakage
    df_clean = df.drop_duplicates()
    print(f"Filas tras eliminar duplicados: {df_clean.shape[0]} (Se eliminaron {df.shape[0] - df_clean.shape[0]} filas)")

    # Codificación de variables categóricas (wine_type: red -> 1, white -> 0)
    df_clean['wine_type_encoded'] = df_clean['wine_type'].map({'red': 1, 'white': 0})

    # Transformación a problema de clasificación binaria (Calidad Alta >= 7 vs Baja/Media < 7)
    df_clean['quality_binary'] = (df_clean['quality'] >= 7).astype(int)
    print("Distribución de la nueva variable objetivo (quality_binary):")
    print(df_clean['quality_binary'].value_counts(normalize=True).round(3))

    # Definición de variables predictoras y objetivo
    X = df_clean.drop(columns=['wine_type', 'quality', 'quality_binary'])
    y = df_clean['quality_binary']

    # División estratificada del conjunto de datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Conjunto de entrenamiento: {X_train.shape[0]} muestras")
    print(f"Conjunto de prueba: {X_test.shape[0]} muestras")

    # Escalado de características (esencial para modelos lineales y redes neuronales)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n=== 3. ENTRENAMIENTO Y AJUSTE DE MODELOS ===")
    
    # --- Modelo 1: Regresión Logística (Modelo Lineal de Referencia) ---
    print("\nEntrenando Modelo 1: Regresión Logística...")
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train_scaled, y_train)
    
    # --- Modelo 2: Random Forest (Ensamble con Tuning de Hiperparámetros) ---
    print("Entrenando Modelo 2: Random Forest (con GridSearchCV de ejemplo)...")
    rf_param_grid = {
        'n_estimators': [100, 150],
        'max_depth': [10, 15, None],
        'min_samples_split': [2, 5]
    }
    rf_base = RandomForestClassifier(random_state=42)
    # Usamos cv=3 para una búsqueda rápida en el script
    grid_search_rf = GridSearchCV(estimator=rf_base, param_grid=rf_param_grid, cv=3, scoring='accuracy', n_jobs=-1)
    grid_search_rf.fit(X_train, y_train)
    best_rf = grid_search_rf.best_estimator_
    print(f"Mejores parámetros para Random Forest: {grid_search_rf.best_params_}")

    # --- Modelo 3: Red Neuronal (Multi-Layer Perceptron - MLP) ---
    print("Entrenando Modelo 3: Red Neuronal (MLP Classifier)...")
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', max_iter=500, random_state=42)
    mlp.fit(X_train_scaled, y_train)

    print("\n=== 4. EVALUACIÓN Y COMPARACIÓN DE MÉTRICAS ===")
    
    modelos = {
        'Regresión Logística': (lr, X_test_scaled),
        'Random Forest (Tuned)': (best_rf, X_test),
        'Red Neuronal (MLP)': (mlp, X_test_scaled)
    }

    resultados = {}

    for nombre, (modelo, X_eval) in modelos.items():
        preds = modelo.predict(X_eval)
        probs = modelo.predict_proba(X_eval)[:, 1]
        
        acc = accuracy_score(y_test, preds)
        auc_score = roc_auc_score(y_test, probs)
        
        resultados[nombre] = {
            'Accuracy': acc,
            'ROC-AUC': auc_score,
            'Reporte': classification_report(y_test, preds, output_dict=True)
        }
        
        print(f"\n--- {nombre} ---")
        print(f"Exactitud (Accuracy): {acc:.4f}")
        print(f"Área Bajo la Curva ROC (AUC): {auc_score:.4f}")
        print("Reporte de Clasificación:")
        print(classification_report(y_test, preds))

    print("\n=== Resumen Comparativo Final ===")
    for k, v in resultados.items():
        print(f"{k:25s} | Accuracy: {v['Accuracy']:.4f} | ROC-AUC: {v['ROC-AUC']:.4f} | F1-Score (Premium): {v['Reporte']['1']['f1-score']:.4f}")

if __name__ == '__main__':
    main()
