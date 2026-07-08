"""
Enfoque Tradicional: TF-IDF + Regresión Logística
====================================================
Clasifica reclamos como 'urgente' o 'no_urgente' usando un vectorizador
TF-IDF clásico + un modelo de Regresión Logística.

Requisitos previos:
    python -m pip install pandas scikit-learn

Uso:
    python modelo_tfidf.py
"""

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "reclamos.csv"
RESULTS_PATH = Path(__file__).resolve().parent.parent / "comparacion" / "resultados_tradicional.json"
DETALLE_PATH = Path(__file__).resolve().parent.parent / "comparacion" / "detalle_tradicional.csv"


def cargar_datos():
    df = pd.read_csv(DATA_PATH)
    df["label"] = df["etiqueta_real"].map({"urgente": 1, "no_urgente": 0})
    return df


def entrenar_y_evaluar(df, test_size=0.3, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        df["texto"], df["label"], test_size=test_size,
        random_state=random_state, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),  # unigramas y bigramas
        max_features=500,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    modelo = LogisticRegression(max_iter=1000, class_weight="balanced")

    inicio = time.time()
    modelo.fit(X_train_vec, y_train)
    tiempo_entrenamiento = time.time() - inicio

    inicio_pred = time.time()
    y_pred = modelo.predict(X_test_vec)
    tiempo_prediccion = time.time() - inicio_pred
    tiempo_por_ejemplo = tiempo_prediccion / len(X_test) if len(X_test) else 0

    metricas = {
        "modelo": "TF-IDF + Regresion Logistica",
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": round(accuracy_score(y_test, y_pred), 3),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 3),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 3),
        "tiempo_entrenamiento_seg": round(tiempo_entrenamiento, 4),
        "tiempo_prediccion_seg_total": round(tiempo_prediccion, 4),
        "tiempo_prediccion_seg_por_ejemplo": round(tiempo_por_ejemplo, 6),
        "costo_estimado_usd": 0.0,  # local, sin costo de API
    }

    # Guardamos también los textos de test y sus predicciones para inspección manual
    detalle = pd.DataFrame({
        "texto": X_test.values,
        "etiqueta_real": y_test.values,
        "prediccion": y_pred,
    })
    # Convertimos 1/0 de vuelta a "urgente"/"no_urgente" para que sea legible,
    # igual que el detalle_llm.csv del otro enfoque
    detalle["etiqueta_real"] = detalle["etiqueta_real"].map({1: "urgente", 0: "no_urgente"})
    detalle["prediccion"] = detalle["prediccion"].map({1: "urgente", 0: "no_urgente"})
    detalle["correcto"] = detalle["etiqueta_real"] == detalle["prediccion"]

    return metricas, detalle


def main():
    df = cargar_datos()
    print(f"Dataset cargado: {len(df)} ejemplos")

    metricas, detalle = entrenar_y_evaluar(df)

    print("\n=== Métricas: TF-IDF + Regresión Logística ===")
    for k, v in metricas.items():
        print(f"  {k}: {v}")

    print("\n=== Ejemplos mal clasificados (para el informe) ===")
    errores = detalle[~detalle["correcto"]]
    if errores.empty:
        print("  Ninguno")
    else:
        for _, fila in errores.iterrows():
            print(f"  [{fila['etiqueta_real']} -> predicho {fila['prediccion']}] {fila['texto'][:80]}")

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)
    print(f"\nResultados guardados en: {RESULTS_PATH}")

    detalle.to_csv(DETALLE_PATH, index=False)
    print(f"Detalle caso por caso guardado en: {DETALLE_PATH}")


if __name__ == "__main__":
    main()