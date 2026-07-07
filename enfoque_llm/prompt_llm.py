"""
Enfoque LLM: Clasificación via Prompt con Ollama (modelo local)
=================================================================
Clasifica reclamos como 'urgente' o 'no_urgente' enviando un prompt
a un modelo local servido por Ollama (http://localhost:11434).

Requisitos previos (en tu máquina, NO en este sandbox):
    1. Instalar Ollama: https://ollama.com/download
    2. Descargar un modelo, por ejemplo:
         ollama pull llama3.2
       (también sirven: mistral, gemma2, qwen2.5, etc.)
    3. Asegurarte de que Ollama esté corriendo:
         ollama serve
       (normalmente se inicia solo tras instalar)
    4. Instalar la librería requests:
         pip install requests pandas

Uso:
    python prompt_llm.py
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "reclamos.csv"
RESULTS_PATH = Path(__file__).resolve().parent.parent / "comparacion" / "resultados_llm.json"
DETALLE_PATH = Path(__file__).resolve().parent.parent / "comparacion" / "detalle_llm.csv"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODELO = "llama3.2"  # cambia esto si descargaste otro modelo

PROMPT_TEMPLATE = """Eres un clasificador experto de reclamos de atención al cliente.
Tu tarea es decidir si el siguiente reclamo es URGENTE o NO_URGENTE.

Un reclamo es URGENTE si implica: riesgo de salud o seguridad, pérdida de dinero
en curso, un plazo que vence pronto, un servicio crítico caído, o una queja con
un problema grave (aunque esté escrita con sarcasmo, mala ortografía o de forma
indirecta).

Un reclamo es NO_URGENTE si es una consulta informativa, un elogio, o algo sin
consecuencias inmediatas.

Responde ÚNICAMENTE con una palabra: "urgente" o "no_urgente". Sin explicaciones,
sin puntuación adicional.

Reclamo: "{texto}"

Respuesta:"""


def cargar_datos():
    df = pd.read_csv(DATA_PATH)
    return df


def clasificar_con_ollama(texto, modelo=MODELO, timeout=30):
    prompt = PROMPT_TEMPLATE.format(texto=texto)
    payload = {
        "model": modelo,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},  # determinismo para clasificación
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    salida = data.get("response", "").strip().lower()

    # Normalizamos la respuesta del modelo a una etiqueta válida
    if "no_urgente" in salida or "no urgente" in salida:
        return "no_urgente"
    elif "urgente" in salida:
        return "urgente"
    else:
        return "indefinido"  # el modelo no respondió como se esperaba


def evaluar(df):
    resultados = []
    tiempos = []

    for _, fila in df.iterrows():
        inicio = time.time()
        try:
            pred = clasificar_con_ollama(fila["texto"])
        except requests.exceptions.ConnectionError:
            print("ERROR: no se pudo conectar a Ollama. ¿Está corriendo 'ollama serve'?")
            raise
        duracion = time.time() - inicio
        tiempos.append(duracion)
        resultados.append({
            "texto": fila["texto"],
            "etiqueta_real": fila["etiqueta_real"],
            "prediccion": pred,
            "tiempo_seg": round(duracion, 3),
        })
        print(f"  [{fila['etiqueta_real']:12s} -> {pred:12s}] ({duracion:.2f}s) {fila['texto'][:60]}")

    detalle = pd.DataFrame(resultados)
    detalle["correcto"] = detalle["etiqueta_real"] == detalle["prediccion"]
    return detalle, tiempos


def calcular_metricas(detalle, tiempos):
    # Filtramos posibles respuestas "indefinido" para las métricas de clasificación,
    # pero las reportamos como parte de la calidad del modelo
    validos = detalle[detalle["prediccion"] != "indefinido"]
    tp = ((validos["etiqueta_real"] == "urgente") & (validos["prediccion"] == "urgente")).sum()
    fp = ((validos["etiqueta_real"] == "no_urgente") & (validos["prediccion"] == "urgente")).sum()
    fn = ((validos["etiqueta_real"] == "urgente") & (validos["prediccion"] == "no_urgente")).sum()
    tn = ((validos["etiqueta_real"] == "no_urgente") & (validos["prediccion"] == "no_urgente")).sum()

    accuracy = (tp + tn) / len(validos) if len(validos) else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return {
        "modelo": f"LLM local via Ollama ({MODELO})",
        "n_test": len(detalle),
        "n_respuestas_indefinidas": int((detalle["prediccion"] == "indefinido").sum()),
        "accuracy": round(accuracy, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tiempo_prediccion_seg_por_ejemplo": round(sum(tiempos) / len(tiempos), 3) if tiempos else 0,
        "costo_estimado_usd": 0.0,  # Ollama corre local, sin costo por token
    }


def main():
    df = cargar_datos()
    print(f"Dataset cargado: {len(df)} ejemplos")
    print(f"Usando modelo local: {MODELO}\n")

    detalle, tiempos = evaluar(df)
    metricas = calcular_metricas(detalle, tiempos)

    print("\n=== Métricas: LLM local (Ollama) ===")
    for k, v in metricas.items():
        print(f"  {k}: {v}")

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)
    detalle.to_csv(DETALLE_PATH, index=False)

    print(f"\nResultados guardados en: {RESULTS_PATH}")
    print(f"Detalle guardado en: {DETALLE_PATH}")


if __name__ == "__main__":
    main()
