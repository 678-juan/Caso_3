# Caso 3 — NLP: Evaluando Modelos

Comparación de dos enfoques para detectar si un reclamo de cliente es **urgente** o **no urgente**:
1. **Enfoque tradicional**: TF-IDF + Regresión Logística (scikit-learn)
2. **Enfoque LLM**: Prompt engineering con un modelo de lenguaje (próximo paso)

## Estructura del proyecto

```
caso3-nlp/
├── data/
│   └── reclamos.csv              # 39 reclamos etiquetados (urgente / no_urgente)
├── enfoque_tradicional/
│   └── modelo_tfidf.py           # TF-IDF + Regresión Logística
├── enfoque_llm/
│   └── (próximo paso)
├── comparacion/
│   └── resultados_tradicional.json  # Métricas guardadas automáticamente
└── README.md
```

## Cómo ejecutar

### Requisitos
```bash
pip install pandas scikit-learn
```

### Enfoque tradicional
```bash
cd enfoque_tradicional
python3 modelo_tfidf.py
```
Esto entrena el modelo, imprime métricas (accuracy, precision, recall, F1, tiempos),
muestra los ejemplos mal clasificados, y guarda los resultados en
`comparacion/resultados_tradicional.json`.

### Enfoque LLM (Ollama local)
Requiere instalar Ollama en tu máquina (no funciona dentro de este proyecto sin
instalación previa):

```bash
# 1. Instalar Ollama: https://ollama.com/download
# 2. Descargar un modelo (elige uno liviano si tu máquina tiene pocos recursos)
ollama pull llama3.2

# 3. Verificar que Ollama esté corriendo (normalmente arranca solo)
ollama serve

# 4. Instalar dependencias de Python
pip install requests pandas

# 5. Ejecutar el script
cd enfoque_llm
python3 prompt_llm.py
```

Esto envía cada reclamo del dataset como un prompt al modelo local, clasifica
la respuesta, mide el tiempo por ejemplo, y guarda:
- `comparacion/resultados_llm.json` (métricas resumidas)
- `comparacion/detalle_llm.csv` (predicción caso por caso, útil para el informe)

**Nota:** si tu máquina es lenta, cambia `MODELO = "llama3.2"` por un modelo más
liviano en `prompt_llm.py`, o si prefieres usar la API de OpenAI/Anthropic en vez
de Ollama, dime y te armo esa variante también.

## Resultados actuales (enfoque tradicional)

| Métrica | Valor |
|---|---|
| Accuracy | 91.7% |
| Precision | 85.7% |
| Recall | 100% |
| F1 | 92.3% |
| Tiempo entrenamiento | ~0.006 s |
| Tiempo predicción por ejemplo | ~0.000015 s |
| Costo | $0 (modelo local) |

**Hallazgo clave:** el modelo clasificó incorrectamente como "urgente" una consulta
informativa simple ("¿me pueden dar más información sobre los materiales?"), lo que
sugiere que el modelo se apoya en palabras sueltas sin entender el contexto completo
de la frase — una limitación típica de TF-IDF frente a enfoques que sí capturan
semántica y sarcasmo.

## Próximos pasos
- [ ] Implementar enfoque LLM (`enfoque_llm/`)
- [ ] Comparar ambos enfoques en `comparacion/`
- [ ] Escribir informe argumentativo (`informe.md`)
