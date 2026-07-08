Caso 3 — NLP: Evaluando Modelos

Spark Next Talent Lab — Assessment Center

Proyecto que compara dos enfoques distintos para detectar si un reclamo de
cliente es urgente o no urgente, con evidencia cuantitativa (accuracy,
precision, recall, F1, tiempo y costo) para recomendar cuál usar en producción.

Contexto del problema

La empresa recibe miles de correos y reclamos escritos de clientes, y necesita
automatizar la detección de urgencia para priorizar la atención. Las
herramientas tradicionales basadas en reglas fallan frente a sarcasmo, mala
ortografía y lenguaje informal, por lo que se evaluaron dos enfoques distintos
antes de recomendar una solución.

Estructura del proyecto

Caso_3/
├── data/
│   └── reclamos.csv                 # 39 reclamos etiquetados (urgente / no_urgente)
├── enfoque_tradicional/
│   └── modelo_tfidf.py              # TF-IDF + Regresión Logística (scikit-learn)
├── enfoque_llm/
│   └── prompt_llm.py                # Prompt engineering con Ollama (Llama 3.2)
├── comparacion/
│   ├── resultados_tradicional.json  # Métricas del enfoque tradicional
│   ├── resultados_llm.json          # Métricas del enfoque LLM
│   └── detalle_llm.csv              # Predicción caso por caso del LLM
└── README.md


El informe argumentativo final (Informe_Caso3_NLP.docx) se entrega como
documento adjunto por separado, junto con este código.



Tarea definida y dataset

Tarea específica: clasificar un reclamo de cliente como urgente o
no_urgente, considerando riesgo de salud/seguridad, pérdida económica en
curso, plazos próximos a vencer, o caídas de servicios críticos.

Se construyó un dataset sintético de 39 reclamos etiquetados manualmente
(no se usaron datos reales de ninguna empresa), balanceado entre ambas clases,
e incluyendo intencionalmente casos difíciles: sarcasmo ("excelente servicio"
usado irónicamente), mala ortografía, y consultas informativas sin urgencia
real. Este diseño permite observar diferencias reales entre enfoques, no solo
en casos triviales.