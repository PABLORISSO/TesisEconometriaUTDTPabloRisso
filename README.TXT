PASS-THROUGH CAMBIARIO EN ARGENTINA (SVAR)

DESCRIPCIÓN DEL PROYECTO
Este repositorio contiene la implementación empírica de la tesis sobre pass-through cambiario en Argentina, analizando la transmisión del tipo de cambio hacia precios y actividad económica mediante un enfoque SVAR (Structural Vector Autoregression) con datos mensuales.

El objetivo principal es estimar:
- La magnitud del pass-through del tipo de cambio real efectivo (REER) sobre precios (IPC)
- Su impacto sobre la actividad económica (EMAE)
- Las diferencias en la dinámica del pass-through según regímenes de inflación


METODOLOGÍA
Se utiliza un enfoque econométrico basado en:

- Modelos VAR/SVAR
- Funciones de impulso-respuesta (IRFs)
- Descomposición de varianza (FEVD)
- Comparación por regímenes de inflación

Variables principales:
- REER: Tipo de cambio real efectivo
- IPC: Índice de precios al consumidor
- EMAE: Estimador mensual de actividad económica

Período de análisis:
2017M01 – 2025M12


ESTRUCTURA DEL PROYECTO

project/

├── data/               # Datos de entrada procesados
├── outputs/            # Resultados (IRFs, FEVD, gráficos, tablas)
├── scripts/            # Scripts principales del pipeline

├── README.txt
├── requirements.txt


PIPELINE DE EJECUCIÓN

1. Ingesta y transformación de datos
Archivo: 01_ingesta_y_transformacion.py

- Limpieza y unificación de series macroeconómicas
- Alineación temporal mensual
- Construcción del dataset final

Output:
Base lista para estimación


2. Estimación del VAR base
Archivo: 02_var_basico.py

- Selección de rezagos (AIC, BIC, HQIC)
- Estimación del modelo VAR
- Generación de:
  - IRFs
  - FEVD
  - Diagnósticos

- Exportación de gráficos:
  - IRFs principales
  - Respuestas acumuladas
  - Raíces del VAR (estabilidad)
  - ACF de residuos

Output:
Resultados base del modelo


3. Análisis por regímenes de inflación
Archivo: 04_regimen_inflacion.py

- División de la muestra en:
  - Régimen de inflación baja
  - Régimen de inflación alta

- Criterio:
  - Umbral basado en inflación (mediana como baseline)
  - Robustez con percentiles alternativos (60/70)

- Estimación del VAR para cada régimen

Output:
IRFs y FEVD comparativos


4. Resumen de resultados
Archivo: 07_resumen_magnitudes.py

- Extracción de métricas clave:
  - Impacto inicial
  - Magnitud máxima
  - Persistencia
  - Tiempo al pico

- Comparación entre regímenes

Output:
Tablas listas para tesis


RESULTADOS GENERADOS

El repositorio produce:

- Funciones de impulso-respuesta (IRFs)
- Descomposición de varianza (FEVD)
- Gráficos de estabilidad del VAR
- Tablas de magnitudes del pass-through
- Outputs listos para inserción en la tesis


CÓMO EJECUTAR EL PROYECTO

1. Clonar el repositorio
git clone <repo_url>
cd project

2. Instalar dependencias
pip install -r requirements.txt

3. Ejecutar pipeline
python scripts/01_ingesta_y_transformacion.py
python scripts/02_var_basico.py
python scripts/04_regimen_inflacion.py
python scripts/07_resumen_magnitudes.py


DEPENDENCIAS PRINCIPALES

- pandas
- numpy
- statsmodels
- matplotlib
- scipy

(Ver requirements.txt para detalle completo)


CONTRIBUCIÓN DEL TRABAJO

Este proyecto aporta:

- Estimación empírica del pass-through en Argentina reciente
- Evidencia sobre asimetrías según régimen inflacionario
- Cuantificación de:
  - Magnitud
  - Persistencia
  - Impacto sobre actividad

- Pipeline reproducible para análisis macroeconómico


NOTAS

- El proyecto está diseñado para ser reproducible
- Todos los resultados pueden regenerarse ejecutando los scripts en orden
- Los outputs están preparados para uso directo en la tesis


AUTOR

Tesis de economía aplicada
Análisis econométrico del pass-through cambiario en Argentina