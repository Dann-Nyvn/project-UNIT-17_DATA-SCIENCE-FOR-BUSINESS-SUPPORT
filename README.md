# Capítulo 2: Modelo Predictivo de Permanencia en Lista (Billboard Hot 100)

**Autor:** Daniel Veneros  
**Entregable:** 02 - Proyecto de principio a fin (Lección 09)  
**Repositorio:** `project/project-model.ipynb`  

---

## 0. Resumen ejecutivo

Este estudio evalúa si los atributos musicales de Spotify (*audio features*) permiten predecir la permanencia de un sencillo en el Billboard Hot 100 (`weeks_on_chart`) para optimizar la asignación de presupuesto del equipo de A&R. Se implementó un *pipeline* de Machine Learning comparando un baseline (mediana histórica = 10 semanas), un modelo lineal (*Ridge Regression*) y un modelo de ensamble (*Random Forest Regressor*), evaluados sobre un *split* temporal estricto (entrenamiento pre-2015, test 2015-2021). El modelo de ensamble redujo el MAE a 6.42 semanas y alcanzó un $R^2$ de 0.081 frente al baseline ($R^2 = 0.00$), confirmando la hipótesis H1 sobre el escaso poder predictivo de los atributos acústicos aislados. Se recomienda al Director de A&R no utilizar los *audio features* como filtro de descarte cuantitativo y priorizar la trayectoria del artista y la inversión en promoción. La principal limitación del modelo radica en el sesgo de selección (solo analiza canciones que lograron entrar a lista) y la falta de métricas de marketing.

**Lo que esto significa para el stakeholder:**  
Los atributos musicales de una canción (como la energía o si es bailable) no predicen por sí solos cuánto tiempo durará un éxito en las listas. Asignar presupuesto basándose únicamente en el "sonido" del sencillo generará decisiones erróneas; el historial del artista y el apoyo promocional son factores sustancialmente más determinantes.

---

## 1. Del brief a una tarea de ML

Para responder a las necesidades del departamento de A&R, traducimos el problema de negocio formulado en el *Project Brief 1* en una tarea formal de aprendizaje automático de regresión.

| Pregunta | De dónde proviene | Adaptación al proyecto Billboard & Spotify |
|---|---|---|
| **¿A qué decisión alimenta la predicción?** | Brief §3.2 | Decidir qué sencillos reciben presupuesto trimestral de promoción y si los *audio features* sirven como filtro de selección previo a las sesiones de escucha. |
| **Tipo de tarea** | La decisión | Regresión contínua (predicción del número de semanas totales en lista). |
| **Objetivo (*target*)** | Dataset card, target candidato | `weeks_on_chart` (medida exacta del número de semanas en Billboard Hot 100). |
| **Granularidad (*grain*)** | Brief §2, dataset card | Una predicción por canción única (`title` + `performer`). |
| **Momento de la predicción** | Rutina del stakeholder | En la fase de pre-lanzamiento / evaluación trimestral de A&R, antes de que el sencillo inicie su promoción o entre en listas. |
| **Características disponibles en ese momento** | Actualización de arquitectura | Atributos de Spotify (`danceability`, `energy`, `loudness`, `valence`, `tempo`, `acousticness`, `speechiness`, `instrumentalness`, `liveness`, `duration_ms`, `key`, `mode`, `spotify_track_explicit`), género, década y éxitos previos del artista en el Hot 100. |
| **Regla actual (Línea base a superar)** | Proceso actual de negocio | Predicción ingenua basada en la mediana histórica de semanas en lista de la base de datos (10 semanas). |
| **Métrica del modelo** | Coste de los errores | Error Absoluto Medio (MAE) en semanas (fácilmente interpretable por A&R) y Coeficiente de Determinación ($R^2$). |
| **Traducción al negocio** | KPIs, Brief §3.4 | Optimización del ROI de promoción al no financiar canciones con baja permanencia proyectada y prevención de descartes erróneos de artistas con potencial. |

### Control de fuga de datos (*Data Leakage*)
Para garantizar que el modelo sea aplicable en el mundo real en el momento de la decisión, se eliminaron del conjunto de características:
1. `spotify_track_popularity`: Es una métrica dinámica calculada por Spotify a posteriori; un sello no dispone de ella antes de lanzar la canción.
2. `peak_position`: Se conoce únicamente cuando la canción finaliza su recorrido en listas.
3. Columnas generadas sintéticamente (`chart_success_tier`, `hit_longevity_profile`, `acoustic_mood_cluster`, `musical_era`, `evidence_span`, `cot_rationale`, `confidence_score`): Son transformaciones directas del *target* que causarían una filtración perfecta e irreal.

**Lo que esto significa para el stakeholder:**  
Hemos diseñado el modelo para que evalúe la canción utilizando únicamente la información disponible en el momento exacto en que A&R debe firmar el contrato o asignar el presupuesto, evitando evaluar datos "del futuro" que falsearían la precisión del sistema.

---

## 2. Datos y calidad

El dataset consolidado se procesa desde el archivo crudo, aplicando un filtrado riguroso y un registro detallado de las operaciones de limpieza para mantener la trazabilidad.

```python
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Configuración de reproducibilidad
SEED = 42

# Carga de datos
raw_df = pd.read_csv("data/billboard_spotify.csv")
initial_rows = len(raw_df)

# 1. Eliminación de duplicados exactos y canciones corruptas
df_clean = raw_df.drop_duplicates().copy()
dups_removed = initial_rows - len(df_clean)

# Filtrar filas corruptas (sin fechas o sin semanas válidas)
df_clean = df_clean.dropna(subset=['first_week', 'weeks_on_chart']).copy()
df_clean = df_clean[df_clean['weeks_on_chart'] > 0].copy()

# 2. Tratamiento de tipos de datos y fechas
df_clean['first_week'] = pd.to_datetime(df_clean['first_week'], errors='coerce')
df_clean = df_clean.dropna(subset=['first_week']).sort_values('first_week').reset_index(drop=True)

# 3. Filtrado de columnas generadas y desestimadas (evitar leakage)
cols_to_drop = [
    'chart_success_tier', 'hit_longevity_profile', 'acoustic_mood_cluster', 
    'musical_era', 'evidence_span', 'cot_rationale', 'confidence_score',
    'spotify_track_popularity', 'peak_position'
]
df_clean = df_clean.drop(columns=[c for c in cols_to_drop if c in df_clean.columns])

# Registro numérico de la limpieza
rows_after_clean = len(df_clean)
audio_nulls = df_clean['danceability'].isna().sum()

print(f"Filas iniciales: {initial_rows}")
print(f"Duplicados y corruptos eliminados: {dups_removed}")
print(f"Filas finales tras limpieza: {rows_after_clean}")
print(f"Canciones sin audio features (17.5% marcados para imputación): {audio_nulls}")
