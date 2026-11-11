# Project brief: ¿Qué hace que un éxito dure? Permanencia en lista para el equipo de A&R de un sello discográfico

**Autor:** Daniel Veneros  
**Entregable:** 1  

---

## 1. Dataset elegido

| Campo | Respuesta |
|---|---|
| **Nombre** | Billboard Hot 100 & Spotify Audio Features |
| **Editor y URL** | Usuario de Kaggle Luthfi Muthathohirin |
| **Licencia** | CC0: Public Domain (https://creativecommons.org/publicdomain/zero/1.0/) |
| **Fecha de descarga y versión** | Descargado el 18-10-2026. Versión / “Updated 3 days ago” |
| **Grano** | Una fila por canción (título + intérprete), añadida por el publicador a partir de más de 327.000 entradas semanales de lista. No una fila por semana de lista. |
| **Periodo cubierto** | Primera entrada en lista 1958-08-02, última salida 2021-05-29 |
| **Tamaño** | 29.503 filas x 33 columnas, unos 37 MB (un único CSV) |
| **Columnas clave** | Fechas: `first_week`, `last_week`. Dimensiones: `performer`, `spotify_genre`, `spotify_track_explicit`, `key`, `mode`, `time_signature`. Medidas: `danceability`, `energy`, `valence`, `loudness`, `tempo`, `acousticness`, `speechiness`, `instrumentalness`, `liveness`, `duración`, `peak_position`, `weeks_on_chart`. Target candidato: `weeks_on_chart` (también `peak_position`). |
| **Problemas de calidad detectados** | 24 filas duplicadas exactas y 117 `song_id` repetidos; 3 filas corruptas al final del archivo (sin posición ni semanas, por ejemplo una canción llamada “37623”); audio features ausentes en 5.169 canciones (17,5%); `spotify_genre` guardado como lista dentro de texto (2.557 vacíos `[]`, 1.600 nulos); un `tempo` igual a 0. |
| **Otras fuentes a unir** | Candidatas, con licencia y estructura aún por comprobar antes de unir: datos semanales del Billboard Hot 100 (dan una serie temporal por canción) y MusicBrainz (metadatos de artistas y lanzamientos). |

### Columnas que no usaré
Siete columnas parecen generadas y no recogidas: `chart_success_tier`, `hit_longevity_profile`, `acoustic_mood_cluster`, `musical_era`, `evidence_span`, `cot_rationale` y `confidence_score`. No hay diccionario de datos para ellas, y las dos primeras son recortes exactos de `peak_position` y `weeks_on_chart` (comprobado: cada nivel pertenece a un rango fijo); usarlas como variables filtraría el target. `musical_era` es solo el año en tres grupos. También excluyo `spotify_track_popularity` como variable: es la puntuación actual de Spotify (un sello no la conocería antes de fichar una canción).

---

## 2. Problema de negocio

### 2.1 Organización, departamento y stakeholder
* **Organización:** Un sello discográfico independiente ficticio, de tamaño medio, que contrata artistas y financia la promoción de sencillos en el mercado estadounidense.
* **Departamento:** El equipo de A&R (6 personas), que decide cada trimestre qué sencillos reciben presupuesto de promoción.
* **Stakeholder:** El director de A&R, que revisa el dashboard en la reunión mensual de A&R y puede alternar qué sencillos reciben presupuesto y si se añade un paso de selección basado en datos.

### 2.2 La decisión a apoyar
Con esto, el director de A&R decidirá si los audio features deberían formar parte de la selección de nuevos sencillos, y qué tipo de canción o artista merece el presupuesto de promoción.

* **Restricciones:** Presupuesto trimestral de promoción fijo; no hay datos de canciones que jamás entraron en lista; los datos terminan en 2021; no hay gasto de marketing ni cifras de streaming: solo datos públicos y no hay dato personal más allá de los nombres públicos de los artistas.
* **Alternativas a una solución con datos:** El criterio de A&R por sí solo, pequeñas pruebas con oyentes sobre maquetas, o seguir los lanzamientos propios del sello durante un año. Los datos solo sirven si encuentran patrones estables que el criterio no ve. Si reflejan que los audio features dicen poco, ganan alternativas, y eso es una respuesta útil para el director.
* **Estrategia y a quién más afecta:** El sello quiere pasar parte de la selección de sencillos a la evidencia estando ahora en la intuición. Afecta a artistas (canciones que serán filtradas), a marketing (reparto del presupuesto) y a finanzas (retorno del gasto en promoción).

### 2.3 Hipótesis (ordenadas por valor para la decisión)

#### H1: Los audio features por sí solos albergan poco poder predictivo sobre la permanencia en lista, incluso con un modelo no lineal.
* **Métrica:** $R^2$ y correlación de Spearman, sobre un conjunto de test separado en el tiempo, de un modelo que usa solo audio features, frente a una línea base que predice la mediana.
* **Dirección esperada:** Baja: las correlaciones lineales preliminares con `weeks_on_chart` están entre -0,17 y 0,12 (valor absoluto cercano a 0,2).
* **Cómo se prueba:** Tabla de correlaciones y diagramas de dispersión; línea base frente a modelo.
* **Si es cierta $\rightarrow$** El director no usa los audio features como filtro de selección y dedica el esfuerzo a otros criterios (trayectoria del artista, plan de promoción).
* **Si es falsa $\rightarrow$** La selección por audio se transforma en un primer filtro antes de las sesiones de escucha.

#### H3: Las canciones de artistas con éxitos previos en el Hot 100 duran más en lista que las de artistas nuevos.
* **Métrica:** Mediana de `weeks_on_chart` en relación con el número de canciones previas en lista del mismo artista (0, 1-2, 3+), calculado por orden de `first_week`.
* **Dirección esperada:** Más largo para artistas consolidados, pero no sé de qué tamaño es la diferencia una vez estabilizada la época.
* **Cómo se prueba:** Gráfico de barras reunido con la mediana por grupo y década; después, una variable.
* **Si es cierta $\rightarrow$** El presupuesto de promoción favorece a artistas con historial en lista.
* **Si es falsa $\rightarrow$** El sello puede apostar por artistas promesa sin pagar una penalización en permanencia.

#### H2: La relación entre los audio features (danceability, energy, loudness) y la permanencia cambió con el paso de las décadas.
* **Métrica:** Correlación de Spearman de cada variable con `weeks_on_chart`, por década.
* **Dirección esperada:** Más fuerte después de 2000 que en los 60s y 70s.
* **Cómo se prueba:** Mapa de calor de correlaciones por década.
* **Si es cierta $\rightarrow$** Los modelos son entrenados con décadas recientes.
* **Si es falsa $\rightarrow$** Se puede usar todo el histórico 1958-2021.

### 2.4 KPIs

| KPI | Definición y fórmula | Grano | Se compara por | Objetivo |
|---|---|---|---|---|
| **Vida media en lista** | Mediana de `weeks_on_chart` | Por año de primera entrada | Década, género, tipo de artista | Referencia: mediana histórica |
| **Cuota de Top 10** | Canciones con `peak_position` $\le$ 10 dividido por canciones en lista | Por año | Década, género | Sin objetivo (contexto) |
| **Mejora del modelo (vinculado a H1)** | $R^2$ del modelo de audio en test menos $R^2$ de la línea base | Por versión del modelo | Época | Al menos 0,05 para justificar la selección |
| **Cobertura de audio features** | Canciones con audio features dividido por todas las canciones | Por década | Década | Al menos 90% |
| **Brecha de artistas consolidados (vinculado a H3)** | Mediana de semanas de artistas consolidados menos la de artistas que debutan | Por década | Década | Sin objetivo (contexto) |

> **Compromiso entre KPIs:** Una canción puede alcanzar un pico alto y desaparecer en pocas semanas, así que la cuota de Top 10 (alcance) y la vida en lista (durabilidad) pueden dirigirse en sentidos opuestos. El dashboard muestra ambas y el director elige cuál perseguir con el presupuesto.

---

## 3. Diseño de la solución

### 3.1 Tipo de solución
Motor analítico (principal), con un dashboard de gestión que enseña su resultado.

* **Entradas:** Para cada canción candidata, sus audio features, género, marca de explícito y las canciones previas en lista del artista.
* **Lógica:** Un modelo entrenado con el histórico 1958-2021 que predice la vida esperada en lista, comparada con la mediana de canciones similares.
* **Salidas:** Una lista ordenada de candidatas con la banda de permanencia esperada y un aviso en lenguaje claro de lo débil que es la señal, más los KPIs anteriores.

### 3.2 Arquitectura general

| Capa | Qué hace en este proyecto | Herramienta | Refresco |
|---|---|---|---|
| **Fuente** | CSV de Kaggle, 29.503 | Kaggle | Ninguno previsto: Kaggle indica actualización anual, pero los datos siguen terminando en 2021 |
| **Ingesta** | Carga el CSV y registra la fecha de descarga | Python, pandas | Una vez: repetir si la fuente cambia |
| **Limpieza y calidad** | Elimina duplicados y filas corruptas, parsea el género, marca los audio features ausentes, descarta las siete columnas generadas | Pandas | Se repite con el pipeline |
| **Modelo de datos** | Tabla de hechos de canciones más dimensiones de artista, género y fecha | Parquet | Se repite con el pipeline |
| **Analítica / motor** | KPIs, correlaciones, modelo de permanencia | Pandas, scikit-learn | Al reentrenar |
| **Dashboard** | KPIs, filtros por década, género y tipo de artista, ranking de candidatas | Power BI o Plotly / Streamlit | Al cambiar los datos o el modelo |

**Refresco y responsables:** La fuente es una instantánea fija, así que no hay refresco programado; soy el responsable del pipeline y lo vuelvo a ejecutar si añado el cruce con los datos semanales del chart. Si la fuente cambia de formato, la ingesta comprueba los nombres de columna y se detiene con un error claro.

### Mayores riesgos
1. El dataset es estático y termina en 2021, así que un sello real necesitaría datos más recientes antes de usar los resultados.
2. Los datos de lista y de audio features son de Billboard y Spotify; habría que comprobar los términos originales de esas fuentes y si se pueden obtener audio features de canciones recientes.
3. El sesgo de selección y los valores ausentes no aleatorios hacen parecer al motor mejor de lo que es.

### Ética y aspectos legales
Solo usamos datos públicos de artistas. El modelo aprende de lo que ya entró en lista, así que puede llegar a favorecer géneros y perfiles de artista que ya estaban favorecidos; el director debería tratarlo como un dato más y no como un veredicto sobre un artista.

---

## Bibliografía

* MusicBrainz (s. f.) *MusicBrainz Database*. Disponible en: https://musicbrainz.readthedocs.io/en/latest/musicbrainz_database/index.html
* Muthathohirin, L. (2026) *Billboard Hot 100 & Spotify Audio Features* [Conjunto de datos]. Kaggle. Disponible en: https://www.kaggle.com/datasets/luthfimuthathohirin/billboard-hot-100-spotify-audio-features Licencia: CC0 1.0 Universal (dominio público).
* Spotify (2024) *Introducing some changes to our Web API*. Disponible en: https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api
