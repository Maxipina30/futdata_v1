# Variables y modelos para el ranking de valor de mercado

La primera corrida usó la liga de procedencia de las estadísticas. La corrida corregida usa la afiliación a la fecha de predicción. Véase [Auditoría de clubes y detección de subidas](auditoria-afiliacion.md).

El objetivo es ordenar jugadores por probabilidad de que su valoración publicada en Transfermarkt suba al menos 25 % en los seis meses siguientes. Cada observación corresponde a un jugador y una fecha de corte. Un jugador puede aparecer en varios cortes si tiene datos elegibles para cada uno.

## Datos y fechas

El panel de partida reúne 35 ediciones de 13 ligas. Se entrenó con 8.854 observaciones de los cortes del 1 de enero de 2024, 1 de julio de 2024 y 1 de enero de 2025. La prueba contiene 3.068 observaciones del 2 de julio de 2025, cuyo horizonte termina el 2 de enero de 2026. El ajuste de hiperparámetros usa el 1 de enero de 2025 como validación interna y exige que las etiquetas del tramo de ajuste ya hayan vencido antes de ese corte. Con las fechas disponibles hay una sola validación interna. La prueba ya se examinó en el estudio anterior, por lo que se usa como comparación histórica exploratoria.

| Familia | Evidencia y alcance |
| --- | --- |
| Rol y rendimiento | SofaScore distingue arquero, defensa, mediocampista y delantero en las fichas de cada edición. Para los jugadores de campo se usan cifras como xG, xA, pases clave, regates, duelos, recuperaciones y entradas, según disponibilidad. Cada tasa se compara con la distribución de su rol en el tramo de ajuste. En arqueros se enmascaran las métricas de campo y se incorporan atajadas dentro del área, goles evitados, salidas, blocajes aéreos, penales atajados, goles recibidos y vallas invictas. Las atajadas se enmascaran en jugadores de campo. |
| Escala y rendimiento del club | Valor mediano de la plantilla respecto de la liga, cobertura de tasaciones, posición relativa en la tabla cerrada, puntos y diferencia de gol por partido. |
| Traspasos | Días desde el último traspaso registrado y cantidad en los 180 días anteriores al corte. |
| Selección | Convocatorias verificadas en planillas de partido, apariciones y minutos en los 180 días anteriores. SofaScore aporta 311 partidos entre eliminatorias sudamericanas, eliminatorias europeas y Nations League. Se complementan con torneos de selección del snapshot de Transfermarkt. Un cero indica ausencia de evidencia en las competiciones capturadas. Se conservan como ausentes los minutos cuando hay una presencia en planilla con minutos desconocidos. |
| Títulos | Se considera el campeón de la tabla cerrada en las ligas de formato elegible. Las copas se cuentan por sus finales verificadas en los 365 días anteriores al corte. Se incluyeron finales de Libertadores y Sudamericana 2023–24, copas de Chile, Argentina, Brasil, Colombia, Ecuador y Portugal, y finales europeas disponibles en el snapshot. La cobertura de copas y el palmarés individual dependen de los torneos capturados. |
| Más/menos, lesiones y afiliación al campeón | La información por jugador se cruza por ID y corte con el piloto de Arsenal, Bournemouth, Benfica y Rio Ave. El más/menos usa el marcador durante los minutos efectivamente jugados. Lesiones cuenta reportes observados en la ventana, sin estimar días de baja. El conjunto internacional conserva esos campos como ausentes fuera del piloto. |

## Análisis y ajuste

1. Se calcula la correlación de Spearman individual con el target binario, el AUC de la variable y la cobertura. El cálculo se repite por rol. Las categóricas se describen con frecuencias y prevalencia. El informe descriptivo usa las observaciones de entrenamiento.
2. Boruta compara las variables numéricas con copias permutadas, ejecutándose dentro del tramo de ajuste de cada validación. Los modelos incorporan siempre la liga y la posición. Se publica una segunda lectura con la caída de AP al permutar cada variable en la validación.
3. La búsqueda cruza regresión logística, Random Forest, HistGradientBoosting y XGBoost con todas las variables elegibles y con la selección de Boruta. La métrica para elegir la configuración es average precision (AP). También se reportan precisión en las primeras 20 posiciones, Brier y AP por rol.

Los registros locales de fuentes están en `data/sources/`. El archivo `sofascore-cup-finals.jsonl` guarda identificadores de los partidos que deciden el título. El panel base y los datos detallados del piloto están en `data/sofascore-international/` y `data/pilot-sofascore/`.

```powershell
python -m pip install -e ".[research]"
futval research --dataset data/sofascore-international/dataset.csv --output-dir artifacts/research-positions
```

En esa carpeta, `univariate.csv` contiene la asociación por variable y posición, `boruta.csv` la selección final y `permutation_validation.csv` la importancia en validación. `hyperparameters.csv` registra cada combinación probada, `summary.json` contiene todas las comparaciones y `test_predictions.csv` el ranking histórico del modelo elegido en validación. `coverage_by_role.csv` y `coverage_by_feature.csv` registran el alcance de las mediciones.

## Resultados de la primera corrida

| Algoritmo | Variables, según validación | AP validación | AP prueba | Aciertos en el top 20 |
| --- | --- | ---: | ---: | ---: |
| XGBoost | Boruta | 0,38560 | 0,428 | 15 |
| HistGradientBoosting | Boruta | 0,38493 | 0,431 | 14 |
| Random Forest | Boruta | 0,36597 | 0,403 | 9 |
| Regresión logística | Todas | 0,34528 | 0,403 | 9 |

La configuración elegida fue XGBoost con profundidad 4, tasa de aprendizaje 0,04 y peso mínimo por nodo hijo 10. El 19,0 % de las observaciones de prueba cumple el target. La referencia logística con edad, historial de valor, liga y posición obtuvo AP 0,400 y 13 aciertos entre las primeras 20 posiciones. HistGradientBoosting con todas las variables obtuvo AP 0,432 y 18 aciertos en ese mismo tramo histórico. La diferencia entre los dos primeros candidatos en validación fue de 0,00066 puntos de AP.

Boruta confirmó 15 de las 52 variables numéricas y dejó dos tentativas. La edad (ρ = −0,292) y el retorno de valoración anterior (ρ = +0,237) fueron las asociaciones individuales más fuertes con cobertura amplia. La permutación puso primero edad, retorno anterior y valor actual. El modelo seleccionado obtuvo AP 0,403 en arqueros, 0,474 en defensas, 0,408 en mediocampistas y 0,421 en delanteros. En la prueba, 86 filas tenían información de lesiones o del más/menos a 180 días.

El análisis usa [Boruta](https://www.jstatsoft.org/article/view/v036i11/0) e [importancia por permutación](https://scikit-learn.org/stable/modules/permutation_importance.html).
