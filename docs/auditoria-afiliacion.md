# Auditoría de clubes y detección de subidas

Se reconstruye la afiliación a la fecha de predicción para cada observación. El club y la liga que generaron las estadísticas quedan en `season_team` y `season_league`. `team` y `league` corresponden a la evidencia de afiliación disponible al corte.

Las fuentes de afiliación son traspasos, partidos de liga y valoraciones fechadas del snapshot de Transfermarkt. Se usa la evidencia más reciente hasta el corte, con prioridad para el traspaso cuando coincide el día, seguido de partido y valoración. Los destinos contradictorios dentro del mismo día y fuente quedan sin asignación. Si la fuente no informa liga, se intenta identificar el club de forma inequívoca en las campañas elegibles. Se conserva la fecha y el tipo de evidencia en `affiliation_date` y `affiliation_source`.

El panel deja fuera a jugadores con evidencia mayor a 270 días, liga sin asignación o destino fuera de las 13 ligas. Los jugadores transferidos entre ligas del estudio pueden conservar su rendimiento histórico. Los indicadores de tabla y plantilla procedentes de su club anterior quedan vacíos. Esta revisión corrige la adscripción de los jugadores ya identificados y mantiene la cobertura limitada de las campañas y de los cruces de IDs originales.

## Control del rendimiento sobre toda la prueba

Se mantienen AP y precisión en el top 20 para el ranking. El informe añade el porcentaje de todas las subidas detectadas, es decir, *recall*, y las cuatro celdas de la matriz de confusión. El umbral de alerta se elige en la validación temporal por F1, que pondera precisión y recall por igual. En la prueba se informa el número de alertas, los aciertos, las falsas alarmas y las subidas omitidas en el total y por liga. El umbral es independiente de la definición de subida, que sigue siendo +25 % en seis meses.

## Reproducción

```powershell
futval import-seasons --sofascore data/sources/sofascore-season-expansion.jsonl --standings data/sources/sofascore-season-standings.jsonl --snapshot data/sources/transfermarkt-datasets.duckdb --confirmed-ids data/pilot-sofascore/ids.csv --cutoff 2024-01-01 --cutoff 2024-07-01 --cutoff 2025-01-01 --cutoff 2025-07-02
futval research
```

El dataset y la auditoría de cobertura se escriben en `data/sofascore-affiliation/`. Los resultados de ajuste y la matriz de confusión están en `artifacts/research-cutoff/summary.json`, y la columna `alert` de `test_predictions.csv` identifica las observaciones que cruzaron el umbral.

## Resultado

Se reentrenaron 60 configuraciones con 8.080 observaciones de entrenamiento y 2.877 de prueba. La configuración elegida en validación fue XGBoost con Boruta. En la prueba hubo 553 subidas de al menos 25 %. El top 20 incluyó 14, equivalente al 2,5 % de todas las subidas. Con el umbral de alerta 0,2412, elegido en validación, el modelo emitió 881 alertas. Detectó 334 de las 553 subidas (recall del 60,4 %), generó 547 falsas alarmas (precisión del 37,9 %) y dejó 219 subidas sin detectar. La AP fue 0,421 frente a 0,403 del modelo de referencia de mercado.

En Chile se etiquetaron 38 observaciones de la prueba. Hubo ocho subidas y el modelo detectó siete con 14 alertas. En esa muestra, el top 20 corregido y las primeras 14 posiciones contienen los mismos siete aciertos. El tamaño de la muestra limita la interpretación por liga. La prueba de julio de 2025 ya se había inspeccionado en la corrida previa.
