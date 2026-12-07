# ¿Subirá el valor publicado en 12 meses?

El último precio publicado por Transfermarkt es el que estaba vigente al corte, aunque sea antiguo. Se aplica la misma regla en el horizonte anual. Su antigüedad y la de la tasación previa quedan registradas en el panel. También se indica si hubo una publicación de valor durante los 12 meses. Si el valor final es igual al inicial, la etiqueta de subida es cero. Si un horizonte cae fuera del periodo cubierto por el archivo correspondiente, queda sin etiqueta.

La afiliación deportiva al corte se comprueba por separado. Para Chile, las plantillas de Transfermarkt se cruzan con SofaScore por fecha de nacimiento y coincidencia de nombre. Cuando SofaScore no entrega fecha de nacimiento, se acepta un nombre completo exacto si aparece una sola vez para ese club y temporada. Los enlaces ambiguos no se fuerzan. Los historiales de valor y de traspasos de esos IDs provienen de los servicios públicos de Transfermarkt y se guardan en `data/sources/`.

El clasificador compara regresión logística, Random Forest, HistGradientBoosting y XGBoost. Se elige la configuración por Brier en validaciones que preceden a la prueba. Un umbral de probabilidad elegido por F1 determina el pronóstico visible de «Sube» o «No sube». El target es **cualquier subida positiva**, aunque sea inferior a 25%. La estimación continua sigue disponible en el experimento anual.

## Reproducción

```powershell
python -m pip install -e ".[research,capture]"
python scripts/refresh_chile_transfermarkt.py --years 2021 2022 2023 2024 2025 --from-panel
futval prepare-annual
futval annual-up
futval annual
```

Consulta `artifacts/annual-published-value/sube_chile.csv` para abrir directamente los resultados históricos de Chile. Ordena por `probabilidad_subir_pct` para buscar candidatos o filtra `jugador` para ver un caso. `pronostico` es el resultado del modelo al corte. `resultado_real` es lo que pasó al final de los 12 meses. Las columnas de valor y antigüedad permiten interpretar el resultado.

El CSV `data/annual-published-value/identity_chile.csv` registra el cruce de cada edición. `summary-up.json` y `grid-up.csv` contienen las métricas y el ajuste. Los archivos `predictions.csv` y `summary.json` corresponden a la estimación del cambio en euros y porcentaje.

## Validación

En la temporada chilena 2024 se conciliaron 424 de 462 registros de SofaScore con las plantillas de Transfermarkt. La prueba del 12 de junio de 2025 al 12 de junio de 2026 incluye 250 futbolistas de la liga chilena. De ellos, 206 empezaron con una tasación publicada más de 120 días antes.

En Chile el modelo marcó a 136 futbolistas para subir en esa prueba. De las 48 subidas observadas encontró 41 (85,4 % de recuperación). El 30,1 % de los marcados subió. En el conjunto de 13 ligas, el corte más reciente entrenó con 12.586 observaciones de 6.125 futbolistas y encontró 730 de las 975 subidas de la prueba (74,9 %). Los tests usan cortes ya vencidos y el CSV chileno incluye los valores y el desenlace observado.

La regresión de magnitud también se volvió a entrenar.

- 2024-06-12: MAE de 44.3 puntos porcentuales en 3505 observaciones.
- 2025-06-12: MAE de 50.6 puntos porcentuales en 3626 observaciones.
