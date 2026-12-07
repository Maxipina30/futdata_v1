# Predicción anual del valor de mercado

Esta página documenta la primera corrida anual con límite de 120 días. La versión vigente está en [¿Subirá el valor publicado en 12 meses?](valor-publicado.md).

Cada fila representa un jugador en un corte del 12 de junio. El pronóstico principal estima el cambio de valor a 12 meses. El informe conserva indicadores separados de subida, subida de al menos 25 %, 50 % y 100 %. Los valores están expresados en euros y corresponden a tasaciones publicadas por Transfermarkt.

## Panel y fuentes

- SofaScore aporta las 35 ediciones originales y otras 24 ediciones de 2020/21 y 2021/22 en Europa y 2021–22 en Sudamérica. Los indicadores de rendimiento proceden de la última edición cerrada y disponible antes de cada corte. La afiliación de liga y club se verifica a la fecha de predicción con traspasos, partidos y valoraciones fechados. La cobertura es distinta entre ligas y años.
- El [snapshot de dcaribou](https://github.com/dcaribou/transfermarkt-datasets) aporta las valoraciones y el archivo de partidos. El resultado anual es la última valoración publicada en o antes del horizonte, con antigüedad máxima de 120 días. El horizonte tiene que estar dentro de la fecha máxima del snapshot. Una valoración ausente o demasiado antigua deja la etiqueta vacía.
- El [historial de lesiones del archivo de salimt](https://github.com/salimt/football-datasets/blob/main/datalake/transfermarkt/player_injuries/player_injuries_updated_20260929.csv), derivado de Transfermarkt, permite medir en los 365 y 730 días anteriores el indicador de lesión, episodios iniciados y días de baja sin contar los días dos veces. Los partidos perdidos usan el recuento publicado de episodios completos y no superpuestos dentro de la ventana. Se conserva si el jugador seguía de baja y el tiempo desde el inicio del último episodio. Si el archivo no aporta evidencia previa para el jugador, las variables quedan vacías. El archivo es retrospectivo y carece de fechas de publicación de cada revisión.
- El más/menos usa cambios, tarjetas, alineaciones y goles que cuadran con el marcador final. Los empates de minuto con orden desconocido en el registro de Transfermarkt excluyen el jugador-partido afectado. Para SofaScore se conserva el orden de las incidencias. El panel incluye el más/menos por 90 a partir de 180 minutos verificados, los minutos, los partidos cubiertos y un diferencial descontando la forma goleadora previa del club y su rival cuando existe historial suficiente. La fuente principal de incidencias tiene cobertura europea. Se incorporó el piloto de SofaScore y una muestra de 116 partidos de Chile entre 2021 y 2024. De esa muestra, 105 partidos aportaron más/menos válido a jugadores con ID conciliado.
- Los roles de las capturas recientes vienen de SofaScore. Cuando faltan se infieren de los roles observados en alineaciones anteriores al corte, con al menos dos observaciones y una moda inequívoca. Las métricas específicas quedan vacías para los roles a los que no aplican.

## Entrenamiento y evaluación

Se comparan Ridge, Random Forest, HistGradientBoosting y XGBoost, con rejillas y tres variantes de variables. El target se ajusta como logaritmo de la razón entre valoración final e inicial. El modelo se selecciona por error absoluto medio del cambio en puntos porcentuales en cortes previos, y se compara con una regresión simple de mercado y con la referencia de prever que el valor se mantiene. Los cortes de prueba son 12 de junio de 2024 y 12 de junio de 2025, y un corte solo entrena con etiquetas cuyos horizontes ya vencieron.

Las probabilidades y el intervalo nominal del 80 % se derivan de los errores de predicciones fuera de muestra en los cortes de validación. El informe mide cobertura observada del intervalo, error en euros, recuperación de subidas fuertes y cantidad de jugadores marcados que perdieron valor. También compara el error por liga y puesto. Los resultados son históricos y su alcance es el panel con las fuentes documentadas.

## Reproducción y consulta

```powershell
python -m pip install -e ".[research]"
futval prepare-annual
futval annual
futval annual-player "Lucas Cepeda"
```

Los archivos base están en `data/sources`: `sofascore-season-history.jsonl`, `sofascore-chile-match-history.jsonl` y `transfermarkt-player-injuries.csv`, además de las capturas y el DuckDB del estudio anterior. El comando de consulta usa los cortes históricos guardados. El CSV de predicciones incluye el valor estimado, el intervalo, las cuatro probabilidades y el cambio observado. `grid.csv` contiene todos los ajustes, `coverage.csv` la disponibilidad por liga y corte y `summary.json` las métricas finales.

## Resultados verificados

Error del cambio de valor en puntos porcentuales.

| Corte | Observaciones train | Observaciones prueba | Algoritmo elegido | MAE | Error mediano | MAE sin cambio | MAE referencia de mercado |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2024-06-12 | 3901 | 2369 | random_forest | 51.3 | 26.5 | 54.9 | 50.7 |
| 2025-06-12 | 6270 | 2573 | random_forest | 57.6 | 24.4 | 63.4 | 58.3 |
