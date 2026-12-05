# Guía de los pipelines

Ejecuta los comandos de PowerShell desde la raíz del repositorio con el entorno del [README](../README.md).

## Interfaces locales

```powershell
.\.venv\Scripts\python.exe -m streamlit run apps/predictions/dashboard_streamlit.py --server.port 8501
.\.venv\Scripts\python.exe -m streamlit run apps/liga_chilena/dashboard.py --server.port 8502
```

Cada comando abre una aplicación distinta. El HTML de la liga se abre directamente desde `apps/liga_chilena/web/index.html`.

## Predicciones

```powershell
.venv\Scripts\python.exe start_dashboard.py
```

Queda disponible en `http://127.0.0.1:8501`.

### Liga Chilena

La fuente es SofaScore, temporada 2026. Cada partido se guarda bajo su ID en `apps/liga_chilena/data/raw/`. Los informes y el HTML del repositorio corresponden al corte de la fecha 29.

Para descargar los partidos faltantes, instala el navegador de Playwright una vez y ejecuta el pipeline con el corte deseado:

```powershell
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe apps\liga_chilena\src\run_pipeline.py --through-round 29 --refresh
```

El pipeline verifica ocho partidos completos por jornada antes de recalcular. El caché debe coincidir con el corte solicitado. Sin `--refresh`, la ejecución usa los datos crudos del repositorio y funciona sin red.

| Etapa | Resultado |
| --- | --- |
| `00_build_player_index.py` | Índice de jugadores y posiciones. |
| `02_calc_plus_minus.py` | Más/menos por partido y agregado. |
| `04_player_stats.py` | Métricas de jugadores por partido y agregado. |
| `06_precompute_events.py` | Goles por minuto e impacto tras sustituciones. |
| `07_build_html.py` | HTML autocontenido a partir de la plantilla y de las tablas. |

Edita `apps/liga_chilena/src/templates/dashboard.html` para cambiar la interfaz, y `src/templates/analysis.js` para ajustar los gráficos y filtros. Las métricas del radar y la puntuación del XI se comparten con Streamlit en `apps/liga_chilena/analysis_metrics.py`. Vuelve a generar el HTML después de cambiar la plantilla o el análisis. Los scripts `03_visualize.py` y `05_visualize_stats.py` generan PNG complementarios.

## Experimentos

`apps/predictions/experiments/sofascore/` contiene dos instantáneas históricas de la prueba de API y del pipeline. `probe_sofascore.py` escribe nuevas pruebas en `experiments/sofascore/output/`, que está excluida de Git. Los directorios activos de predicción conservan sus rutas para que los modelos y los scripts puedan seguir leyendo sus entradas.