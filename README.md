# FutData

Análisis de jugadores de la Liga de Primera de Chile y modelos de predicción de fútbol.

## Dashboard de la Liga Chilena

Abre [apps/liga_chilena/web/index.html](apps/liga_chilena/web/index.html) en el navegador. El HTML incluye el corte de la fecha 29 de 2026, con 232 partidos de SofaScore. Se puede usar sin instalar Python y sin conexión. Incluye gráficos de más/menos, producción ofensiva, radar y perfiles similares, goles por minuto, sustituciones, infravalorados y el mejor XI. Para actualizarlo, ejecuta el pipeline de la liga.

## Estructura

| Ruta | Contenido |
| --- | --- |
| `apps/liga_chilena/data/raw/` | Datos fuente por partido. Cada ID contiene metadatos, alineaciones e incidencias de SofaScore. |
| `apps/liga_chilena/data/processed/` | Estadísticas y más/menos por jugador y partido. |
| `apps/liga_chilena/reports/` | Tablas agregadas para el dashboard y gráficos históricos en `archive/`. |
| `apps/liga_chilena/src/` | Descarga, validación, cálculo, plantilla y exportación a HTML. |
| `apps/liga_chilena/web/` | Dashboard HTML listo para abrir. |
| `apps/liga_chilena/colo_colo_plus_minus/` | Análisis histórico de Colo-Colo, con sus propios datos e informes. |
| `apps/predictions/src/` | Procesamiento, entrenamiento, predicción y cuotas. |
| `apps/predictions/files/` | Datos, características, modelos y resultados del pipeline de predicciones. |
| `apps/predictions/experiments/` | Muestras archivadas y pruebas de acceso a SofaScore. |
| `docs/` | Instrucciones para reproducir los flujos. |

## Entorno de trabajo

Desde la raíz del repositorio, en PowerShell con Python 3.12 instalado:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Reproducir el HTML

```powershell
.\.venv\Scripts\python.exe apps\liga_chilena\src\run_pipeline.py --through-round 29
```

El comando valida la cobertura del corte, regenera las tablas y escribe `apps/liga_chilena/web/index.html`. Para descargar datos faltantes de SofaScore, consulta [la guía de los pipelines](docs/pipelines.md).

El [dashboard de predicciones](apps/predictions/dashboard_streamlit.py) y la [versión Streamlit de la Liga Chilena](apps/liga_chilena/dashboard.py) están descritos en la misma guía.
