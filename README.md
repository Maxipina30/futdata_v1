# FutVal

Modelo de scouting que estima, para cada jugador de 13 ligas de Europa y Sudamérica, cuánto cambiará su tasación de Transfermarkt en los próximos 12 meses y con qué probabilidad subirá. Combina datos de mercado (edad, tasación, evolución reciente, liga, posición) con el rendimiento de los últimos 12 meses en SofaScore.

El resultado se explora en un visor HTML con filtros por liga, club, nacionalidad, posición, edad y tasación.

## Instalación

Desde la raíz del repo, con Python 3.11 o posterior:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[scouting,capture,research]"
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

| Extra | Para qué |
| --- | --- |
| `scouting` | Entrenar el modelo vigente (XGBoost, DuckDB). |
| `capture` | Descargar plantillas y partidos. |
| `research` | Estudios históricos (Boruta, búsqueda de hiperparámetros). |

## Flujo vigente

Los datos (`data/`) y los resultados (`artifacts/`) se guardan solo en local y no se versionan.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/capture_current_squads.py --cutoff 2026-12-05 --output data/sources/transfermarkt-current-2026-12-05.json
& $py scripts/capture_sofascore_matches.py --from 2021-01-01 --until 2026-12-05
& $py scripts/train_current_scouting.py --snapshot data/sources/transfermarkt-current-2026-12-05.json
& $py scripts/build_scouting_dashboard.py
```

Salidas:

- `artifacts/scouting/index.html`: el visor.
- `artifacts/scouting-current/current.csv`: el pronóstico por jugador.
- `artifacts/scouting-current/current_summary.json`: la evaluación histórica y la cobertura.

La metodología, la evaluación y las reglas temporales están en [docs/scouting-vigente.md](docs/scouting-vigente.md).

## Estructura

| Ruta | Contenido |
| --- | --- |
| `src/futval/` | Paquete: construcción de paneles, variables, modelos y la línea de comandos `futval`. |
| `scripts/` | Captura de datos, entrenamiento del modelo vigente, auditorías y generación del visor. |
| `dashboard/` | Plantilla, estilos y lógica del visor. |
| `tests/` | Pruebas con datos sintéticos. |
| `docs/` | Metodología y estudios. |
| `data/` | Fuentes locales. Formato de los CSV en [data/README.md](data/README.md). |

## Estudios anteriores

Estas páginas documentan experimentos que llevaron al modelo vigente. Se conservan como referencia.

| Documento | Tema |
| --- | --- |
| [modelo.md](docs/modelo.md) | Primer diseño: subida de 25% a 6 meses con `futval build/train/rank`. |
| [snapshot.md](docs/snapshot.md) | Snapshot público de Transfermarkt y sus cortes. |
| [estudio-variables.md](docs/estudio-variables.md) | Variables por posición, Boruta e hiperparámetros. |
| [auditoria-afiliacion.md](docs/auditoria-afiliacion.md) | Reconstrucción del club al corte. |
| [piloto-sofascore.md](docs/piloto-sofascore.md) | Métricas de partido, más/menos, lesiones y contexto. |
| [cobertura-internacional.md](docs/cobertura-internacional.md) | Ampliación a 13 ligas. |
| [modelo-anual.md](docs/modelo-anual.md) | Primer modelo a 12 meses. |
| [valor-publicado.md](docs/valor-publicado.md) | Regla del último valor publicado y cruce de la liga chilena. |
