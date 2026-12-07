# Experimento histórico de seis meses

## Fuente y alcance

Snapshot publicado por [dcaribou/transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets). El publicador declara CC0-1.0 para el dataset distribuido. El experimento usa ese archivo público y no descarga del sitio de Transfermarkt ni de SofaScore.

- [Archivo DuckDB publicado](https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.duckdb)
- SHA-256 `ba1eff7337b8ca78cb533df0b6ebae0d6fc58218e0767460f6770e0b37f5a2113`
- Versión interna `e44f186d6f06dd8452aaf54c7921ba66c961f637`
- Última fecha de valoraciones declarada por el publicador: 12 de junio de 2026.
- Cobertura del experimento: primeras divisiones domésticas cubiertas en el snapshot, con apariciones entre el 1 de julio de 2023 y el 2 de julio de 2025.

Las apariciones aportan minutos, goles, asistencias y posición histórica cuando figura en la alineación. Se conservan como ausentes tiros, pases clave, intercepciones y atajadas. La presencia de una valoración registrada al horizonte o después es evidencia de seguimiento, pero puede excluir a quienes salieron de la fuente y sesgar la evaluación hacia futbolistas con mayor continuidad.

## Partición

| Uso | Variables al cierre de | Valor evaluado al cierre de |
| --- | --- | --- |
| Train 1 | 2024-01-01 | 2024-07-01 |
| Train 2 | 2024-07-01 | 2025-01-01 |
| Train 3 | 2025-01-01 | 2025-07-01 |
| Test | 2025-07-02 | 2026-01-02 |

El único día de separación garantiza que el tercer objetivo de entrenamiento esté disponible antes de empezar la prueba. La selección de filas excluye etiquetas cuyo valor futuro carece de cobertura o es demasiado antiguo.

## Reproducir

Desde la raíz, con la instalación del README y el DuckDB guardado en `data/sources/transfermarkt-datasets.duckdb`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[import-data]'
$futval = ".\.venv\Scripts\futval.exe"
& $futval import-transfermarkt --snapshot data/sources/transfermarkt-datasets.duckdb --matches-from 2023-07-01 --matches-through 2025-07-02
& $futval build --cutoff 2024-01-01 --cutoff 2024-07-01 --cutoff 2025-01-01 --cutoff 2025-07-02 --output data/splits/dataset.csv
& $futval train --dataset data/splits/dataset.csv --test-from 2025-07-02 --splits-dir data/splits
```

`data/splits/train.csv` y `data/splits/test.csv` contienen las filas etiquetadas usadas por el modelo. `data/splits/dataset.csv` conserva también las filas sin etiqueta. `artifacts/metrics.json` y `artifacts/model.joblib` son los resultados del entrenamiento. Los datos y el modelo quedan en el clon local y están excluidos de Git.
