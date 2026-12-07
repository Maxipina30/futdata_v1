# Cobertura internacional de SofaScore

## Fuentes y alcance

Las capturas locales `data/sources/sofascore-season-expansion.jsonl` y `data/sources/sofascore-season-standings.jsonl` reúnen 35 ediciones, 20.172 filas jugador-temporada y sus tablas de cierre. El [snapshot de dcaribou](https://github.com/dcaribou/transfermarkt-datasets) aporta las valoraciones históricas y los traspasos. Véase [la ficha de la fuente](snapshot.md).

Se capturaron las temporadas europeas 2022/23 a 2024/25 y las ediciones sudamericanas 2023 y 2024. Para Colombia se capturaron Finalización 2023 y 2024 y Apertura 2024 y 2025. La fecha de cierre de cada edición es el último partido terminado devuelto por SofaScore.

El cruce requiere nombre compatible y evidencia de club en apariciones o valoraciones fechadas durante la edición. Se reutilizan los IDs confirmados por nombre y fecha de nacimiento del piloto. Se excluyen las correspondencias ambiguas y las filas sin una etiqueta cubierta.

## Variables

Cada corte usa la última edición cerrada por liga con una antigüedad máxima de 365 días. Incluye minutos, apariciones, tiros, ocasiones, xG, xA, pases, duelos, recuperaciones, atajadas y rating donde existe cobertura. El contexto añade la tabla de cierre de la campaña, los traspasos anteriores al corte y el valor del plantel observado respecto de la mediana de la liga. Esta última variable requiere ocho jugadores tasados como mínimo, cobertura de al menos 50% del plantel observado y suficientes clubes comparables. La liga y el club describen la temporada utilizada.

El [piloto por partido](piloto-sofascore.md) conserva el más/menos, lesiones reportadas, títulos y selección. La evaluación internacional todavía no extiende esas variables a las trece ligas.

## Partición y resultados

Train usa los cortes 2024-01-01, 2024-07-01 y 2025-01-01. Su último objetivo se observa el 2025-07-01. Test abarca 2025-07-02 a 2026-01-02 y contiene 584 subidas de al menos 25%.

| Liga | Train | Test |
| --- | ---: | ---: |
| Inglaterra | 1.188 | 408 |
| España | 971 | 336 |
| Italia | 877 | 265 |
| Alemania | 1.007 | 342 |
| Francia | 958 | 313 |
| Portugal | 833 | 305 |
| Países Bajos | 698 | 252 |
| Chile | 185 | 55 |
| Argentina | 967 | 399 |
| Brasil | 337 | 103 |
| Colombia | 619 | 236 |
| Uruguay | 124 | 28 |
| Ecuador | 90 | 26 |
| **Total** | **8.854** | **3.068** |

| Variante | Average precision | Aciertos entre los 20 primeros |
| --- | ---: | ---: |
| Tendencia pasada | 0,351 | 11 |
| Mercado | 0,396 | 13 |
| Mercado y rendimiento | 0,423 | 14 |
| Mercado, rendimiento y contexto | 0,400 | 9 |

Es un solo corte de prueba y las ligas con menos cruces no permiten evaluar su desempeño por separado con la misma confianza.

## Reproducir

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[import-data]'
$futval = ".\.venv\Scripts\futval.exe"
$cuts = @("--cutoff","2024-01-01","--cutoff","2024-07-01","--cutoff","2025-01-01","--cutoff","2025-07-02")
& $futval import-seasons --sofascore data/sources/sofascore-season-expansion.jsonl --standings data/sources/sofascore-season-standings.jsonl --snapshot data/sources/transfermarkt-datasets.duckdb --confirmed-ids data/pilot-sofascore/ids.csv @cuts
& $futval train --dataset data/sofascore-international/dataset.csv --test-from 2025-07-02 --splits-dir data/sofascore-international --output-dir artifacts/sofascore-international
```

`data/sofascore-international/coverage.csv` registra el total fuente y los cruces candidatos por edición. `train.csv` y `test.csv` están en la misma carpeta. El detalle de evaluación queda en `artifacts/sofascore-international/metrics.json`. Las capturas, datos derivados y modelos son locales y quedan fuera de Git.
