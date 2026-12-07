# Piloto SofaScore × Transfermarkt

## Alcance y fuentes

El archivo local `data/sources/sofascore-pilot.jsonl` contiene los calendarios de las temporadas 2023/24 y 2024/25 de la [Premier League](https://www.sofascore.com/football/tournament/england/premier-league/17) y [Liga Portugal](https://www.sofascore.com/football/tournament/portugal/liga-portugal-betclic/238), y las alineaciones e incidencias de los partidos que involucraron a Arsenal, Bournemouth, Benfica o Rio Ave. Se eligieron dos clubes por liga con distinto perfil y continuidad en las dos temporadas. El primer renglón del archivo lista las métricas y los calendarios; los demás guardan los partidos detallados. La captura se hizo desde el navegador y su contenido queda fuera de Git.

El [snapshot de dcaribou](https://github.com/dcaribou/transfermarkt-datasets) aporta las valoraciones históricas, traspasos, apariciones y alineaciones de torneos de selección, datos para el valor del plantel y algunas finales. La captura adicional `data/sources/sofascore-national-pilot.jsonl` contiene las alineaciones de la Nations League 2024/25 y las eliminatorias UEFA disputadas hasta el corte de prueba. El cruce exige fecha de nacimiento y nombre compatibles, y descarta candidatos ambiguos y correspondencias múltiples. El CSV de IDs guarda los cruces aceptados. Solo las apariciones de los cuatro clubes elegidos alimentan las métricas de jugadores de SofaScore; el calendario de las ligas se usa a nivel de clubs.

## Variables al corte

| Bloque | Cómo se construye |
| --- | --- |
| Rendimiento | Ventanas de 90 y 180 días. Volumen de tiros, ocasiones, xG/xA, recuperaciones, duelos, regates, pases, atajadas, rating ponderado y titularidades, donde la fuente los informa. Las tasas usan solo los minutos con la métrica observada. |
| Más/menos | Diferencia entre goles a favor y en contra mientras el jugador está en cancha, reproduciendo la alineación, los cambios y las expulsiones. Se conserva el orden de las incidencias y se valida contra el marcador final. El saldo se normaliza por 90 con los minutos de partidos validados. |
| Club | Puntos y diferencia de gol por partido, posición por puntos y condición de líder o colíder en la temporada vigente hasta el corte. El tamaño es el valor agregado de los jugadores con actividad reciente y tasación, dividido por la mediana de los clubes de su liga. Se guarda también cuántos jugadores tienen una tasación. |
| Cambios de club | Número de registros de cambio de club en 180 días y días desde el último cambio registrado. Se actualiza el contexto del club si consta un traspaso posterior al último partido observado. |
| Lesiones | Partidos en que SofaScore reportó al jugador como ausente por lesión, según su código de motivo. Un cero significa ausencia de un reporte en la muestra, y puede haber lesiones fuera de cobertura. |
| Títulos | Campeones de liga comprobados en SofaScore, finales de las dos copas portuguesas comprobadas en SofaScore y finales decisivas encontradas en el snapshot de Transfermarkt. Se cuentan títulos observados del club en 365 días y títulos durante una afiliación inferida por apariciones y traspasos. La afiliación no equivale a certificar que el jugador disputó la copa o recibió una medalla. |
| Selección | En 180 días, partidos con participación o presencia en la alineación registrada, apariciones y minutos en torneos de selecciones cubiertos por el snapshot y por las alineaciones adicionales de SofaScore. La cobertura no se extiende a todas las convocatorias, amistosos o eliminatorias no europeas. |

Los clubes fuera del piloto pueden quedar sin algunos indicadores tras un traspaso. Las finales a doble partido o por penales del snapshot que no permiten determinar un ganador con el marcador se omiten. Los ceros en títulos y selección describen el historial cubierto.

## Reproducir el piloto

Usa los mismos cortes del [experimento histórico](snapshot.md), conservando el modelo anterior en otra carpeta. Desde PowerShell, con el entorno instalado y los archivos fuente presentes:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[import-data]'
$futval = ".\.venv\Scripts\futval.exe"
$cuts = @("--cutoff","2024-01-01","--cutoff","2024-07-01","--cutoff","2025-01-01","--cutoff","2025-07-02")
& $futval import-sofascore --sofascore data/sources/sofascore-pilot.jsonl --national-sofascore data/sources/sofascore-national-pilot.jsonl --snapshot data/sources/transfermarkt-datasets.duckdb @cuts
& $futval build --data-dir data/pilot-sofascore @cuts --output data/pilot-sofascore/splits/dataset.csv
& $futval train --dataset data/pilot-sofascore/splits/dataset.csv --test-from 2025-07-02 --splits-dir data/pilot-sofascore/splits --output-dir artifacts/pilot-sofascore
```

Las métricas comparan, sobre las mismas filas, tendencia de valor, mercado, mercado con SofaScore y mercado con SofaScore más contexto. La muestra de cuatro clubes y una sola fecha de prueba sirve para verificar el método y el cruce. Sus métricas no estiman el rendimiento en todas las ligas o en clubes que no aparecen en el piloto.
