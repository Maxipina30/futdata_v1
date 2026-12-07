# Scouting al corte vigente

El visor de scouting muestra pronósticos de aquí a 12 meses, con la fecha de captura y el horizonte explícitos. Las plantillas, las nacionalidades y las tasaciones públicas corresponden a la captura de Transfermarkt. Una tasación es una referencia de mercado. El importe que acuerden los clubes puede ser diferente.

## Datos de entrada

La captura conserva las plantillas de las 13 ligas, el jugador, su club, fecha de nacimiento, posición, nacionalidades y el valor publicado. Los fichajes anunciados con fecha posterior al corte se excluyen. Si aparece un mismo ID en dos equipos, se usa la incorporación fechada más reciente cuando es inequívoca. Se registran los clubes que no se pudieron descargar y las identidades sin resolver.

El modelo combina edad, posición, liga, tasación, evolución de la tasación y rendimiento de SofaScore medido desde el día equivalente 12 meses atrás hasta el día anterior al corte. La evolución del valor queda ausente cuando no hay tasación previa. La nacionalidad se usa en el buscador. Las variables de lesiones y el más/menos siguen en el estudio anual previo.

## Entrenamiento y evaluación

La población de cada corte se reconstruye con la evidencia de afiliación de los 270 días previos, incluida la fecha de corte. Se usan partidos, traspasos y valoraciones con fecha y se resuelven las afiliaciones por la evidencia más reciente. La pertenencia del club a la liga se verifica con partidos jugados en la edición, plantillas chilenas por año o equipos de la edición en SofaScore, según la cobertura. El cierre de una temporada controla cuándo se pueden usar sus estadísticas acumuladas. El plantel puede incluir jugadores de torneos todavía en curso. Las muestras históricas reflejan la cobertura de los archivos y pueden variar por liga.

El clasificador de cualquier subida se compara por Brier. Se entrenan tres clasificadores adicionales para estimar directamente las probabilidades de subir al menos 25%, 50% y 100%, seleccionados por average precision en cortes previos. Se comparan regresión logística, Random Forest, HistGradientBoosting y XGBoost. Se respeta el orden de probabilidades de los eventos anidados. La magnitud se estima con un regresor seleccionado por error absoluto medio del cambio porcentual, entre Ridge, Random Forest, HistGradientBoosting y XGBoost. Los residuos de predicciones anteriores producen el rango nominal al 80%.

Las pruebas de enero y julio miden por separado el rendimiento a principio y a mitad de año. Diciembre se reserva para comprobar la transferencia a una fecha distinta del calendario de entrenamiento. El visor muestra cuántas subidas fuertes ocurrieron, cuántas aparecen entre los primeros 20 por probabilidad y cuántas alcanzó el regresor con su estimación central. También incluye resultados por liga y para menores de 25 años con tasaciones inferiores a €1 millón.

## Prueba de rendimiento en los últimos 12 meses

El comando `python scripts/audit_scouting_window.py` compara los mismos jugadores y las mismas fechas con dos grupos de variables. El primero usa datos de mercado. El segundo añade partidos, minutos, goles y asistencias por 90 minutos, calculados desde el día equivalente 12 meses atrás hasta el día anterior al corte. Se suman las apariciones aunque correspondan a distintas temporadas o clubes. Las tasas ofensivas se omiten para arqueros y posiciones desconocidas. Esta prueba usa la base de apariciones de Transfermarkt para las siete ligas europeas con cobertura histórica comparable. La salida incluye el primer y último partido observado por liga.

En diciembre de 2024, con la estimación central por error absoluto, el modelo europeo de mercado proyectó cero duplicaciones. Al agregar los partidos de los 12 meses previos, proyectó 12 y acertó cinco. El error medio pasó de 80,18 a 79,65 puntos porcentuales. El efecto varió por corte.

La auditoría también compara tres objetivos manteniendo filas y variables iguales. En las 13 ligas, el modelo con error absoluto en logaritmo proyectó cero duplicaciones en la prueba de diciembre de 2024. Con error cuadrático en logaritmo proyectó 96 y acertó 51, con un error medio de 73,82 frente a 73,55 puntos porcentuales. Transformar de vuelta la media logarítmica no equivale al valor esperado en euros.

El archivo de apariciones disponible para las siete ligas europeas termina en mayo de 2026. Las pruebas de rendimiento histórico y los CSV de esta auditoría se guardan en `artifacts/scouting-window-audit/`. Este experimento histórico utiliza el archivo de apariciones de Transfermarkt. El entrenamiento semestral emplea la captura posterior de SofaScore.

## Verificación de datos recientes de SofaScore

La captura local de estadísticas agregadas de SofaScore llega a junio de 2025 en la edición más reciente. El corte de mayo de 2026 de la prueba móvil corresponde a las apariciones de liga europeas del archivo de Transfermarkt. El sitio público de SofaScore muestra partidos posteriores a ambas fechas.

Las solicitudes directas al calendario de Inglaterra devolvieron HTTP 403 para las temporadas 2024/25, 2025/26 y 2026/27. En la ficha pública del [Chelsea–Liverpool del 5 de diciembre de 2026](https://www.sofascore.com/football/match/liverpool-fc-chelsea/NsU#id:16363701), la pestaña de estadísticas individuales sí permitió recuperar 31 filas. La muestra quedó en `data/sources/sofascore-player-stats-browser-sample.csv`. Es una comprobación de acceso con el método alternativo. La captura posterior por calendario y alineaciones permite descargar partidos en lote. La base mantiene el identificador de SofaScore y cruza a Transfermarkt por fecha de nacimiento y coincidencia inequívoca de nombres.

## Actualizar la captura

Para reproducir el corte de ejemplo, conserva su archivo original. Una descarga posterior representa los datos publicados cuando se accede a las páginas, por lo que la fecha de descarga debe coincidir con el corte indicado.

```powershell
python -m pip install -e ".[research,capture]"
python scripts/capture_current_squads.py --cutoff 2026-12-05 --output data/sources/transfermarkt-current-2026-12-05.json
python scripts/capture_sofascore_matches.py --from 2021-01-01 --until 2026-12-05
python scripts/train_current_scouting.py --snapshot data/sources/transfermarkt-current-2026-12-05.json
python scripts/build_scouting_dashboard.py
```

Abre `artifacts/scouting/index.html`. El pronóstico tabular y el informe de evaluación se guardan en `artifacts/scouting-current/current.csv` y `artifacts/scouting-current/current_summary.json`.

## Entrenamiento con cortes de enero y julio

Con partidos de SofaScore, cada jugador puede aportar observaciones en dos fechas por año, siempre que pertenezca al universo con afiliación y tasación verificables al corte. Se usan partidos de liga de los 12 meses anteriores, por fecha UTC y con exclusión del propio día de corte. El resultado es el cambio de la tasación publicada entre el corte y 12 meses después. Se conserva la identidad del jugador.

Los resultados de un corte anterior están disponibles para entrenar desde el día en que terminan sus 12 meses. Al validar enero o julio se usa esa regla aunque las ventanas de observación de un jugador se superpongan. Los cortes de diciembre son pruebas externas al calendario de entrenamiento y a la selección de modelos.

El rendimiento incluye minutos, partidos, nota, precisión de pase, duelos, y métricas de ataque, defensa y portería. Las tasas por 90 minutos requieren cobertura suficiente del indicador. Los goles se excluyen para arqueros y las atajadas y goles evitados se reservan para esa posición. Los jugadores sin partidos enlazados conservan rendimiento ausente.

La corrida del 5 de diciembre de 2026 usó 41.449 observaciones de entrenamiento de 11.819 jugadores. 14.512 observaciones históricas y 5.902 de los 6.911 candidatos actuales tienen partidos enlazados. La proporción histórica es menor, en especial en los cortes europeos más antiguos. Las ventanas ecuatorianas de enero y julio de 2022 y 2023 quedaron fuera por cobertura de apariciones insuficiente. La cobertura por liga y corte consta en `artifacts/scouting-current/current_summary.json`.

## Ablación de edad y rendimiento

`python scripts/audit_scouting_magnitude.py` compara edades, rendimiento y objetivos en las mismas filas y fechas. Los candidatos se entrenan con cortes de enero y julio cuyo horizonte ya terminó. Los resultados de diciembre se reservan para evaluación. El informe contiene errores en magnitud y euros, precisión promedio para ordenar subidas fuertes y recuentos de subidas realmente detectadas.

En diciembre de 2024, el regresor central obtuvo AP de 0,406 para las subidas de al menos 50%. Al quitar la edad, la AP quedó en 0,362. Al quitar el rendimiento, quedó en 0,389. El candidato con error cuadrático sobre retornos logarítmicos y recorte del 2% superior del objetivo detectó 198 subidas globales de al menos 50% entre 361 jugadores estimados por encima de ese umbral. En Chile detectó 10 entre 53, con un aumento del error medio del cambio de 27,5 a 37,3 puntos porcentuales. Las predicciones vigentes publicadas corresponden al estimador central.
