# Contrato de datos

Deja aquí los CSV UTF-8. Los IDs son cadenas estables y deben coincidir entre archivos, incluso si el jugador cambia de club. Usa fechas ISO `AAAA-MM-DD` y valoraciones en euros.

| Archivo | Columnas obligatorias | Una fila por |
| --- | --- | --- |
| `players.csv` | `player_id,name,birth_date,position` | Identidad de futbolista. `position` es su posición principal estable. |
| `matches.csv` | `player_id,match_id,date,league,team,minutes,goals,assists,shots,key_passes,interceptions,saves` | Aparición en un partido. Liga y equipo corresponden a esa fecha. La columna opcional `match_position` contiene la posición observada en ese partido. |
| `valuations.csv` | `player_id,date,value_eur` | Valor publicado en una fecha por una fuente consistente. |
| `coverage.csv` | `player_id,covered_through` | Última fecha hasta la cual está cubierto y verificado el historial íntegro del jugador. Opcional para inferencia. |

Conciliar los IDs de Transfermarkt y SofaScore es un paso previo. Usa un ID canónico y conserva fuera del dataset la correspondencia con cada proveedor. Solo incorpora estadísticas con definiciones comparables entre ligas. Escribe cero cuando la fuente confirma que hubo cero eventos. Deja tiros, pases clave, intercepciones y atajadas en blanco cuando no tengan cobertura. Sus tasas se calculan únicamente con minutos de apariciones que informan esa métrica. Minutos, goles y asistencias son obligatorios en esta versión. Si la posición disponible refleja un cambio posterior al corte histórico, usa una categoría estable documentada o prepara una fuente histórica de posiciones para evitar fuga.

`coverage.csv` certifica el historial completo desde su primera valoración registrada hasta la fecha indicada. El máximo de fechas observado para una liga o para otro jugador no basta. El importador del snapshot usa la última valoración registrada de cada jugador como evidencia de seguimiento, cuya limitación se documenta en [la ficha del snapshot](../docs/snapshot.md). Puedes mantener una fila de valoración vigente como etiqueta estable aunque su valor no haya cambiado, siempre que el historial confirme cobertura y la revisión anterior no sea demasiado antigua. Una ausencia de cobertura produce un target vacío.

Usa fuentes y exportaciones autorizadas para entrenamiento. Los CSV y los artefactos quedan excluidos de Git.
