# Diseño del modelo

## Observación y etiqueta

La unidad es un jugador en una fecha de corte. El mismo jugador puede aparecer varias veces con un solo ID. La primera evaluación propone cortes semestrales, elegidos antes de mirar las métricas del conjunto de prueba.

Cada corte usa datos publicados hasta el final de ese día. El valor objetivo es la última valoración vigente al final del horizonte, por defecto seis meses después. La etiqueta es positiva cuando el crecimiento alcanza el umbral, por defecto 25%. Si falta cobertura confirmada hasta el horizonte o el valor vigente supera la antigüedad permitida, el objetivo queda vacío. El límite de antigüedad también se aplica al valor inicial y se configura con `--max-value-age`.

## Variables

El universo son futbolistas con minutos jugados en los últimos 180 días y una valoración vigente. Se utiliza edad al corte, posición, liga de la última aparición, valor, tendencia de valoración y su antigüedad. El rendimiento usa ventanas de 90 y 180 días con minutos, partidos y estadísticas por 90. Una ventana sin minutos conserva los conteos en cero y sus tasas como ausentes. El identificador, el nombre y el club se muestran en el ranking y quedan fuera del modelo.

## Evaluación y uso

Entrenamiento y prueba se separan por tiempo. Se purgan los ejemplos de entrenamiento cuyo horizonte alcanza o supera la primera fecha de prueba. Se compara el ranking por tendencia reciente con dos clasificadores de boosting, uno de mercado y otro con rendimiento. El modelo combinado alimenta el ranking y una regresión sobre el cambio logarítmico estima la variación de valor. La estimación en euros es una predicción puntual, sin intervalo de incertidumbre.

`metrics.json` reporta precisión promedio, prevalencia, precisión media por fecha entre los primeros K y Brier para las probabilidades. También compara el error en euros de la regresión con un pronóstico de valor sin cambios. La prueba cronológica permite que un jugador conocido aparezca en ambos períodos. Evaluar generalización a una liga completa o a jugadores reservados es un experimento posterior. El informe cuenta los jugadores nuevos del tramo de prueba.

Para comparar otro horizonte o umbral, reconstruye el dataset y conserva un período de prueba final separado para evaluar la decisión. Los modelos de `joblib` deben cargarse solo desde artefactos de confianza.
