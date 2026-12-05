# Qué explica el cero en claves y cómo responde la memoria al cambiar el hecho

Ejecutamos la calibración, la comparación de lectores y el piloto temporal acordados en el [dictamen](CONSEJO_INVESTIGACION.md). El hallazgo más claro se obtiene sin cambiar el formato almacenado: **un lector especializado sí recuperó valores completos de los vectores globales en los que Qwen fallaba**. El resultado depende de la información auxiliar que recibe ese lector y de su presupuesto por consulta.

## Mismo vector, distintos lectores

Se prefijaron doce sujetos del flujo ya publicado, que dan veinte consultas con evidencia en las representaciones canónicas. Ocho respuestas empiezan por cero. La tabla muestra aciertos exactos sobre los mismos objetivos de cada fila. Las cuatro lecturas de JEPA con el valor primero pertenecen al subconjunto escrito realmente por ese codificador después de la migración. El JEPA canónico completo se reconstruyó a partir de los registros del flujo.

| Representación | Qwen + proyector | Sonda directa por dígito | Ediciones fijas, 64 hipótesis | Corrección aprendida, 64 | Diccionario de 10.000 |
|---|---:|---:|---:|---:|---:|
| MPNet canónico | 0/20 | 0/20 | 1/20 | 14/20 | 20/20 |
| JEPA canónico | 0/20 | 0/20 | 2/20 | 12/20 | 20/20 |
| JEPA archivado con valor primero | 0/4 | 0/4 | 0/4 | 3/4 | 4/4 |

El diccionario recibió el nombre del sujeto, la plantilla de escritura, el codificador y el dominio de cuatro dígitos. En los 30 bancos examinados, cada uno de los 10.000 candidatos tuvo un payload BF16 distinto. También separó `0739` de `0793` para el mismo sujeto en ambos codificadores. Para algunos objetivos la recodificación en otro lote no reprodujo el vector byte a byte; el candidato correcto siguió teniendo la mayor similitud. Los bancos individuales tardaron una mediana de 9,12 s en MPNet, 11,70 s en JEPA canónico y 12,50 s en JEPA con valor primero. Al repetir Qwen sobre MPNet se reprodujeron 18/20 cadenas históricas y ningún acierto en ambas ejecuciones. [Resultados y costes del diccionario](GLOBAL_INVERSION.md)

El corrector aprende de diferencias entre la representación objetivo y la de una hipótesis; vuelve a codificar propuestas y sólo conserva hasta 64 candidatos puntuados por lectura. Los controles usan la misma evidencia. Esta configuración evalúa la corrección iterativa en datos sintéticos y difiere del sistema publicado de Vec2Text. El resultado del diccionario demuestra que existía suficiente información para identificar estos valores en el catálogo conocido. El contraste con Qwen aún incluye conjuntamente el proyector, el entrenamiento y el procedimiento de generación. [Método y predicciones iterativas](ITERATIVE_INVERSION.md) · [Vec2Text](https://aclanthology.org/2023.emnlp-main.765/)

## Al ocultar la redacción de escritura

Se congeló una segunda población de 64 sujetos con valores inéditos, la mitad con cero inicial. Cada valor se escribió de tres formas reservadas; el lector sólo pudo generar hipótesis con la plantilla canónica aprendida. Con 64 hipótesis, el corrector MPNet acertó **4/192**, frente a **1/192** con ediciones fijas. La diferencia pareada por sujeto fue de 1,56 puntos (intervalo del 95 % de 0,00 a 3,65). JEPA obtuvo **1/192** con ambos métodos. Los datos no alcanzan la mejora mínima de diez puntos acordada. El resultado cubre estas tres redacciones, estos sujetos y este presupuesto. [Resultados MPNet](../results/iterative_inversion/heldout-mpnet-report.json) · [Resultados JEPA](../results/iterative_inversion/heldout-jepa-report.json)

Un control posterior mantuvo **los mismos 64 sujetos y los mismos valores** y cambió únicamente la escritura a la plantilla canónica. MPNet recuperó entonces 41/64 y JEPA 28/64 con el corrector. Frente a la media de las tres redacciones reservadas, la diferencia fue de 61,98 puntos para MPNet (intervalo del 95 % de 50,00 a 73,96) y 43,23 para JEPA (31,25 a 55,73). La dependencia de la redacción también se observa al controlar la población. Este control posterior no modifica el criterio de promoción ni su resultado. [MPNet](../results/iterative_inversion/posthoc-canonical-mpnet-report.json) · [JEPA](../results/iterative_inversion/posthoc-canonical-jepa-report.json)

![Exactitud de los lectores globales con los mismos sujetos y valores, con 16, 32 y 64 hipótesis](../results/iterative_inversion/reader-budget.png)

## Decisión sobre el alineamiento

En un diagnóstico adicional de números de catálogo, entrenamos lectores lineales y no lineales sobre un solo vector global con hasta 4.096 sujetos de aprendizaje. La mejor lectura nativa en redacción canónica recuperó las dos versiones para 19/64 sujetos (MPNet lineal). Ese lector recuperó ambas versiones para 0/64 en cada una de las dos redacciones reservadas. Con JEPA, ninguna combinación recuperó ambas versiones de un sujeto. El requisito propuesto era al menos 90 % por redacción. Por eso no ampliamos el entrenamiento de codificadores para probar transferencia de claves.

En colores sí fue posible separar parcialmente los efectos con resultados ya archivados. Manteniendo 300 anclas y el lector, la vista manual natural recuperó ambas versiones para 34/120 sujetos y la seleccionada para 32/120; ambas obtenían 0/120 sin mapa. Esta comparación respalda una recuperación parcial por el mapa. La ventaja estimada de seleccionar la vista fue −1,67 puntos, con intervalo pareado del 95 % de −6,67 a +2,50. [Prueba nativa y comparación factorial](NATIVE_GATE.md)

## Ensayo externo OAKS-B

Se reservaron ocho cronologías para evaluar 32 preguntas, cuatro por flujo, en cuatro momentos cada una. La muestra contiene preguntas sencillas, de recuento, de enlace entre hechos y de comparación. Los cambios están sobrerrepresentados por diseño. Cada brazo usa el mismo Qwen3-0.6B y el mismo recuperador de frases curadas. El lector latente usa el proyector MPNet entrenado en el experimento sintético; el híbrido suministra el mejor registro como texto y los demás como vectores. Esta es una evaluación de transferencia de ese lector concreto.

El primer prompt acertó 2/15 ubicaciones con evidencia suficiente y se detuvo antes del test. En una enmienda separada, el prompt E2 acertó 15/15 en selección y 14/14 con eventos nuevos de desarrollo. Sólo entonces se ejecutaron las 128 consultas reservadas por cada uno de los cuatro brazos. Para 18/32 cambios, el lector recibe la misma pregunta y la misma evidencia antes y después, mientras los conjuntos de respuestas aceptadas son disjuntos. Ningún lector determinista con esas entradas puede resolver ambos lados de esos 18 cambios. [Protocolo](OAKS_PILOT_PROTOCOL.md) · [Enmienda](OAKS_PROMPT_AMENDMENT.md) · [Inspección de evidencia](OAKS_SUPPORT_AUDIT.md)

| Entrada de Qwen | Aciertos en el panel | Primera pregunta tras un cambio | Valor obsoleto tras el cambio | Acierto antes y después |
|---|---:|---:|---:|---:|
| Texto recuperado | 26/128 | 8/32 | 5/32 | 1/32 |
| Vectores | 16/128 | 3/32 | 9/32 | 0/32 |
| Híbrido | 16/128 | 4/32 | 5/32 | 0/32 |
| Sin evidencia | 16/128 | 4/32 | 7/32 | 0/32 |

El control que arrastra la respuesta textual anterior también dio 8/32 aciertos tras un cambio y repitió siete valores obsoletos. La diferencia primaria híbrido menos texto en cambios fue −12,5 puntos (intervalo del 95 % por flujo de −21,88 a −3,13). La latencia p95 incluyendo recuperación fue 2,73 s con texto, 3,58 s con vector y 3,07 s en el híbrido, a batch uno. El tiempo medio con ingesta amortizada fue 1,55 s para texto, 1,55 s para vectores y 1,67 s para el híbrido. Ninguna vía latente cumplió el objetivo de coste y exactitud frente a texto en este panel. El 14/14 de calibración sólo comprueba que Qwen contesta ubicaciones sencillas cuando ya tiene la frase adecuada. [Resultados OAKS y controles](OAKS_PILOT.md) · [Acierto pareado por transición](../results/oaks_pilot/transition-audit.json)
