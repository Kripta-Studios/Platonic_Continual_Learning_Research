# Ejecución de la Fase 2

## Codificadores y lectura directa

Los tres checkpoints locales procesaron una entrada de 512 tokens. La prueba comparó los vectores de una frase corta y una entrada larga, primero por separado y después en el mismo lote con relleno. El límite predeterminado para reproducir los experimentos anteriores sigue siendo 64.

El diagnóstico geométrico usó 384 sujetos de ajuste, 128 de selección y 256 de evaluación. En FP32, el rango efectivo de JEPA pasó de 1,96 a 7,99 y el solapamiento con MPNet pasó del 38,40 % al 46,52 %. En BF16 el rango final fue 8,03. El consejo exigía rango 25 y una mejora de diez puntos. Se aplica la bifurcación que usa MPNet y MiniLM como comparación principal y JEPA como prueba de estrés. [Mediciones geométricas](../results/phase2/geometry.json)

Con 300 anclas de color, el mapa JEPA→MPNet ajustado tras el blanqueo y su transformación inversa permitió reutilizar el proyector MPNet y el decodificador Qwen congelados. La unidad de evaluación adicional fue el sujeto. Las 256 identidades adicionales son distintas de las identidades de la prueba histórica y de las anclas.

| Semilla del ajuste | Panel histórico | Sujetos adicionales | Control con vectores permutados, panel adicional |
|---|---:|---:|---:|
| 7 | 38/40 | 235/256 | 33/256 |
| 17 | 37/40 | 232/256 | 33/256 |
| 29 | 35/40 | 235/256 | 33/256 |
| MPNet nativo | 40/40 | 251/256 | — |

Las tres semillas usan las mismas preguntas. El umbral del consejo era 28/40 y 192/256. La prueba usa un registro oráculo por pregunta y se limita a colores. [Resultados y huellas del lector](../results/phase2/reader.json)

## Migración del índice

El banco incluye 10.000 documentos sintéticos con paráfrasis composicionales en inglés. BM25 alcanzó un R@10 del 0,13 % sobre las 768 consultas. Se conservaron los vectores de 9.744 documentos anteriores al cambio y se añadieron 256 escrituras con el codificador nuevo. Las métricas se desglosan entre 512 consultas sobre el índice anterior y las 256 escrituras posteriores. Los 1.024 conceptos de calibración se excluyeron del banco. Los pares lingüísticos se construyen mediante vocabularios y plantillas fijos, lo que limita la generalización a consultas naturales. [Celdas de migración](../results/phase2/migration.json) · [Control de regresión con prior identidad](../results/phase2/migration-legacy.json)

| Dirección del cambio (consulta → índice) | Mejor R@5 con hasta 50 anclas | R@5 nativo del índice |
|---|---:|---:|
| MPNet → MiniLM | 82,10 % | 77,54 % |
| MiniLM → MPNet | 62,11 % | 83,20 % |
| MPNet → JEPA | 11,85 % | 65,23 % |
| JEPA → MPNet | 49,28 % | 83,20 % |

Cada máximo permite escoger el método a posteriori y representa una cota optimista. Ninguna configuración alcanzó a la vez la retención exigida y la ventaja de 15 puntos frente al control de regresión correspondiente. Se probaron las seis direcciones, el control PCA-384 en ambos sentidos, corrección CSLS y el producto interno blanqueado con norma por documento en dos bytes. También se ejecutó el control sin anclas sobre 50.000 preguntas distintas de QQP disponibles en la caché local, con agrupación, asignación cuadrática e iteraciones de Procrustes. Ese experimento tardó 351 segundos. La descarga de LongMemEval-S queda condicionada al éxito de migración y evaluación temporal. [Producto interno blanqueado](../results/phase2/migration-whitened.json) · [Migración sin anclas](../results/phase2/unpaired.json)

En los 256 sujetos adicionales de la lectura de colores, la ventaja media sobre el control permutado fue de 78,52 puntos, con intervalo bootstrap pareado del 95 % de 73,70 a 83,33 puntos. El remuestreo conserva las tres semillas de cada sujeto.

## Memoria temporal textual

La referencia bitemporal recibe frases con alias y conserva la fecha efectiva y la de observación. Evalúa consultas directas, saltos entre relaciones, recuentos y comparaciones en 256 mundos. El escenario de ruido elimina extracciones con probabilidades del 10 % o el 25 %. Este ensayo mide omisiones. Los errores que introducen un valor incorrecto constituyen una perturbación distinta.

Con el flujo limpio se resolvieron los 256 reemplazos y los 256 saltos dobles en cada semilla. Con el 10 % de omisiones, los aciertos agregados fueron 679/768 en reemplazos y 607/768 en dos saltos. Con el 25 %, bajaron a 565/768 y 415/768. En la prueba adicional de abstención se comparó la probabilidad del candidato con evidencia textual y sin ella bajo el mismo decodificador. Con el 25 % de omisiones se aceptaron 104 respuestas falsas entre 1.536 consultas sin respuesta. Los datos distinguen sujeto, modificación, semilla y momento de consulta. [Predicciones del flujo](../results/phase2/stream-paired.jsonl.gz) · [Abstención](../results/phase2/support.json)

En las 128 preguntas del manifiesto OAKS-B, el intérprete textual de eventos acertó 82 y la referencia RAG publicada acertó 26. El diferencial observado fue de 43,75 puntos. La comparación incluye un cambio de lector y de representación del historial. Se inspeccionaron las formas de las preguntas al implementar el intérprete, de modo que esta repetición del panel es exploratoria. Destaca una pérdida en comparaciones, con 6/32 frente a 8/32. La muestra ciega de cambios simples con testigo en el mismo fragmento contiene tres casos, de los que se acertaron dos.

El recuento en los ocho flujos reprodujo las 688 frases curadas y las 871 coincidencias de las expresiones regulares sobre los fragmentos originales. Normalizar saltos de línea y segmentar las frases da 997 coincidencias candidatas. Sobre el seguimiento simple se reprodujeron 2.606/3.767 aciertos y 292/446 en cambios. Las coincidencias incluyen texto narrativo y pueden contener falsos positivos. [Auditoría y respuestas individuales](../results/phase2/oaks.json)

Una segunda intervención conservó las frases y atribuyó parte de sus eventos a otra entidad del mismo mundo. Con el 10 % de atribuciones erróneas, la referencia textual resolvió 623/768 saltos dobles y se abstuvo correctamente en 616/768 preguntas sobre una relación desconocida. Con el 25 %, obtuvo 457/768 y 513/768 respectivamente. Esto mide una degradación que el ensayo de omisiones ocultaba: una afirmación mal atribuida puede crear evidencia aparente para una relación que nunca existió. [Ensayo de atribuciones erróneas](../results/phase2/stream-misbinding.json)

## Coste del lector congelado

Se midieron 45 combinaciones de longitud de evidencia (512 a 8.192), lote (1, 4 y 8) y longitud de salida (4, 16 y 64). Se usaron SDPA, caché KV estática y reproducción del paso de decodificación con CUDA Graphs. Cada medición incluye cinco repeticiones tras el calentamiento. Dieciséis configuraciones cumplieron el umbral de latencia de 0,55. La seleccionada, con 2.048 tokens, lote de 4 y salida de 4, dio una razón p95 de 0,160. La prueba de gradientes con estados de 128 dimensiones reservó 1.306.525.696 bytes. Este resultado mide el coste del oráculo ideal con pesos ya cargados. El p95 de cinco observaciones tiene alta incertidumbre. [Curva y tiempos individuales](../results/phase2/hardware.json) · [Prueba de memoria](../results/phase2/hardware-gate.json)

![Cociente de latencia p95 en las 45 combinaciones de tamaño de lote, entrada y salida](../results/phase2/hardware-frontier.png)

Las mediciones proceden de una estación Windows de uso compartido. Dos mediciones preliminares con decodificación paso a paso se interrumpieron antes de cubrir la rejilla. Una primera ejecución con CUDA Graphs retuvo una dirección de memoria después de liberarse el tensor de posiciones. Una prueba independiente detectó la divergencia en los tokens generados. Se corrigió la vida útil del tensor y se repitió la rejilla con una comprobación de paridad de 12 tokens frente a la generación estándar. Las predicciones de colores y Q-CAM usaron directamente la generación estándar.

La etiqueta OOM describe esta implementación con el límite de reserva de 7,5 GiB y las cachés del oráculo y del texto residentes a la vez para alternar las mediciones.

## Q-CAM en construcciones reservadas

Se entrenó exclusivamente el adaptador de 15.070.720 parámetros durante 200 actualizaciones por semilla. Cada registro aportó estados contextuales MPNet comprimidos a 128 dimensiones. El adaptador condicionó 16 posiciones blandas a la pregunta. El máximo de memoria reservada durante el entrenamiento fue de 1.608.515.584 bytes. La huella del decodificador coincidió antes y después de las tres ejecuciones.

| Semilla | Exactas en redacción reservada, de 512 | Exactas con valores intercambiados, de 256 | Ambos miembros correctos, de 256 | Memoria permutada, de 512 |
|---|---:|---:|---:|---:|
| 7 | 141 | 75 | 2 | 96 |
| 17 | 103 | 57 | 1 | 86 |
| 29 | 56 | 32 | 0 | 56 |

El umbral exigía al menos 410 respuestas exactas entre las 512 y 218 entre las 256 intercambiadas en cada semilla. Ninguna lo alcanzó. El mismo decodificador con texto explícito obtuvo 256/512, lo que limita cuánto se puede atribuir a la compresión por sí sola. La sonda auxiliar con el fragmento bruto actual de OAKS acertó 0/8 en cada semilla. El resultado cerró el entrenamiento largo de Q-CAM y su ampliación a 1,7B en esta campaña. [Protocolo de la prueba](PHASE2_BINDING_PROTOCOL.md) · [Mediciones y controles](../results/phase2/binding-gate.json)

## Reutilización de caché KV en LongStream

Se comparó la lectura del texto completo con una caché de bloques independientes de 128 tokens. Cada pregunta requiere seguir dos relaciones después de una actualización. Los dos métodos recibieron el mismo pasaje, con un objetivo de 1.024 tokens, y generaron 12 posiciones con Qwen3-0.6B. Se alternó el orden de los dos métodos entre preguntas. Antes de medir se comprobó que, para un solo bloque, la caché y el texto produjeran la misma respuesta que la generación estándar.

El tiempo por consulta incluye trasladar los bloques desde la memoria del sistema, aplicar las posiciones a las claves y recalcular las posiciones seleccionadas y el tramo final. El tiempo de construir la caché se mide aparte. Las tres semillas cambian los distractores de las mismas 256 preguntas. [Protocolo de la comparación](PHASE2_BINDING_PROTOCOL.md)

Ambos métodos obtuvieron **0/768 respuestas exactas**. Con el criterio exploratorio de buscar el nombre esperado en cualquier parte de la salida, apareció en 12 respuestas de la caché y en ninguna del texto completo. La puntuación de referencia impide estimar una proporción informativa de exactitud retenida. El p95 fue de **1,455 s con caché y 0,905 s con texto completo**. El cociente observado, 1,607, excedió el máximo de 0,65. Crear la caché costó en promedio 0,551 s por pasaje, con un máximo de 84,0 MiB por pasaje y un tamaño agregado de 20.037 veces el texto UTF-8. Reutilizarla tampoco ahorró tiempo medio por consulta en esta configuración. [Resultados de KV](../results/phase2/kv.json) · [Respuestas y tiempos por consulta](../results/phase2/kv-paired.jsonl.gz)

## Conclusión de la campaña

La lectura directa de colores superó su umbral en las tres semillas. La migración general entre codificadores y la asociación de valores a sujetos con Q-CAM quedaron por debajo de sus criterios. El motor temporal alcanzó los objetivos con entradas limpias. Con un 10 % de omisiones, la exactitud de dos saltos bajó al 79,04 %, frente al 80 % exigido. Por las reglas del consejo, la campaña termina con las mediciones locales. El entrenamiento largo de Q-CAM, el modelo de 1,7B y la evaluación externa en LongMemEval-S quedaron sin ejecutar. Los ensayos delimitan estos modelos, tareas y condiciones de hardware. [Auditoría reproducible](../results/phase2/audit.json)

## Reproducción local

Desde la raíz del proyecto, con los checkpoints descritos en [el inventario](RUNTIME.md) y el entorno de Python del estudio:

```powershell
$env:HF_HUB_OFFLINE = '1'
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path
& $py -m pytest -q
& $py -m pcl.phase2_geometry --out results/phase2/geometry.json
& $py -m pcl.migration --out results/phase2
& $py -m pcl.migration --out results/phase2 --legacy-control
& $py -m pcl.migration --out results/phase2 --whitened-metric
& $py -m pcl.migration --out results/phase2 --geodesic
& $py -m pcl.unpaired_migration --folder results/phase2
& $py -m pcl.migration_reader --out results/phase2
& $py -m pcl.stream_v2 --out results/phase2
& $py -m pcl.stream_v2 --out results/phase2 --noise-kind misbinding
& $py -m pcl.support_gate --out results/phase2
& $py -m pcl.oaks_phase2 --out results/phase2
& $py -m pcl.breakeven --out results/phase2
& $py -m pcl.hardware_gate --folder results/phase2
$hwPass = (Get-Content -Raw results/phase2/hardware-gate.json | ConvertFrom-Json).pass
if ($hwPass) { & $py -m pcl.qcam --folder results/phase2 }
if (-not $hwPass -or -not (Get-Content -Raw results/phase2/binding-gate.json | ConvertFrom-Json).pass) {
    & $py -m pcl.kv_fallback --folder results/phase2
}
& $py scripts/verify_phase2.py
& '..\Infraestructure_Projects\.venv\Scripts\python.exe' scripts/plot_phase2_hardware.py
& $py scripts/lock_phase2.py
& $py scripts/verify_results.py
```
