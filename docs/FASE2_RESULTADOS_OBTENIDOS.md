# Resultados de la fase 2

La lectura directa de colores tras el cambio JEPA → MPNet superó el criterio del consejo con las tres semillas. La ventaja media sobre el control con vectores permutados fue de **78,52 puntos porcentuales** en 256 sujetos adicionales, con un intervalo de confianza del 95 % de 73,70 a 83,33 puntos. El ensayo suministró el registro correcto a cada pregunta. [Resultados del lector](../results/phase2/reader.json) · [Auditoría estadística](../results/phase2/audit.json)

| Ensayo | Resultado observado | Decisión |
|---|---|---|
| Geometría de JEPA | El blanqueo elevó el rango efectivo de 1,96 a 7,99 y el solapamiento de vecinos del 38,40 % al 46,52 %. | El objetivo era rango 25 y una mejora de 10 puntos. JEPA quedó como prueba de estrés. |
| Lectura de colores | En los 256 sujetos adicionales hubo 235, 232 y 235 aciertos, frente a 33 en cada control permutado y 251 con MPNet nativo. | Las tres semillas superaron los umbrales de 192/256 y 28/40 en los dos paneles. |
| Migración general | Con hasta 50 anclas, el mejor R@5 fue 82,10 % de MPNet a MiniLM y 62,11 % en el sentido inverso. | Ninguna configuración cumplió simultáneamente la retención exigida y la ventaja de 15 puntos frente al control de regresión. |
| Memoria temporal | En el flujo limpio se resolvieron todos los reemplazos y consultas de dos saltos. Con un 10 % de omisiones, los dos saltos bajaron a 607/768 (79,04 %). | El flujo limpio superó el criterio. Con omisiones quedó por debajo del 80 % exigido en dos saltos. |
| OAKS-B | El intérprete textual acertó 82/128, frente a 26/128 del RAG histórico. En el subconjunto de comparaciones obtuvo 6/32 frente a 8/32. | La mejora agregada es exploratoria. Al implementar el intérprete se inspeccionaron las formas de las preguntas y cambió también el lector. |
| Hardware y Q-CAM | El oráculo cumplió el umbral de latencia en 16 de 45 configuraciones. Q-CAM obtuvo 141, 103 y 56 aciertos de 512 en construcciones reservadas. | El hardware permitió probar el adaptador. Q-CAM quedó por debajo de los 410/512 exigidos en cada semilla. |
| Caché KV en LongStream | En 768 consultas, el p95 fue de 1,455 s con caché y 0,905 s con texto completo. Ambos obtuvieron cero respuestas exactas. | El cociente de latencia fue 1,607 frente al máximo de 0,65. La exactitud nula del lector de referencia impide estimar la fracción de calidad retenida. |

Los criterios de avance dejaron fuera de esta campaña el entrenamiento largo de Q-CAM, el modelo de 1,7B y la evaluación externa en LongMemEval-S. Las cifras de migración y ruido corresponden a bancos sintéticos. Las de latencia corresponden a una estación Windows compartida. [Informe con métodos y resultados por semilla](PHASE2_EXECUTION_ES.md) · [Mediciones de caché KV](../results/phase2/kv.json)
