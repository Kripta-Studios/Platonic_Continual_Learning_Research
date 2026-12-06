# Fase 3 · Enmienda térmica de G-SYS-0

Esta enmienda se adopta después de medir el Flujo 1 de la Etapa 3.0B y antes de ejecutar el lector del Flujo 2. El informe del commit `1235e761` registra **`G-SYS-0 = false`**. La puerta estricta exige que las 12 celdas cumplan `thermal_ratio <= 1,15`. Lo cumplen 8 de 12. La deriva de cada celda es el máximo, entre los brazos oráculo y texto, del cociente entre las medianas de latencia de extremo a extremo de los ensayos 21–30 y 1–10. [Informe original](../results/phase3/sys0-breakeven.json)

SHA-256 del informe de Flujo 1: `09ae43289be11bb52925d8b1c72f4648111cfecd7a08c3931340c82260d70488`.

| Modelo | Paridad térmica | Pico de VRAM reservada / tope (GiB) | Deriva en B=4, L=2048, T=4 | p95 oráculo / texto en esa celda |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B (`qwen`) | 6/6 | 5,072 / 7,5 | 1,123 | 0,155 |
| Qwen3-1.7B (`qwen17`) | 2/6 | 7,203 / 8,0 | 1,135 | 0,118 |

Las cifras de la tabla están redondeadas. Las cuatro infracciones corresponden a deriva térmica sostenida del portátil con `qwen17` y `B=1`. Por par `(L,T)`, las derivas fueron 1,166 en (300,4), 1,177 en (1024,16), 1,193 en (2048,4) y 1,352 en (2048,16). **Queda cerrada cualquier afirmación de latencia para Qwen3-1.7B con B=1 en este portátil**, incluida la quinta celda B=1, cuyo cociente p95 fue 0,886 y excedió el tope de 0,55.

## Puerta de integridad para exactitud

El verificador deriva `hardware_integrity_pass` de la misma evidencia. Exige simultáneamente paridad eager/grafo de 12/12 tokens en cada modelo, las 12 celdas dentro de sus topes de VRAM, orden A/B equilibrado y trazas verificadas en todas las celdas. Además, cada modelo debe tener `ghw_pass == true` respaldado por al menos una celda con `passes == true` que satisfaga conjuntamente el límite térmico de 1,15, el de VRAM y el cociente p95 oráculo/texto de 0,55. Ambos modelos cumplen los criterios. La auditoría refleja las dos decisiones como `"G-SYS-0": false` y `"G-SYS-0-integrity": true`.

La integridad admite el experimento de exactitud `E-P3-1` (`G-READER-0`, hasta 0,50 GPU-hr). También satisface el requisito de hardware para la exactitud de 3.1A, 3.1B, 3.2 y 3.3A. Cada etapa conserva sus demás prerrequisitos. En particular, 3.2 requiere un decodificador objetivo seleccionado por el lector con `target_decoder_ghw_pass == true`. El resultado 0.3 cierra 3.2 y 3.3B. La admisión a 3.3A depende además de `G-TEMP-v3` y `G-EXTRACT-v3`. [Protocolo de decisiones](FASE3_PROTOCOLO_PRUEBAS_Y_DECISIONES.md) · [Enmienda diagnóstica](FASE3_ENMIENDA_DIAG_JEPA.md)

## Alcance de la latencia en 3.3B

Una futura prueba de latencia de 3.3B (`E-P3-3`) exige que 3.2 apruebe los regímenes A y B en las tres semillas registradas. Para el decodificador seleccionado solo se admite la configuración exacta cuyo registro tenga `passes == true`. En el informe de referencia, el único punto admisible en cada modelo es **B=4, L=2048, T=4**. El límite `thermal_ratio <= 1,15` se aplica sin redondeo. [Plan de compresión y lector](FASE3_PLAN_COMPRESION_Y_LECTOR.md)

El tiempo medido cubre cuatro pasos de salida. Si una respuesta directa requiere más pasos, la exactitud se evalúa con su límite de generación original fuera del intervalo cronometrado. Si el lector seleccionado necesita `thinking=true`, la comparación de latencia de 3.3B queda cerrada porque el punto aprobado no cubre esa generación.
