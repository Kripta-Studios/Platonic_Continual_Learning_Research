# Fase 3 · Enmienda pre-GPU al diagnóstico JEPA

Esta enmienda se adopta tras la Etapa 3.0A y antes de iniciar la Etapa 3.0B. Se conservan los umbrales registrados y se precisa qué etapas dependen de cada resultado.

| Puerta | Evidencia CPU de 3.0A | Decisión |
| --- | --- | --- |
| `G-DIAG-JEPA` | Con `r=58`, `variance_ratio = 2.1520 > 2.0`. El diagnóstico conserva `passed: false`. | FAIL. Se cierra definitivamente el blanqueo de `text_jepa`, con 0,00 GPU-hr adicionales para blanqueo JEPA. En Fase 3 solo participa como brazo de estrés con `zero_prior_ridge` sin blanqueo. |
| `G-DIAG-DATA` | Replay de Fase 2 con paridad en 672/672 valores. La auditoría de PAWS-Wiki identifica 2.228 clústeres positivos y 0 fugas con QQP. | PASS. La paridad del replay y la auditoría PAWS son conjuntamente la puerta de datos bloqueante para iniciar la Etapa 3.0B. |

El cierre del blanqueo aplica la decisión registrada en la [línea 207 del plan de migración y lectura](FASE3_PLAN_MIGRACION_Y_LECTURA.md#L207). La auditoría conserva el diagnóstico JEPA completo junto a los indicadores `jepa_whitening_pass` y `data_pass`.

El Resultado `0.3` de `E-P3-1` (`G-READER-0.target_decoder` nulo) bloquea únicamente las Etapas 3.2 y 3.3B de Q-CAM v2. Las Etapas 3.1A (migración y lectura) y 3.1B (memoria temporal y extracción) siguen sus propias puertas. La Etapa 3.3A sigue condicionada a la aprobación de `G-TEMP-v3` y `G-EXTRACT-v3`.
