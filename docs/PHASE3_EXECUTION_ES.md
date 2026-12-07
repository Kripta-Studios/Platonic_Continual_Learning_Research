# Fase 3 · Ejecución y auditoría confirmatoria

**La campaña cierra en Rama D.** La transferencia entre codificadores incumplió los criterios de retención. El controlador bitemporal se abstuvo en las 55.296 consultas primarias. El lector con texto completo alcanzó 512/512 en asociación de colores con Qwen3-0.6B y razonamiento activado, pero obtuvo 0/256 en cada longitud de LongStream con esa configuración. El cierre 3.4 consistió en volver a puntuar y sellar las observaciones en CPU, con 0,00 GPU-hr. [Auditoría](../results/phase3/audit.json) · [Reglas de decisión, §4.3](FASE3_PROTOCOLO_PRUEBAS_Y_DECISIONES.md)

## 3.0A y 3.0B · Diagnóstico, hardware y lector oráculo

En CPU, el blanqueo JEPA ajustado sobre 384 ejemplos alcanzó el rango máximo de 58. El cociente de varianzas prueba/ajuste fue 2,152029 frente al techo de 2,0. La enmienda pre-GPU cerró el blanqueo y restringió JEPA al papel de estrés. El replay de los tensores de Fase 2 reprodujo 672/672 valores con error absoluto máximo cero. PAWS aportó 2.228 clústeres positivos, con 1.024 para calibración, 512 para consultas anteriores al cambio, 256 para escrituras posteriores y 436 en reserva. Se detectaron cero solapamientos con QQP. Estas dos últimas comprobaciones habilitaron la puerta de datos. [Diagnóstico JEPA](../results/phase3/diag-jepa.json) · [Replay](../results/phase3/diag-migration-replay.json) · [Inventario PAWS](../results/phase3/paws-audit.json) · [Enmienda JEPA](FASE3_ENMIENDA_DIAG_JEPA.md)

En G-SYS-0 se midieron seis combinaciones de lote, contexto y salida por modelo, con caché única, 30 ensayos A/B por celda y orden de brazos contrabalanceado. La prueba térmica comparó las medianas de los últimos diez y primeros diez ensayos. Cumplieron el límite de 1,15 las seis celdas de 0.6B y dos de las seis de 1.7B. La puerta térmica estricta falló. La enmienda posterior a esta medición y previa al lector permitió medir exactitud por la paridad de 12 tokens, las trazas completas y el cumplimiento de VRAM. Solo la celda con lote 4, contexto 2.048 y cuatro pasos pasó todos los criterios de latencia de ambos modelos. Sus razones p95 oráculo/texto fueron 0,154713 y 0,117569 y sus picos reservados, 5.446.303.744 y 7.734.296.576 bytes, respectivamente. [Mediciones y telemetría](../results/phase3/sys0-breakeven.json) · [Enmienda térmica](FASE3_ENMIENDA_SYS0_TERMAL.md)

E-P3-1 evaluó una sola realización por panel (semilla 17021 para los 256 pares de asociación con intercambio y 7 para LongStream), con coincidencia exacta tras normalizar espacios periféricos y mayúsculas. Cada celda de la tabla cuenta aciertos con todo el texto oráculo. Las condiciones vacías en asociación acertaron 0/512 (0.6B) y 43/512 (1.7B). En LongStream, la mejor lectura selectiva acertó 2/256 con 1.7B, modo directo y 300 tokens en cada longitud. El resultado 0.3 dejó sin decodificador objetivo las etapas 3.2 y 3.3B. [Celdas del lector](../results/phase3/reader0-ep31.json) · [Respuestas individuales](../results/phase3/reader0-ep31.jsonl.gz)

| Qwen3 | Razonamiento | Asociación, N=512 | LongStream-1024, N=256 | LongStream-2048, N=256 |
|---|---|---:|---:|---:|
| 0.6B | Desactivado | 412 | 0 | 0 |
| 0.6B | Activado | 512 | 0 | 0 |
| 1.7B | Desactivado | 509 | 0 | 1 |
| 1.7B | Activado | 502 | 0 | 0 |

## 3.1A · Migración con anclas y lectura acoplada

Los almacenes PAWS y factual tenían 10.000 documentos cada uno. En factual, BM25 alcanzó R@10 = 0,0013020833333333333. En los 1.024 clústeres de calibración PAWS se separaron 512 para ajuste y 512 para validación. En validación, los aciertos R@5 en las semillas 7, 17 y 29 fueron 288, 292 y 309 para Procrustes y 81, 73 y 79 para WIP. Se congeló Procrustes para A3. La auditoría reconstruye los rangos a partir de los identificadores recuperados y verifica 432 celdas, con 0, 5, 10, 50 o 300 anclas (104 celdas contienen el nivel adicional de 5) y puntuaciones por coseno y CSLS. [Selección previa](../results/phase3/migration-selection.json) · [Métricas de migración](../results/phase3/migration-v3.json) · [Panel factual](../results/phase3/factual/migration.json)

La tabla muestra los aciertos R@1 y R@5 en los 512 documentos consultados antes del cambio. En cada pareja de cifras la primera es R@1 y la segunda R@5. Se usa CSLS y ridge con prior cero, salvo en la fila de Procrustes. La columna de referencia da los aciertos nativos para las mismas semillas, en el mismo orden. Las 256 consultas posteriores a la escritura se informan por separado en el JSON de migración. [Rangos PAWS](../results/phase3/paws/migration-paired.jsonl.gz) · [Rangos factuales](../results/phase3/factual/migration-paired.jsonl.gz)

| Corpus | Origen → destino | Anclas / método | Semilla 7 | Semilla 17 | Semilla 29 | Nativo 7 · 17 · 29 |
|---|---|---|---:|---:|---:|---|
| PAWS | MPNet → MiniLM | 50 | 21/106 | 14/75 | 17/107 | 399/512 · 394/512 · 399/512 |
| PAWS | MPNet → MiniLM | 50, Procrustes | 24/88 | 21/88 | 20/106 | 399/512 · 394/512 · 399/512 |
| PAWS | MPNet → MiniLM | 300 | 243/459 | 239/452 | 249/433 | 399/512 · 394/512 · 399/512 |
| Factual | MPNet → MiniLM | 300 | 73/180 | 72/172 | 74/165 | 29/94 · 26/100 · 32/95 |
| PAWS | MiniLM → MPNet | 300 | 235/459 | 242/458 | 227/456 | 412/512 · 410/512 · 410/512 |
| Factual | MiniLM → MPNet | 300 | 45/114 | 51/114 | 42/110 | 98/222 · 101/227 · 88/212 |
| PAWS | JEPA → MPNet | 300, estrés | 94/272 | 81/264 | 78/262 | 412/512 · 410/512 · 410/512 |
| Factual | JEPA → MPNet | 300, estrés | 42/108 | 46/122 | 44/100 | 98/222 · 101/227 · 88/212 |

La admisión a Track B exigía R@1 ≥ 70 % a 300 anclas en ambos corpus. El mínimo entre corpus tras promediar semillas fue 14,2578125 % para MPNet → MiniLM, 8,984375 % para MiniLM → MPNet y 8,59375 % para JEPA → MPNet. Ninguna dirección habilitó el entrenamiento del lector acoplado. [Direcciones auditadas](../results/phase3/audit.json)

## Inferencia confirmatoria de migración

Para cada consulta se promedian las diferencias de sus tres semillas antes de remuestrear las 512 consultas pareadas. La tabla presenta diferencias en puntos porcentuales e IC percentiles del 95 % con 10.000 remuestreos (semilla de bootstrap 7051). En A1, A2 y A4 se resta al rendimiento observado la fracción exigida del nativo, respectivamente 85 %, 95 % y 85 %. En A3 se resta a Procrustes el ridge de referencia. Los valores p son bilaterales, centrados bajo la nula, con corrección finita. Para A1, A2 y A4 se toma el mayor p de sus componentes antes del ajuste secuencial Holm–Bonferroni sobre cuatro contrastes. Pasar una puerta de retención exige cumplir todos sus componentes. [Verificador de migración](../scripts/verify_phase3_migration.py) · [Resultados de los contrastes](../results/phase3/audit.json)

| Contraste | Corpus y métrica | Δ (pp) | IC 95 % (pp) | p del contraste | p Holm |
|---|---|---:|---|---:|---:|
| A1 | PAWS, R@1 | −62,578 | [−65,537 a −59,453] | 1/10.001 | 4/10.001 |
| A1 | PAWS, R@5 | −66,250 | [−68,398 a −64,036] | 1/10.001 | 4/10.001 |
| A2 | PAWS, R@1 | −26,133 | [−29,997 a −22,194] | 1/10.001 | 4/10.001 |
| A2 | PAWS, R@5 | −7,500 | [−9,583 a −5,482] | 1/10.001 | 4/10.001 |
| A2 | Factual, R@1 | +8,877 | [+5,921 a +11,930] | 1/10.001 | 4/10.001 |
| A2 | Factual, R@5 | +15,785 | [+12,064 a +19,600] | 1/10.001 | 4/10.001 |
| A3 | PAWS, R@5 | −0,391 | [−2,148 a +1,367] | 6.724/10.001 | 6.724/10.001 |
| A4 | PAWS, R@5 | +4,388 | [+2,305 a +6,406] | 3/10.001 | 6/10.001 |
| A4 | Factual, R@5 | −14,574 | [−18,600 a −10,560] | 3/10.001 | 6/10.001 |

A1 quedó por debajo del umbral en ambos rangos. A2 superó la retención exigida en factual y falló en PAWS. A4 superó la retención en PAWS y falló en factual. En A3, el intervalo de Procrustes menos ridge incluye cero. Los cuatro contrastes resultaron negativos para su respectiva decisión. [Auditoría de Track A](../results/phase3/audit.json)

## 3.1B · Control bitemporal, extracción y OAKS

El controlador empleó un testigo primario (`k=1`) y tres escalares calibrados sobre 128 mundos disjuntos con semilla 1007. Los valores congelados fueron `tau_overwrite = 35.20830426642868`, `tau_pmi = 44.60009081364351` y `alpha_target = 0.05`. En prueba se evaluaron 256 mundos en cada semilla con doce estratos y seis condiciones de ruido (omisión o enlace erróneo, al 0 %, 10 % o 25 %). La sensibilidad de dos testigos añadió cuatro condiciones con ρ igual a 0 o 0,5. El conjunto contiene 55.296 observaciones primarias y 36.864 de sensibilidad. [Calibración congelada](../results/phase3/support-frozen.json) · [Observaciones primarias](../results/phase3/temp-v3-paired.jsonl.gz) · [Sensibilidad](../results/phase3/temp-v3-sensitivity.jsonl.gz)

En cada una de las semillas 7, 17 y 29, la cobertura primaria fue 0/18.432 y la exactitud global fue 3.072/18.432. Los únicos aciertos se produjeron cuando el valor correcto era la abstención. La tasa de falsa aceptación fue cero. La exactitud condicionada a responder carece de denominador. Fallaron los cuatro criterios conjuntos de datos limpios, omisión, enlace erróneo y hechos estables/simétricos. [Cuentas por estrato y decisión](../results/phase3/temp-v3.json)

La siguiente tabla compara aciertos del controlador y de la referencia en las condiciones al 10 % de ruido. T1 usa dos saltos con omisión, T2 usa consultas `unknown` con enlace erróneo y T3 reúne `delayed` y `compare` con enlace erróneo. Cada celda por semilla presenta «controlador / referencia» sobre el N indicado. El bootstrap empareja por mundo, promedia semillas y, en T3, ambos estratos antes de remuestrear 256 mundos (10.000 sorteos, semilla 7). El IC y Δ están en puntos porcentuales. [Contrastes primarios](../results/phase3/temp-v3.json)

| Contraste | N por semilla | Semilla 7 | Semilla 17 | Semilla 29 | Δ | IC 95 % | p bilateral | p Holm |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| T1 | 256 | 0 / 207 | 0 / 203 | 0 / 193 | −78,516 | [−81,510 a −75,391] | 1/10.001 | 4/10.001 |
| T2 | 256 | 256 / 223 | 256 / 210 | 256 / 210 | +16,276 | [+13,802 a +18,750] | 1/10.001 | 4/10.001 |
| T3 | 512 | 0 / 409 | 0 / 397 | 0 / 388 | −77,734 | [−79,818 a −75,521] | 1/10.001 | 4/10.001 |

Solo T2 mejora en la dirección exigida, como consecuencia de la abstención en todas las consultas. Para Holm–Bonferroni se conservó el tamaño cuatro de la familia temporal. T4, reservado a extracción, quedó sin observaciones y el cálculo mantuvo su lugar con p = 1. `extract-v3.json` registra `blocked_by_G-TEMP-v3`. Esto impide estimar F1 del extractor, exactitud del enlazador y desempeño en FactConsolidation o LongMemEval-S. Las familias de lectura acoplada, Q-CAM, sistemas largos y contraste externo carecen de pruebas ejecutadas. [Estado del extractor](../results/phase3/extract-v3.json) · [Auditoría](../results/phase3/audit.json)

## Enmienda de reanudación y archivo exploratorio

El lector pasó de un presupuesto inicial de 0,50 h a una ejecución registrada de 34 celdas, con tope operativo de 2,50 h, generación por lotes y estimación de tiempo ponderada por el límite de salida. Se mantuvo un control vacío en modo directo por modelo y conjunto. Las predicciones parciales de los intentos previos quedaron archivadas. [Diseño de las celdas](../pcl/reader_gate.py) · [Resultados finales del lector](../results/phase3/reader0-ep31.json)

La enmienda del 7 de diciembre de 2026 elevó el tope acumulado temporal de 0,30 a 5,10 GPU-h y el de 3.1B de 2,30 a 7,10 GPU-h. Conservó el techo de cartera de 16,00 GPU-h. La reanudación validó la calibración congelada y los bloques completos de ocho mundos. Los tiempos presupuestados son asignaciones máximas. El cierre CPU añade 0,00 GPU-h. [Protocolo de reanudación](FASE3_PROTOCOLO_PRUEBAS_Y_DECISIONES.md) · [Medición exploratoria de tiempos](../results/exploratory/phase3/temp-resume-timing-381ab25.json)

El archivo exploratorio conserva el incidente de recaptura y la parada presupuestaria de SYS-0, las tres corridas parciales del lector (`95975b4`, `7dd613e`, `a2b9bce`), bloqueos anteriores, trazas temporales parciales, bloques de reanudación y diarios de presupuesto. Los contrastes proceden exclusivamente de las observaciones verificadas de Fase 3. OAKS conserva el manifiesto de 128 preguntas disjuntas y un intento registrado con código de salida 1, sin tabla factorial final en la auditoría. Su diagnóstico queda sin puntuación. [Archivo exploratorio](../results/exploratory/phase3/) · [Manifiesto OAKS](../results/phase3/manifest_v3.json) · [Diario del intento OAKS](../results/exploratory/phase3/oaks-budget-88b1b28a.json)

## 3.4 · Identidad de fuentes y reproducción CPU

La revisión de ejecución fue `88b1b28ad44f946d064040e2bb8e64293fba5aaf`. El resumen SHA-256 del protocolo es `5c3751449c2969aefcd3753cbdc29341239a4dae28471d151a22e4697bf45f92`. Los ZIP previo y final tienen el mismo SHA-256, `943c5747b017cfb30ad4dd557f70085a20d93de07d194a0c2a93e2516e0d433f`. Cada archivo publicado se reemplaza atómicamente. El sellado vuelve a ejecutar la auditoría, verifica las 228 entradas históricas fijadas en `c85d1f7` y añade 37 de Fase 3, con 265/265 artefactos verificados. En la fuente congelada, pytest registró 180 pruebas aprobadas y tres omitidas en 42,14 s, con cero intentos de red. El entorno auditado usó PyTorch 2.11.0+cu128, Transformers 5.17.0, NumPy 2.5.3, PyArrow 25.0.1, scikit-learn 1.9.1 y SciPy 1.18.1. La auditoría conserva los identificadores completos de las cinco revisiones de modelos. [Estado previo](../results/phase3/lock_state.json) · [Fuente final](../results/phase3/source.zip) · [Registro público](../results/SHA256SUMS)

Para repetir el cierre desde la raíz de la entrega, se necesita el entorno de Python del estudio, los pesos locales identificados en la auditoría, los Parquet fijados de PAWS y QQP, los resultados históricos y los tensores de `runs/phase2-migration`. El primer control verifica los bytes de la entrega contra su registro publicado. Después, los comandos crean una copia de trabajo aislada en el commit previo. Esta disposición reproduce el conjunto exacto de ocho documentos de protocolo que exige el sellador y conserva los informes de cierre en la entrega original.

```powershell
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path
$env:HF_HUB_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
& $py scripts/verify_results.py
if ($LASTEXITCODE -ne 0) { throw 'El archivo público difiere del registro de entrega' }
$estudio = (Resolve-Path '.').Path
$replica = Join-Path (Split-Path $estudio) ('fase3-replay-' + [guid]::NewGuid().ToString('N'))
git -c core.autocrlf=false worktree add --detach $replica 88b1b28ad44f946d064040e2bb8e64293fba5aaf
if ($LASTEXITCODE -ne 0) { throw 'Falló la creación de la réplica' }
Copy-Item -Recurse -LiteralPath (Join-Path $estudio 'results/phase3') -Destination (Join-Path $replica 'results/phase3')
New-Item -ItemType Directory -Force -Path (Join-Path $replica 'runs') | Out-Null
Copy-Item -Recurse -LiteralPath (Join-Path $estudio 'runs/phase2-migration') -Destination (Join-Path $replica 'runs/phase2-migration')
Push-Location $replica
try {
    & $py scripts/verify_phase3.py --folder results/phase3 --out results/phase3/audit.json
    if ($LASTEXITCODE -ne 0) { throw 'Falló la auditoría' }
    & $py scripts/lock_phase3.py --finalize --folder results/phase3
    if ($LASTEXITCODE -ne 0) { throw 'Falló el bloqueo' }
    $audit = Get-Content -Raw results/phase3/audit.json | ConvertFrom-Json
    $digest = (Get-FileHash results/phase3/source.zip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($digest -cne $audit.pre_run_source_sha256) { throw 'El ZIP final difiere del previo' }
    & $py scripts/verify_results.py
    if ($LASTEXITCODE -ne 0) { throw 'Falló la verificación SHA-256' }
    & $py -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw 'Falló la batería de pruebas' }
} finally {
    Pop-Location
}
```
