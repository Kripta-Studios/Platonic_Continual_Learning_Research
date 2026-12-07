# Protocolo Operativo, Pruebas, Reproducibilidad y Árbol de Decisiones — Fase 3

**Base evaluada:** commit `c85d1f7` (*Implementa y documenta los experimentos y resultados auditados de la fase 2*)  
**Autoridad:** Carta de Consenso Vinculante del Consejo de Fase 3 (votaciones unánimes `V3.1`–`V3.10` y mitigaciones `FM-3.1`–`FM-3.9`)  
**Envolvente hardware y offline:** `1× NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`12.227 MiB` VRAM total; `9.432 MiB` $\approx 9,21\text{ GiB}$ libres en [RUNTIME.md](RUNTIME.md); Windows WDDM, controlador `591.86`), intérprete `..\marine-echo-jepa\.venv\Scripts\python.exe` (Python `3.12.13`, PyTorch `2.11.0+cu128`, Transformers `5.17.0`), `HF_HUB_OFFLINE=1` por defecto en todas las ejecuciones salvo **1** descarga aislada fijada por SHA-256 en la Etapa 3.3A, techo duro **`<= 16,00 GPU-hr`** (`9,65–15,65 GPU-hr` planificadas) y topes de VRAM **`<= 7,5 GiB`** (`Qwen3-0.6B`) / **`<= 8,0 GiB`** (`Qwen3-1.7B` bajo aislamiento de caché única).  
**Checkpoints locales fijados:** `Qwen/Qwen3-0.6B` (`c1899de`), `Qwen/Qwen3-1.7B` (`70d244c`), `all-mpnet-base-v2` (`e8c3b32`), `platonic-captioner-photo/text_jepa` (`c93499d`), `paraphrase-multilingual-MiniLM-L12-v2` (`e8f8c21`).  
**Referencias cruzadas de Fase 3:** [Consejo de Fase 3](CONSEJO_FASE3_ES.md) · [Diagnóstico y Auditoría](FASE3_DIAGNOSTICO_Y_AUDITORIA.md) · [Plan de Migración y Lectura](FASE3_PLAN_MIGRACION_Y_LECTURA.md) · [Plan de Memoria Temporal y Externos](FASE3_PLAN_MEMORIA_TEMPORAL_Y_EXTERNOS.md) · [Plan de Compresión y Lector](FASE3_PLAN_COMPRESION_Y_LECTOR.md)  
**Referencias históricas y auditoría base:** [Consejo Fase 2](CONSEJO_FASE2_ES.md) · [Ejecución Fase 2](PHASE2_EXECUTION_ES.md) · [Inventario de entorno](RUNTIME.md) · [Auditoría Fase 2](../results/phase2/audit.json) · [Registro SHA256SUMS](../results/SHA256SUMS)

---

## Alcance y resumen de presupuesto (`<= 16,00 GPU-hr`)

### Enmienda operativa de reanudación de 3.1B · 7 de diciembre de 2026

Para la continuación desde `381ab25`, esta enmienda sustituye las asignaciones históricas de 0,30 GPU-h a G-TEMP y 2,30 GPU-h a 3.1B en el plan y en la tabla inferior. La regla de decisión sigue requiriendo los informes completos y el replay de las observaciones pareadas.

| Flujo | Tope acumulado |
|---|---:|
| G-TEMP-v3, incluidos intentos y piloto | 5,10 GPU-h |
| G-EXTRACT-v3 | 1,50 GPU-h |
| G-OAKS-DIAG | 0,50 GPU-h |
| Etapa 3.1B | 7,10 GPU-h |

El piloto de ingeniería utilizó los primeros ocho mundos del orden registrado para la semilla 7, las seis condiciones primarias y las cuatro de sensibilidad. Se contaron 960 filas sin evaluar puertas ni conservar predicciones. La preparación tomó 11,172 s y el bloque 133,687 s. La proyección conservadora para 96 bloques en frío es 12.833,952 s. Se añaden los dos intentos previos (1.080 s y 1.081,51 s), el piloto completo (144,859 s), la preparación y un margen del 25 % sobre el tiempo de bloques. El tope redondeado es de 18.360 s. [Medición del piloto](../results/exploratory/phase3/temp-resume-timing-381ab25.json)

La corrida oficial reutiliza los tres archivos de calibración del bloqueo anterior después de comprobar sus SHA-256 y reproducir los 128 mundos de calibración. Se guardan bloques completos de ocho mundos, vinculados al bloqueo vigente y a la calibración. Cada reanudación comprueba los bloques antes de incorporarlos. Las trazas parciales anteriores quedan archivadas. El ensamblado requiere las tres semillas, 256 mundos por semilla y las 92.160 observaciones. El tiempo de los intentos se acumula en el diario de ejecución. La proyección se revisa al completar el primer bloque que alcance el 10 % y al cerrar la primera semilla, con el criterio de aborto del 125 %.

El límite de cartera sigue en 16,00 GPU-h. En la rama fijada por el lector, 3.2 y 3.3B están cerradas. Las asignaciones máximas de la rama suman 15,95 GPU-h (0,85 + 3,50 + 7,10 + 4,50). Esta suma representa asignaciones, no una medición retrospectiva del consumo. Cualquier ejecución futura de 3.3A queda sujeta al saldo real de cartera y a sus dos puertas temporales.

Este documento constituye el manual operativo unificado, la especificación de pruebas y reproducibilidad, y el árbol de decisiones transversales de la **Fase 3** de `Platonic_Continual_Learning_Research`. Todo experimento confirmatorio queda serializado a través de la **Etapa 3.0** (`0,85 GPU-hr`), sujeto a los tres cortafuegos de integridad (**Trampa A**: prohibición de etiquetar controladores simbólicos/léxicos como memoria latente; **Trampa B**: `0,00 GPU-hr` en hipótesis ya falsadas; **Trampa C**: congelación `pre_run_source.zip` + `protocol_sha256` antes de inferencia de prueba) y acotado a un techo estricto de **`<= 16,00 GPU-hr`** sin préstamo de presupuesto entre etapas:

| Etapa | Flujo y puertas asociadas | Prerrequisitos obligatorios | Tope de etapa (GPU-hr) | Acumulado (GPU-hr) | Disparo de aborto (`> 125 %`) |
|---|---|---|---:|---:|---|
| **3.0A** | Ingeniería activa `G-ENG-v3` + diagnóstico CPU `G-DIAG-J` | Checkout limpio en `c85d1f7` | **`0,00`** *(CPU)* | `0,00` | Bloqueo total hasta `100 %` verde |
| **3.0B** | Higiene `G-SYS-0` (`breakeven.py` `6` celdas `n=30`) + `E-P3-1` (`G-READER-0`) | `G-ENG-v3` $\land$ `G-DIAG-J` PASS | **`0,85`** (`0,35 + 0,50`) | `0,85` | `> 1,06 GPU-hr` proyectadas |
| **3.1A** | Track A `G-MIG-v3` (`<= 2,00`) + Track B acoplado `G-READ-v3` (`<= 1,50`) | Etapa 3.0 PASS | **`<= 3,50`** | `4,35` | `> 2,50` (A) / `> 1,88` (B); o `R@1 < 70 %` / `OOD < 85 %` |
| **3.1B** | `G-TEMP-v3` (`<= 0,30`) + `G-EXTRACT-v3` (`<= 1,50`) + `G-OAKS-DIAG` (`<= 0,50`) | Etapa 3.0 PASS (`E-P3-1`) | **`<= 2,30`** | `6,65` | `> 2,88 GPU-hr` (bloquea Etapa 3.3A si falla) |
| **3.2** | Diagnóstico `Q-CAM v2` (`G-QCAM-v2` / `E-P3-2`, `128d <= 64×`, `3` semillas) | `G-ENG-v3` + `G-SYS-0` + `E-P3-1 >= 80 %` | **`<= 2,00`** | `8,65` | `> 2,50 GPU-hr` o fallo en `>= 1/3` semillas (`Rule C1`) |
| **3.3A** | Externos `G-EXT-v3`: `MemoryAgentBench FactConsolidation` (+ `LongMemEval-S` cond.) | `3.0` + `G-TEMP-v3` + `G-EXTRACT-v3` PASS | **`<= 4,00`** *(4,50 si no corre `3.3B`)* | `12,65` | `> 5,00` (o `> 5,63` si `4,50`) proyectadas |
| **3.3B** | Condicional `LongStream-2048`: `G-SYS-1` / `E-P3-3` vs Lectura Selectiva | `E-P3-2` PASS (`3/3` semillas) + `G-HW` | **`0,00–3,00`** | `12,65–15,65` | `> 3,75 GPU-hr` o fallo `C_Q3`/`C_Q4` (`Rule C1`) |
| **3.4** | Auditoría confirmatoria (`verify_phase3.py`, `lock_phase3.py`, `verify_results.py`) | Fin o aborto limpio de `3.1`–`3.3` | **`0,00`** *(CPU)* | **`9,65–15,65`** *(techo `16,00`)* | Cualquier fallo de paridad o SHA-256 |

**Fórmula presupuestaria del portafolio:** `0,00 + 0,85 + <= 3,50 + <= 2,30 + <= 2,00 + <= 4,00/4,50 + <= 3,00 + 0,00 = 9,65–15,65 GPU-hr <= 16,00 GPU-hr`.

---

## 1. Qué hacer y cómo (Manual operativo etapa por etapa)

### 1.1 Reglas operativas no negociables

1. **Disciplina offline (`HF_HUB_OFFLINE=1`):** Todas las etapas (`3.0A`–`3.4`) se ejecutan con `$env:HF_HUB_OFFLINE = '1'`, con la **única excepción aislada** del script de adquisición de datos externos en la **Etapa 3.3A** (si y solo si `3.0`, `G-TEMP-v3` y `G-EXTRACT-v3` aprueban). Tras registrar el hash SHA-256 bruto, revisión y licencia en `results/phase3/external_manifest.json`, la variable vuelve inmediatamente a `'1'`.
2. **Envolvente VRAM (`9,21 GiB` libres):** Ninguna corrida puede superar **`<= 7,5 GiB`** de memoria reservada pico con `Qwen3-0.6B` ni **`<= 8,0 GiB`** con `Qwen3-1.7B` bajo **aislamiento de caché única** (prohibido mantener residentes simultáneamente las cachés `oracle` y `text`, o `1.7B` + `MPNet` + cachés múltiples por encima de la envolvente). Ejecutar `torch.cuda.empty_cache()` y `gc.collect()` entre cambios de motor.
3. **Regla de aborto automático al `125 %`:** Todo script de corrida GPU registra tiempo acumulado tras la **Semilla 1** y al completar el primer **`10 %`** de ítems/pasos. Si la proyección lineal de tiempo supera **`1,25 × tope_etapa`**, el proceso aborta limpiamente y conmuta la etapa a su rama negativa o de respaldo sin tomar GPU-horas prestadas de brazos cerrados o de otras etapas.
4. **Cero GPU-horas a brazos Trampa B (`0,00 GPU-hr`):** Quedan excluidos de ejecución `E-P3-4` (códigos de 4 dígitos en `Q-CAM`), `CacheBlend` KV Pre-RoPE (`B=4, L=2048`), reutilización de `QQP validation` (`FM-3.5`), Línea C `CLS` de vector único (`V8`), `J1` LeJEPA para enlace, `text_jepa` como codificador primario, Línea C multirranura en BERT neutro (`V3.7`, aplazada a eventual enmienda de Fase 4) y `Rule C3` (caché efímera de prefijo GPU, confinada como nota de ingeniería fuera de Q1–Q7).
5. **Cuarentena Trampa C y encapsulación previa:** Todo experimento confirmatorio exige árbol Git limpio (salvo la carpeta de salidas aprobada del tramo en curso tras congelar código) y la generación previa de **`results/phase3/pre_run_source.zip`** + **`protocol_sha256`** *antes* de lanzar la primera inferencia de prueba o entrenamiento. Cualquier ejecución sobre código no congelado o árbol sucio queda confinada en `exploratory/` y excluida de `results/phase3/audit.json`.

---

### 1.2 Secuencia operativa etapa por etapa (`3.0A` → `3.4`)

#### Etapa 3.0A — Ingeniería cero-GPU y diagnóstico CPU (`G-ENG-v3`, `G-DIAG-J`, `0,00 GPU-hr`)
- **Prerrequisitos:** Checkout limpio del commit `c85d1f7` (`git status --porcelain` vacío); Python `..\marine-echo-jepa\.venv\Scripts\python.exe`.
- **Qué ejecutar en código (entregables obligatorios antes de cualquier GPU):**
  1. **Correcciones de bugs e invariantes:**
     - [pcl/qcam.py:122](../pcl/qcam.py): normalizar comparaciones con `.strip().casefold()` (registrando tanto predicción cruda como `.casefold()` para preservar comparabilidad y corregir la pérdida `156/256` por `{x.title()}` de [pcl/binding_data.py:25](../pcl/binding_data.py)).
     - [pcl/qcam.py:116-117](../pcl/qcam.py): sustituir `slots.roll(1, 0)` por una **permutación disjunta por pares** (`derange` con aserción explícita `assert pair_id[donor] != pair_id[target]`).
     - [scripts/lock_phase2.py:40](../scripts/lock_phase2.py): corregir el `UnboundLocalError` latente sobre `binding` cuando `hardware["pass"]` es `False`.
     - [pcl/geometry.py](../pcl/geometry.py) y [pcl/phase2_geometry.py](../pcl/phase2_geometry.py): añadir truncamiento espectral adaptativo `r_eff = count(var_fit >= shrinkage_floor) <= 58` (`shrinkage_floor = shrinkage * var.sum() / d`) y cota `rank <= min(64, n - 1)` en blanqueo de migración.
     - [pcl/migration.py](../pcl/migration.py): registrar **`R@1`, `R@5`, `R@10`, `MRR@10`** (`cosine` + `CSLS`) y añadir modo de reejecución CPU sobre tensores `.pt` cacheados de Fase 2 (`runs/phase2-migration/*.pt`) sin reentrenar.
     - [pcl/support_gate.py](../pcl/support_gate.py) y [pcl/belief_store.py](../pcl/belief_store.py): corregir `AdaptiveSupport.margin` (penalización extrema creciente y no invertida frente a `1 / sqrt(2 ln size)`), calibración cuantílica ACI en mezcla de condiciones y comparación contextual $\Delta_{\text{PMI}}$ frente a `"Unknown"`, eliminando atajos de 3 relaciones (`PERSON/TEAM`, `Delta v >= 3`, `subject == value`) y fijando `kappa = 1,0` con `<= 3` escalares calibrables (`tau_overwrite`, `tau_pmi`, `alpha_target`).
     - [pcl/oaks_phase2.py](../pcl/oaks_phase2.py): prerregistrar `"Equal" -> "same"` **únicamente para ejecuciones de Fase 3** (`results/phase3/`), manteniendo intactos los artefactos de `results/phase2/`.
     - Crear **`scripts/verify_phase3.py`** y **`scripts/lock_phase3.py`** (contrato detallado en §1.4).
  2. **Batería de pruebas unitarias activas (`G-ENG-v3`):** Ampliar `tests/` para cubrir los **`17` módulos activos `pcl/`** y los **`4` `scripts/` críticos** (§3.1) hasta `100 %` en verde con `0` llamadas de red HF.
  3. **Diagnóstico CPU (`G-DIAG-J`):**
     - Ejecutar blanqueo adaptativo `r <= 58` sobre `results/e2/jepa-vectors.pt` y reejecución `.pt` sobre `runs/phase2-migration/*.pt`.
     - Auditar el caché local de **`PAWS-Wiki`** (`datasets--google-research-datasets--paws`) verificando **`>= 1.792` clústeres positivos disjuntos** (`2.228` disponibles en caché) y **`0` solapamiento** con `QQP validation` (retirado).
     - Generar el bloqueo previo **`results/phase3/pre_run_source.zip`** y **`protocol_sha256`** vía `scripts/lock_phase3.py --pre-run`.

#### Etapa 3.0B — Higiene de sistemas (`G-SYS-0`) y Puerta 0B de capacidad oráculo (`G-READER-0` / `E-P3-1`, `0,85 GPU-hr`)
- **Prerrequisitos:** `G-ENG-v3` PASS $\land$ `G-DIAG-J` PASS $\land$ `pre_run_source.zip` bloqueado.
- **Flujo 1 — `G-SYS-0` (`<= 0,35 GPU-hr`):**
  - Refactorizar [pcl/breakeven.py](../pcl/breakeven.py) para **aislamiento de caché única** (`DecodeGraph` único residente por brazo, liberando `oracle` + `empty_cache()` antes de instanciar `text`).
  - Ejecutar `5` pasadas de calentamiento + **`n = 30`** iteraciones cronometradas en **orden A/B aleatorio intercalado** (`arm_first` contrabalanceado) sobre **`Qwen3-0.6B`** (`<= 7,5 GiB`) y **`Qwen3-1.7B`** (`<= 8,0 GiB`) en exactamente las **`6` celdas operativas activas**:
    `(B=1, L=300, T_out ∈ {4, 16})`, `(B=1, L=1024, T_out=16)`, `(B=1, L=2048, T_out ∈ {4, 16})`, `(B=4, L=2048, T_out=4)`.
  - Registrar telemetría `nvidia-smi` (temperatura y reloj SM), paridad eager de `12` tokens en ambos decodificadores y razón térmica `median(21..30) / median(1..10)`; si la deriva supera **`1,10`**, insertar enfriamiento determinista de **`30 s`** entre celdas y marcar bandera; si supera **`1,15`**, falla la puerta térmica.
- **Flujo 2 — `G-READER-0` / `E-P3-1` (`<= 0,50 GPU-hr`):**
  - Evaluar texto oráculo sin comprimir (cero entrenamiento, `1` semilla) en **`4` brazos** (`0.6B thinking=False`, `0.6B thinking=True [max_new=256]`, `1.7B thinking=False`, `1.7B thinking=True [max_new=256]`) más control de evidencia vacía sobre `binding_data` (`.casefold()`, `N=512`) y `LongStream` (`N=256`, `L=1024` y `L=2048`).
  - Salida: `results/phase3/sys0-breakeven.json` y `results/phase3/reader0-ep31.json` (con `.jsonl.gz` por ítem). Determina el decodificador objetivo (`0.6B` o `1.7B`) para `3.1B` y `3.2` (o la cancelación de `3.2`/`3.3B` bajo Resultado `0.3`).

#### Etapa 3.1A — Migración en prosa natural (`G-MIG-v3`) y lectura acoplada (`G-READ-v3`) (`<= 3,50 GPU-hr`)
- **Prerrequisitos:** Etapa 3.0 PASS (`G-ENG-v3`, `G-DIAG-J`, `G-SYS-0`, `G-READER-0`).
- **Track A (`G-MIG-v3 <= 2,00 GPU-hr`):**
  - Evaluar `MPNet ↔ MiniLM` (primario), `PCA-384(MPNet) ↔ MPNet` (control dimensional) y `JEPA ↔ MPNet` (solo estrés) en **`3` semillas `{7, 17, 29}`** y presupuestos de anclas **`n ∈ {0, 10, 50, 300}`** sobre dos corpus naturales:
    1. **`PAWS-Wiki`** (`1.024` cal + `512` índice antiguo + `256` escrituras post-cambio en almacén de `10.000` documentos, `0` descargas).
    2. **Corpus de Paráfrasis Factuales de bajo BM25 (`R@10 < 0,30`)** (`1.024` cal + `9.744` antiguos + `256` post-escritura).
  - Evaluar **`zero_prior_ridge`** (reincorporado), `procrustes`, `adaptive_wip` (con cota `rank <= min(64, n - 1)`), más controles `untrained` (`n=0`) e `identity_prior_ridge`. Registrar `R@1`, `R@5`, `R@10`, `MRR@10` bajo `cosine` y `CSLS`. Selección de hiperparámetros/método no-ridge candidato exclusivamente en los `1.024` clústeres de calibración antes de puntuar en test.
- **Track B acoplado (`G-READ-v3 <= 1,50 GPU-hr`):**
  - **Bloqueo previo automático:** Solo se ejecuta en las direcciones que alcancen **`Track A R@1(n=300) >= 70 %`** (`MPNet -> MiniLM` y brazo de estrés `JEPA -> MPNet`; excluir `MiniLM -> MPNet` si `R@1 < 70 %`).
  - Entrenar **`1` `Projector` compartido multiatributo/multifraseo** por codificador fuente sobre `Qwen3-0.6B` congelado (`3` semillas `{7, 17, 29}`) cubriendo `2` familias no cromáticas (`16` materiales, `24` ocupaciones/roles) y evaluar en `2` fraseos OOD reservados (`N=256` sujetos por estrato).
  - **Aborto temprano:** Si el `Projector` nativo obtiene **`< 85 %`** OOD en calibración/validación previa o en Semilla 1, abortar Track B (`< 1,50 GPU-hr`). Reportar tanto `Línea A Top-1 -> Track B` como `Línea A Top-1 -> Texto recuperado` y el control `deranged` disjunto por pares.

#### Etapa 3.1B — Memoria bitemporal (`G-TEMP-v3`), extractor natural (`G-EXTRACT-v3`) y diagnóstico OAKS (`G-OAKS-DIAG`) (`<= 2,30 GPU-hr`)
- **Prerrequisitos:** Etapa 3.0 PASS (`E-P3-1` fija la línea base lectora `1.7B` vs `0.6B`).
- **Flujo 1 — `G-TEMP-v3` (`<= 0,30 GPU-hr`):**
  - Evaluar **`k=1` testigo único** (puerta primaria) sobre `stream_v2` y `stream_v3` (`N=256` mundos × `3` semillas `{7, 17, 29}`), añadiendo estratos de **misbinding consistente por correferencia**, **relaciones simétricas** y **hechos `stable` (`t >= 20, 50`)**.
  - Calibrar y congelar por SHA-256 **`<= 3` escalares globales** (`tau_overwrite`, `tau_pmi`, `alpha_target`, con `kappa = 1,0` fijo) exclusivamente sobre **`N=128` mundos `Cal` disjuntos** (`seed + 1000`). Registrar `k=2` (`rho ∈ {0, 0,5}`) únicamente como curva secundaria de sensibilidad.
- **Flujo 2 — `G-EXTRACT-v3` (`<= 1,50 GPU-hr`):**
  - Ingesta cronológica de prosa natural (`stream_v3`) mediante extractor JSON **`Qwen3-1.7B`** congelado + `entity_linker` agnóstico de dominio (**cero regex de esquema, cero diccionario `aliases`**), manteniendo VRAM pico `<= 7,5 GiB` y registrando `extract_fail_rate`.
- **Flujo 3 — `G-OAKS-DIAG` (`<= 0,50 GPU-hr`):**
  - Diagnóstico exploratorio con el arreglo prerregistrado `"Equal" -> "same"` y matriz factorial **`2×2` Trampa A** (`Curado` vs `Bruto` × `LLM [0.6B, 1.7B]` vs `Simbólico`) en el panel de `128` preguntas y `OAKSB04..11` (`lag_zero` en cuarentena). **No bloquea Etapa 3.3A.**

#### Etapa 3.2 — Diagnóstico acotado `Q-CAM v2` (`G-QCAM-v2` / `E-P3-2`, `<= 2,00 GPU-hr`)
- **Prerrequisitos:** `G-ENG-v3` PASS $\land$ `G-SYS-0` PASS $\land$ `G-READER-0` (`E-P3-1 >= 80 %` suelo sin comprimir y `G-HW` en caché única en el decodificador objetivo: `0.6B` en Resultado `0.2` o `1.7B` en Resultado `0.1`). Si `E-P3-1` da **Resultado `0.3`**, **se omite (`0,00 GPU-hr`)**.
- **Protocolo arquitectónico y entrenamiento:**
  - `Q-CAM v2` (`~2,5M` parámetros): estados de token `MPNet` prealmacenados en **`128d` INT8 (`130 B/tok` = `22,7×–27,7×` texto)** o **`128d` BF16 (`256 B/tok` = `44,7×–54,4×` texto)** mediante PCA-128 de calibración o `Linear(768, 128)` en escritura (siempre **`<= 64×`** texto UTF-8).
  - Ventanas solapadas de **`448` tokens (`stride=64`)** + PE sinusoidal 1D global; `2` capas `(Slot Self-Attn -> Memory Cross-Attn -> FFN)`; salida normalizada RMS igualando `reader.embeddings` RMS con puerta acotada aprendida (`init=0.1`).
  - `1.500` pasos (`B=16`, LR coseno `3e-4 -> 1e-5`, `100` pasos de calentamiento), `3` semillas `{7, 17, 29}`, comparando contra **`deranged` disjunto por pares**, **`Projector` de 8 ranuras sobre MPNet agrupado congelado** y **`empty`** en Régimen A (`NAMES[128:]`) y Régimen B (`3` train $\to$ `2` plantillas OOD reservadas), evaluado con `.strip().casefold()`.

#### Etapa 3.3A — Confirmación externa (`G-EXT-v3`, `<= 4,00 GPU-hr` o `<= 4,50 GPU-hr` si se omite `3.3B`)
- **Prerrequisitos:** `G-ENG-v3`, `G-READER-0`, `G-TEMP-v3` y `G-EXTRACT-v3` **TODOS** en PASS.
- **Adquisición única aislada y ejecución:**
  1. Ejecutar el script único de adquisición con `$env:HF_HUB_OFFLINE = '0'`, escribiendo revisión upstream, licencia, digest SHA-256 bruto y conteos `validate_panel()` en `results/phase3/external_manifest.json` (`>= 256` ítems de test intactos; `<= 128` ítems `cal` solo si hay corte disjunto para recalibración), y **restaurar inmediatamente `$env:HF_HUB_OFFLINE = '1'`**.
  2. **Objetivo primario (`<= 4,00 GPU-hr`):** **`MemoryAgentBench FactConsolidation`** (`N >= 256` ítems reservados), transferencia zero-shot de los `<= 3` escalares congelados en `stream_v3` (más a lo sumo `1` brazo opcional recalibrado si existe `N >= 128` `cal` disjunto).
  3. **Acompañante condicional (`LongMemEval-S`, `N=100–128` estratificado):** Solo se desbloquea si un **pre-vuelo sobre `10` historiales** con **ingesta cronológica 100 % ciega a la consulta** (cribador de turno `Qwen3-0.6B` $\to$ extractor JSON `1.7B`, **cero prefiltrado por saliencia dependiente de la consulta**) proyecta **`<= 4,50 GPU-hr`** totales dentro del tope restante.
  4. **Controles obligatorios:** Prior paramétrico vacío, **RAG plano BM25 + `all-mpnet-base-v2` Top-$k$ (`Qwen3-1.7B`, cero `BeliefStore`)**, solo recencia, sesiones permutadas, techo de contexto oráculo y registro explícito de `extract_fail_rate`. Todo reporte clasifica el sistema como **Plano de Control Bitemporal No Latente + Lector LLM Congelado** (Trampa A).

#### Etapa 3.3B — Compresión condicional en contexto largo (`G-SYS-1` / `E-P3-3`, `0,00–3,00 GPU-hr`)
- **Prerrequisitos:** `G-QCAM-v2` (`E-P3-2`) PASS en **ambos regímenes (A y B) en `3/3` semillas** Y `G-HW` en caché única PASS en el decodificador ganador de `E-P3-1`. En caso contrario, **`0,00 GPU-hr`** por **`Rule C1`**.
- **Protocolo:** Evaluar `LongStream-2048` (`L=2.048`, `B ∈ {1, 4}`, `N=256` mundos × `3` semillas `{7, 17, 29}`), ventanas solapadas de `448` tokens (`stride=64`) + PE global, frente a **Lectura Selectiva adecuada en recall (`K_tok <= 300` o `K_tok = 600–1.000` según `E-P3-1`/`G-TEMP-v3`)** y **Texto Oráculo (`L=2.048`)**, con medición extremo a extremo `n = 30` (`T_QCAM + T_decode` frente a `T_encode + T_search + T_read`), telemetría `nvidia-smi` y auditoría de cero componentes simbólicos/regex dentro de `Q-CAM v2`.

#### Etapa 3.4 — Auditoría confirmatoria y bloqueo de procedencia (`0,00 GPU-hr`, CPU)
- **Prerrequisitos:** Todas las etapas activas `3.1`–`3.3` completadas (o terminadas limpiamente por regla de aborto prerregistrada).
- **Ejecución:** Correr `scripts/verify_phase3.py`, `scripts/lock_phase3.py` y `scripts/verify_results.py`, verificando igualdad exacta `pre_run_source.zip == post_run_source_sha256`, `10.000` réplicas bootstrap, tablas Holm-Bonferroni, `228` artefactos históricos intactos y nuevo total en `results/SHA256SUMS` sin errores.

---

### 1.3 Plantilla completa de comandos PowerShell

La plantilla siguiente sigue exactamente la convención operativa de [PHASE2_EXECUTION_ES.md](PHASE2_EXECUTION_ES.md#L85-L111). Los módulos de Fase 2 (`pcl.phase2_geometry`, `pcl.migration`, `pcl.breakeven`, `pcl.stream_v2`, `pcl.support_gate`, `pcl.oaks_phase2`, `pcl.qcam`, `pcl.reader`) ya existen en `c85d1f7` y reciben las extensiones de Etapa 3.0A; los scripts y puntos de entrada específicos de Fase 3 (`scripts/verify_phase3.py`, `scripts/lock_phase3.py`, `scripts/acquire_external_v3.py`, `--phase3` / módulos nuevos de Etapa 3.0A–3.3) se crean y bloquean en la Etapa 3.0A antes de lanzar GPU.

```powershell
# === FASE 3: EJECUCIÓN SECUENCIAL PUERTA A PUERTA (RTX 5070 Ti, OFFLINE) ===
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$env:HF_HUB_OFFLINE = '1'
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path

# 0. Verificar árbol limpio en c85d1f7 (o commit de cierre de Etapa 3.0A antes de GPU)
if (git status --porcelain) { throw 'Árbol Git sucio: conmutar a cuarentena exploratory/ o confirmar Etapa 3.0A primero.' }

# --- ETAPA 3.0A: Ingeniería, pruebas activas, CPU Q3-Diag y bloqueo pre-ejecución (0,00 GPU-hr) ---
& $py -m pytest -q
& $py -m pcl.phase2_geometry --cpu-diag --rank-cap 58 --out results/phase3/diag-jepa.json
& $py -m pcl.migration --replay-phase2 runs/phase2-migration --out results/phase3/diag-migration-replay.json
& $py -m pcl.migration --audit-paws-cache --exclude-qqp --out results/phase3/paws-audit.json
& $py scripts/verify_results.py

# Encapsulación obligatoria ANTES de cualquier inferencia o entrenamiento GPU
& $py scripts/lock_phase3.py --pre-run --out results/phase3

# --- ETAPA 3.0B: Higiene de sistemas G-SYS-0 y Puerta 0B E-P3-1 (0,85 GPU-hr) ---
& $py -m pcl.breakeven --phase3-6cells --repetitions 30 --single-cache --thermal-cooldown 30 --out results/phase3/sys0-breakeven.json
$sys0 = (Get-Content -Raw results/phase3/sys0-breakeven.json | ConvertFrom-Json)
if (-not $sys0.pass) { throw 'G-SYS-0 FAIL: deriva térmica > 1,15, paridad eager o VRAM fuera de tope.' }

& $py -m pcl.reader --gate-0b --models qwen3-0.6b,qwen3-1.7b --thinking both --datasets binding,longstream-1024,longstream-2048 --selective-ktok 300,1000 --out results/phase3/reader0-ep31.json
$ep31 = (Get-Content -Raw results/phase3/reader0-ep31.json | ConvertFrom-Json)

# --- ETAPA 3.1A: Migración natural G-MIG-v3 y Lectura acoplada G-READ-v3 (<= 3,50 GPU-hr) ---
& $py -m pcl.migration --phase3 --corpora paws factual --seeds 7 17 29 --out results/phase3
$mig = (Get-Content -Raw results/phase3/migration-v3.json | ConvertFrom-Json)
if ($mig.mpnet_to_minilm_n300_r1 -ge 0.70 -or $mig.jepa_to_mpnet_n300_r1 -ge 0.70) {
    & $py -m pcl.migration_reader --phase3 --families materials roles --seeds 7 17 29 --out results/phase3
}

# --- ETAPA 3.1B: Memoria bitemporal G-TEMP-v3, Extractor G-EXTRACT-v3 y G-OAKS-DIAG (<= 2,30 GPU-hr) ---
& $py -m pcl.stream_v2 --phase3 --k-witness 1 --calibrate-n 128 --seeds 7 17 29 --out results/phase3
& $py -m pcl.support_gate --phase3 --out results/phase3
& $py -m pcl.oaks_phase2 --phase3-diag --phase3-same --out results/phase3/oaks-diag.json

$tempPass = (Get-Content -Raw results/phase3/temp-v3.json | ConvertFrom-Json).pass
$extPass  = (Get-Content -Raw results/phase3/extract-v3.json | ConvertFrom-Json).pass

# --- ETAPA 3.2: Diagnóstico acotado Q-CAM v2 / E-P3-2 (<= 2,00 GPU-hr, condicional a E-P3-1) ---
$qcamPass = $false
if ($ep31.outcome -ne '0.3' -and $ep31.target_decoder_ghw_pass) {
    & $py -m pcl.qcam --ep32 --decoder $ep31.target_decoder --dim 128 --window 448 --stride 64 --seeds 7 17 29 --out results/phase3
    $qcamPass = (Get-Content -Raw results/phase3/qcam-v2.json | ConvertFrom-Json).pass
}

# --- ETAPA 3.3A: Benchmark externo G-EXT-v3 (<= 4,00-4,50 GPU-hr; 1 sola descarga SHA-256) ---
if ($tempPass -and $extPass) {
    try {
        $env:HF_HUB_OFFLINE = '0'
        & $py scripts/acquire_external_v3.py --dataset memoryagentbench_factconsolidation --out results/phase3/external_manifest.json
    } finally {
        $env:HF_HUB_OFFLINE = '1'
    }
    & $py -m pcl.temporal_search --external-eval --manifest results/phase3/external_manifest.json --out results/phase3
}

# --- ETAPA 3.3B: LongStream-2048 condicional E-P3-3 (0,00-3,00 GPU-hr) ---
if ($qcamPass) {
    & $py -m pcl.qcam --ep33 --decoder $ep31.target_decoder --length 2048 --seeds 7 17 29 --out results/phase3
}

# --- ETAPA 3.4: Auditoría confirmatoria y bloqueo SHA-256 final (0,00 GPU-hr, CPU) ---
& $py scripts/verify_phase3.py --folder results/phase3 --out results/phase3/audit.json
& $py scripts/lock_phase3.py --finalize --folder results/phase3
& $py scripts/verify_results.py
```

---

### 1.4 Especificación técnica de `scripts/verify_phase3.py` y `scripts/lock_phase3.py`

#### Corrección previa obligatoria en `scripts/lock_phase2.py:40`
En [scripts/lock_phase2.py:34-43](../scripts/lock_phase2.py#L34-L43), la variable local `binding` solo se asigna dentro de `if hardware["pass"]:` (línea `35`), pero se referencia en la línea `40` (`if not hardware["pass"] or not binding["pass"]:`). Para eliminar el `UnboundLocalError` latente cuando `hardware["pass"]` sea `False`:
1. Inicializar `binding = None` antes del condicional de la línea `34`.
2. Sustituir la línea `40` por `if not hardware["pass"] or binding is None or not binding["pass"]:`.
3. Añadir una prueba unitaria en `tests/` que simule `hardware["pass"] == False` sin `binding-gate.json` en disco y verifique que `lock_phase2.py` registra `kv_gate` sin excepción.

#### Especificación de `scripts/verify_phase3.py`
Recalcula desde cero todas las métricas confirmatorias y diagnósticas directamente desde los archivos por ítem `.jsonl.gz` (nunca confiando en agregados precalculados en `.json`):
1. **Validación estructural (`pcl/protocol.py`):** Verifica `validate_panel(rows, minimum=256)` por estrato (`>= 512` clústeres en `G-MIG-v3`; `256` pares en `E-P3-2`; `256` mundos en `G-TEMP-v3`/`E-P3-3`; `>= 256` sesiones/ítems en `G-EXT-v3`), semillas exactas `{7, 17, 29}` sin duplicados ni faltantes y ausencia de solapamiento entre particiones `Cal`/`Test` y entre `PAWS-Wiki` y `QQP validation`.
2. **Paridad de texto y normalización:** Recalcula aciertos crudos y `.strip().casefold()` en `E-P3-1`, `G-READ-v3`, `G-QCAM-v2`, `G-SYS-1` y `G-OAKS-DIAG`, verificando `extract_fail_rate` en `G-EXTRACT-v3` y `G-EXT-v3`.
3. **Inferencia estadística (`pcl/stats.py`):** Promedia primero `(tratamiento - control)` entre las `3` semillas dentro de cada unidad primaria independiente $i \in \{1, \dots, N\}$, ejecuta **`10.000` réplicas bootstrap pareadas** (`CI 95 %` y $p$-valor bilateral) y aplica **Holm-Bonferroni paso descendente ($\alpha = 0,05$)** estrictamente dentro de cada familia prerregistrada $M \in \{2, 3, 4\}$.
4. **Telemetría de sistemas y procedencia:** Verifica `median(21..30) / median(1..10) <= 1,15` en `G-SYS-0` y `E-P3-3`, VRAM pico `<= 7,5 GiB` (`0.6B`) / `<= 8,0 GiB` (`1.7B`), tamaño de carga `<= 64×` UTF-8 en `Q-CAM v2`, `decoder_sha256` / `encoder_sha256` pre/post idénticos, `sum(p.requires_grad) == 0` en componentes congelados y `protocol_sha256`.

#### Especificación de `scripts/lock_phase3.py`
Implementa dos subcomandos deterministas para cerrar el vacío de procedencia detectado en `c85d1f7` (`audit.json:154` registraba el commit previo `933850f`):
1. **`--pre-run` (antes de cualquier inferencia o entrenamiento GPU):**
   - Exige árbol Git limpio sobre `pcl/`, `scripts/`, `tests/` y `docs/` (si hay cambios sin confirmar, aborta salvo bandera explícita `--exploratory` que redirige todo a `results/exploratory/`).
   - Comprueba explícitamente que no existen referencias activas a `qqp/validation` en las configuraciones confirmatorias de Track A.
   - Empaqueta determinísticamente (marca temporal ZIP `1980-01-01 00:00:00`) `pcl/*.py`, `tests/*.py`, `scripts/*.py`, `requirements-study.txt` y los `6` documentos vinculantes de Fase 3 en **`results/phase3/pre_run_source.zip`**, registrando `pre_run_source_sha256`, `protocol_sha256` (hash de los esquemas de evaluación y escalares congelados) y `pre_run_commit` en `results/phase3/lock_state.json`.
2. **`--finalize` (Etapa 3.4):**
   - Valida que los **`228` artefactos previos** de `results/SHA256SUMS` (`198` de Fases 0–1 + `30` de Fase 2) coincidan bit a bit con disco (`ValueError` inmediato si alguno cambió).
   - Invoca `verify_phase3.verify(FOLDER)` y vuelve a empaquetar las fuentes en **`results/phase3/source.zip`**, exigiendo **`sha(source.zip) == pre_run_source_sha256`** (garantía criptográfica contra modificaciones post-hoc del código entre entrenamiento/inferencia y auditoría).
   - Registra `pcl/provenance.py:identify()` de todos los checkpoints usados, versiones de `torch`, `transformers`, `numpy`, `pyarrow`, `scikit-learn`, `scipy`, y el commit limpio alineado en **`results/phase3/audit.json`**.
   - Actualiza atómicamente `results/SHA256SUMS` preservando las `228` líneas históricas y añadiendo todos los archivos de `results/phase3/` (verificable luego de forma independiente por `scripts/verify_results.py`).

---

## 2. Qué resultados esperar (Matriz maestra de puertas Go/No-Go y mapeo Q1–Q7)

### 2.1 Matriz maestra de puertas Go/No-Go

| Puerta | Etapa | Métricas exactas | Umbral de paso (Go) | $N$ mínimo y unidad | Semillas | Familia Holm ($M$, $\alpha_1$) | Q1–Q7 que resuelve |
|---|---|---|---|---|---|---|---|
| **`G-ENG-v3`** | `3.0A` | Cobertura `pytest` activa; llamadas de red HF; invariantes de código | `100 %` verde (`46` previas + `17` `pcl/` + `4` `scripts/`); `0` llamadas HF; `pre_run_source.zip` OK | Suite unitaria CPU | Determinista | No aplica *(ingeniería)* | **Q7** |
| **`G-DIAG-J`** | `3.0A` | Varianza centrada blanqueada `test/fit` (`r <= 58`); paridad `.pt`; clústeres `PAWS-Wiki` | `test_var <= 2,0× fit_var`; `100 %` paridad `R@5` + `R@1/10/MRR@10`; `>= 1.792` clústeres (`0` solape QQP) | `384/128/256` (`JEPA`); `2.228` (`PAWS`) | Determinista | No aplica *(diagnóstico CPU)* | **Q1, Q3, Q7** |
| **`G-SYS-0`** | `3.0B` | Paridad eager `12`-tok (`0.6B`/`1.7B`); deriva térmica; VRAM pico en `6` celdas | Paridad exacta `12/12`; `median(21..30)/median(1..10) <= 1,15` (`> 1,10` pausa `30 s`); `<= 7,5 / 8,0 GiB` | `6` celdas × `n=30` ensayos A/B | Orden aleatorio contrabalanceado | No aplica *(higiene física)* | **Q6** |
| **`G-READER-0` (`E-P3-1`)** | `3.0B` | Exactitud oráculo `.casefold()` en `binding_data` y `LongStream` (`0.6B/1.7B`, `thinking=F/T`) | Define qué `(modelo, thinking)` alcanza **`>= 80,0 %`** suelo sin comprimir (`< 70 %` en `1.7B` = Res. `0.3`) | `N=512` (`binding`); `N=256` (`LongStream`) | `1` semilla | Descriptivo *(puerta 0B)* | **Q2, Q6** |
| **`G-MIG-v3`** | `3.1A` | **`C_A1`:** `MPNet->MiniLM` (`n=50`, CSLS) `PAWS`<br>**`C_A2`:** `MPNet->MiniLM` (`n=300`, `ridge`) ambos corpus<br>**`C_A3`:** no-ridge vs `zero_prior_ridge` (`n=50`, `R@5`)<br>**`C_A4`:** `MiniLM->MPNet` (`n=300`, `ridge`) | `C_A1`: `>= 85 %` `R@1` y `R@5` nativo<br>`C_A2`: `>= 95 %` `R@1` y `R@5` nativo<br>`C_A3`: `CI_low > 0, p_holm < 0,05`<br>`C_A4`: `>= 85 %` `R@5` nativo | `N >= 512` clústeres/test (`1.024` cal, `10k` banco) | `{7, 17, 29}` | **$M = 4$** ($\alpha_1 = 0,0125$) | **Q3, Q7** |
| **`G-READ-v3`** | `3.1A` | **`C_B1`:** Track B oráculo vs `deranged`<br>**`C_B2`:** Acoplado `Top-1 -> Track B` vs `deranged` | Prerreq: `R@1(n=300) >= 70 %`, nativo OOD `>= 85 %`<br>`C_B1`: `>= 85 %` nativo (`>= 75 %` abs) y `>= +60 pp`<br>`C_B2`: `>= 85 %` de `(R@1 × Oráculo)` y `>= +50 pp` | `N = 256` sujetos/estrato (`2` familias, `2` fraseos OOD) | `{7, 17, 29}` | **$M = 2$** ($\alpha_1 = 0,0250$) | **Q2, Q3** |
| **`G-TEMP-v3`** | `3.1B` | **`C_T1`:** `10 %` omisión (`k=1`) `two_hop` sel. y `FAR`<br>**`C_T2`:** `10 %` misbinding `unknown FAR`<br>**`C_T3`:** `10 %` misbinding `delayed` y `compare`<br>+ `0 %` limpio; `25 %`; `stable (t>=20,50)`; simétricas | `C_T1`: `two_hop >= 92,0 %` (cob. `>= 78 %`), `FAR <= 2,0 %`<br>`C_T2`: `unknown FAR <= 5,0 %` (vs `19,79 %`)<br>`C_T3`: `delayed >= 85,0 %` y `compare >= 85,0 %`<br>Limpio `>= 99 %` (`FAR <= 1 %`); `25 % FAR <= 5 %`; `stable`/sim. `>= 98 %` (`<= 1 %` abst. falsa) | `N = 256` mundos (`N = 128` `Cal` disjunto) | `{7, 17, 29}` | **$M = 4$** *(compartido con `G-EXTRACT-v3`)* ($\alpha_1 = 0,0125$) | **Q1, Q4, Q7** |
| **`G-EXTRACT-v3`** | `3.1B` | **`C_T4`:** `stream_v3` natural extremo a extremo + F1 tripletas + `entity_linker` + VRAM | F1 `>= 85,0 %`; `entity_linker >= 90,0 %`; `C_T4`: `two_hop` sel. `>= 90,0 %` (`bruta >= 80 %` limpio) y `FAR <= 5,0 %` (`10 %` ruido, `p_holm < 0,05`); VRAM `<= 7,5 GiB` | `N = 256` mundos prosa natural | `{7, 17, 29}` | **`C_T4`** dentro de **$M = 4$** ($\alpha_1 = 0,0125$) | **Q4, Q5, Q7** |
| **`G-OAKS-DIAG`** | `3.1B` | Matriz `2×2` (`Curado/Bruto × LLM/Simbólico`) con arreglo `"same"` (`OAKSB04..11`) | Diagnóstico de atribución (Trampa A); **no bloquea `3.3A`** | `128` Qs (`8` flujos) | Determinista | Descriptivo *(diagnóstico)* | **Q5, Q7** |
| **`G-QCAM-v2` (`E-P3-2`)** | `3.2` | **`C_Q1` (Rég. A):** `both_exact` vs `deranged`<br>**`C_Q2` (Rég. B OOD):** `exact`, `swapped` vs `pooled_MPNet`<br>+ carga y VRAM | `C_Q1`: `>= 85,0 %` (`>= 218/256`) en **3/3** semillas, `>= +60,0 pp`<br>`C_Q2`: `exact >= 80,0 %` (`>= 410/512`) y `swapped >= 85,0 %` (`>= 218/256`) en **3/3**, `>= +20,0 pp`<br>Carga `<= 64×` UTF-8; VRAM `<= 7,5/8,0 GiB` | `N = 256` pares / `512` consultas | `{7, 17, 29}` | **$M = 2$** ($\alpha_1 = 0,0250$) | **Q2, Q6** |
| **`G-EXT-v3`** | `3.3A` | **`C_E1`:** Global vs RAG plano BM25+MPNet<br>**`C_E2`:** Estratos actualizados/conflictivos vs RAG plano<br>**`C_E3`:** `Abstention FAR` vs RAG plano | `C_E1`: `>= +5,0 pp` (`CI_low > 0, p_holm < 0,05`)<br>`C_E2`: `>= +10,0 pp` (`CI_low > 0, p_holm < 0,05`)<br>`C_E3`: `FAR <= 5,0 %` (o `<` RAG con pérdida respondibles `<= 2,0 pp`) | `N >= 256` ítems `FactConsolidation` (`100–128` `LongMemEval-S` cond.) | Determinista / `3` semillas si ruido | **$M = 3$** ($\alpha_1 = 0,0167$) | **Q5, Q7** |
| **`G-SYS-1` (`E-P3-3`)** | `3.3B` | **`C_Q3`:** Calidad vs Lectura Selectiva y `deranged` (sin regex/`BeliefStore`)<br>**`C_Q4`:** Pareto `e2e_p95`, VRAM y almacenamiento | `C_Q3`: `>= 95,0 %` de Lectura Selectiva y `>= 80,0 %` abs, `>= +50,0 pp` vs `deranged` (`p_holm < 0,05`)<br>`C_Q4`: `e2e_p95 <= 0,55×` texto `L=2048` Y `<= 1,00×` Lectura Selectiva (`n=30`, `p_holm < 0,05`); `<= 64×` UTF-8; VRAM `<= 7,5/8,0 GiB` | `N = 256` mundos (`LongStream-2048`), `n = 30` latencia | `{7, 17, 29}` | **$M = 2$** ($\alpha_1 = 0,0250$) | **Q2, Q6** |

### 2.2 Segregación estricta de diagnósticos secundarios / descriptivos

Todas las métricas que no forman parte de los contrastes primarios (`C_A1..C_A4`, `C_B1..C_B2`, `C_T1..C_T4`, `C_E1..C_E3`, `C_Q1..C_Q4`) quedan explícitamente etiquetadas como **diagnósticos secundarios/exploratorios** y **no** entran en las familias Holm-Bonferroni confirmatorias:
- En **Q3-A (`G-MIG-v3`)**: `R@10`, `MRR@10`, brecha `cosine` frente a `CSLS`, anclas `n ∈ {0, 10}`, descomposición `PCA-384(MPNet)` y brazo de estrés `text_jepa`.
- En **Q3-B (`G-READ-v3`)**: desglose por familia (`materials` vs `roles`), comparación con `Track A Top-1 -> Texto recuperado` y curva `n ∈ {50, 100, 300}`.
- En **Q1/Q4/Q5 (`G-TEMP-v3`)**: estrés al `25 %` de ruido, curva de sensibilidad multi-testigo `k=2` (`rho ∈ {0, 0,5}`), tabla `G-OAKS-DIAG` (`2×2` Trampa A) y desglose de `extract_fail_rate`.
- En **Q5/Q7 (`G-EXT-v3`)**: ablaciones de control (prior vacío, solo recencia, sesiones permutadas, techo de contexto/extracción oráculo) y sonda condicional `LongMemEval-S` (`N=100–128`) cuando actúe como acompañante secundario de `MemoryAgentBench FactConsolidation`.
- En **Q2/Q6 (`E-P3-1` / `E-P3-2` / `E-P3-3`)**: tabla de separación `E-P3-1` (`0.6B` vs `1.7B`), curvas de pérdida por paso y varianza entre semillas.

---

## 3. Qué testear (Suite de pruebas unitarias, integridad estadística y auditoría de procedencia)

### 3.1 Cobertura obligatoria de la Etapa 3.0A (`17` módulos `pcl/` activos + `4` `scripts/` críticos)

En `c85d1f7`, la auditoría forense registró `46` pruebas `pytest` en verde sobre `26/59` módulos `pcl/`, dejando sin pruebas `33/59` módulos `pcl/` y `7/7` `scripts/` (ver [FASE3_DIAGNOSTICO_Y_AUDITORIA.md](FASE3_DIAGNOSTICO_Y_AUDITORIA.md)). Siguiendo la resolución `FM-3.8` (`Voto V3.1`), la Etapa 3.0A **no bloquea `E-P3-1`** en los `25` módulos piloto/gráficos retirados de Fase 1 ni en los `3` scripts auxiliares de graficado (`digit_probe.py`, `plot_global_readers.py`, `plot_phase2_hardware.py`), sino que exige cobertura unitaria al `100 %` sobre los **`17` módulos activos `pcl/`** y **`4` `scripts/` críticos**:

| Bloque | Módulo / Script | Estado en `c85d1f7` | Pruebas unitarias obligatorias de Etapa 3.0A (`pytest`, CPU offline) |
|---|---|---|---|
| **Sistemas / Q6** | [`pcl/breakeven.py`](../pcl/breakeven.py) | `0` pruebas | `verify_graph`, vida útil del tensor `positions`, aislamiento de caché única (`oracle` liberado antes de `text`), rejilla restringida de `6` celdas, guardia `n >= 30`, lógica de enfriamiento `> 1,10` y fallo `> 1,15`. |
| **Sistemas / Q6** | [`pcl/hardware_gate.py`](../pcl/hardware_gate.py) | `0` pruebas | Paridad numérica de `sparse_loss` (entropía cruzada troceada con checkpointing) frente a `F.cross_entropy` en FP32 dentro de tolerancia. |
| **Sistemas / Q6** | [`pcl/hardware.py`](../pcl/hardware.py) | `0` pruebas | Selección de configuración micro-lote y validación de techo VRAM (`<= 7,5 GiB` / `<= 8,0 GiB`) sin cargar pesos reales. |
| **Sistemas / Q6** | [`pcl/kv_fallback.py`](../pcl/kv_fallback.py) | Parcial (`rotation`) | `SelectedPositions`, `cache_blocks`, `restore`, `blend` y paridad de bloque único en tensores sintéticos (sin ejecutar `CacheBlend` en GPU). |
| **Sistemas / Q2/Q6** | [`pcl/qcam.py`](../pcl/qcam.py) | Parcial (`__init__/forward`) | Paridad `.strip().casefold()` (`qcam.py:122`), permutación `derange` disjunta por pares (`pair_id[donor] != pair_id[target]`, `qcam.py:116-117`), `Q-CAM v2` formas de ventana `448`/`stride=64`, PE global, RMS-norm y puerta acotada. |
| **Migración / Q3** | [`pcl/phase2_geometry.py`](../pcl/phase2_geometry.py) | `0` pruebas | Disjunción estricta `fit/val/test`, lógica de truncamiento adaptativo `r_eff <= 58` (`var_fit >= shrinkage_floor`) y estabilidad `test_var <= 2,0× fit_var`. |
| **Migración / Q3** | [`pcl/unpaired_migration.py`](../pcl/unpaired_migration.py) | `0` pruebas | Filtro `questions()`, comprobación de disjunción por clúster y rechazo explícito de reutilización de `QQP validation` en Fase 3. |
| **Migración / Q3** | [`pcl/migration_reader.py`](../pcl/migration_reader.py) | `0` pruebas | Disjunción de sujetos entre calibración/entrenamiento y test OOD, más control `deranged` disjunto por pares. |
| **Migración / Q3** | [`pcl/migration.py`](../pcl/migration.py) | Parcial (`geodesic/whitened`) | Cálculo exacto de `R@1`, `R@5`, `R@10`, `MRR@10` (`cosine` y `CSLS`), `zero_prior_ridge`, reejecución `.pt` sin GPU y auditoría de disjunción `PAWS-Wiki`. |
| **Lectura / Q2/Q3** | [`pcl/reader.py`](../pcl/reader.py) | Parcial (`Projector/batch`) | `Projector.condition`, `fingerprint`, `derange` y evaluación en familias no cromáticas (`materials`, `roles`) con fraseos OOD. |
| **Temporal / Q4/Q5** | [`pcl/temporal_search.py`](../pcl/temporal_search.py) | `0` pruebas | Filtrado `ACTIVE` previo al ranking RRF de 3 canales, expansión multi-salto y ruta sin diccionario `aliases` oráculo (`entity_linker`). |
| **Temporal / Q4** | [`pcl/support_gate.py`](../pcl/support_gate.py) | `0` pruebas | Monotonía creciente (no invertida) de `AdaptiveSupport.margin`, calibración cuantílica ACI en mezcla de condiciones y $\Delta_{\text{PMI}}$ frente a `"Unknown"`. |
| **Temporal / Q4** | [`pcl/stream_v2.py`](../pcl/stream_v2.py) | Parcial (`world(0)`) | Bucles de omisión (`10 % / 25 %`), misbinding consistente por correferencia (`10 % / 25 %`), hechos `stable (t >= 20, 50)`, relaciones simétricas y partición `Cal` `N=128` (`seed + 1000`). |
| **Temporal / Q4** | [`pcl/belief_store.py`](../pcl/belief_store.py) | Parcial (`add/revise`) | Revisión log-odds, histéresis de sobrescritura con `<= 3` escalares (`kappa = 1,0`) y guardas contra entradas inválidas o ciclos en `versions`. |
| **Externos / Q5** | [`pcl/oaks_phase2.py`](../pcl/oaks_phase2.py) | Parcial (`1` caso) | Corrección `"Equal" -> "same"` solo bajo bandera de Fase 3, separación `2×2` Trampa A y fronteras de extracción en fragmentos brutos. |
| **Estadística / Q7** | [`pcl/stats.py`](../pcl/stats.py) | Parcial (`1` caso const.) | Validación de dimensiones `1D`/`2D`, rechazo de `NaN`/`Inf`, `draws < 2`, promediado por unidad entre semillas e intervalos estocásticos. |
| **Protocolo / Q7** | [`pcl/protocol.py`](../pcl/protocol.py) | Cubierto (`validate_panel`) | Mantener cobertura completa de `validate_panel(minimum=256)` incluyendo casos de duplicado intra-semilla y desajuste de ítems entre semillas. |
| **Scripts críticos (4)** | `verify_phase2.py`, `lock_phase2.py`, `verify_results.py`, `verify_continual.py` | **`0/4`** pruebas | Arreglo `lock_phase2.py:40` (`hardware["pass"] == False`), ejecución offline de `verify_results.py`, `verify_continual.py` y `verify_phase2.py` sobre fixtures temporales, más pruebas unitarias de los nuevos `verify_phase3.py` y `lock_phase3.py`. |

### 3.2 Reglas estadísticas inviolables

1. **Tamaño muestral e independencia ([pcl/protocol.py](../pcl/protocol.py)):** Mínimo **$N \ge 256$ unidades primarias de muestreo independientes por estrato** (`N >= 512` clústeres en `G-MIG-v3`, `256` pares en `E-P3-2`, `256` mundos en `G-TEMP-v3`/`E-P3-3`, `>= 256` ítems/sesiones en `G-EXT-v3`). Queda prohibido inflar $N$ multiplicando por el número de semillas o tratando turnos correlacionados de un mismo historial como unidades independientes.
2. **Replicación y bootstrap pareado por unidad ([pcl/stats.py](../pcl/stats.py)):** Todas las corridas estocásticas de entrenamiento, ruido o migración ejecutan **`3` semillas prerregistradas `SEEDS = (7, 17, 29)`** sobre IDs de ítem emparejados. El diferencial `(tratamiento - control)` se promedia primero entre semillas **dentro de cada unidad primaria** antes de ejecutar **`10.000` réplicas bootstrap** (`2.000` mínimo permitido únicamente en pruebas intermedias).
3. **Control FWER Holm-Bonferroni ($\alpha = 0,05$, bilateral):** Aplicado estrictamente por familia confirmatoria prerregistrada $M \in \{2, 3, 4\}$ (`M=4` $\Rightarrow \alpha_1 = 0,0125$; `M=3` $\Rightarrow \alpha_1 = 0,0167$; `M=2` $\Rightarrow \alpha_1 = 0,0250$). Las afirmaciones de superioridad (`C_A3`, `C_B1..2`, `C_T1..4`, `C_E1..3`, `C_Q1..4`) requieren superar el umbral cuantitativo **y** alcanzar `CI_low > 0` con `p_holm < 0,05`.
4. **Prohibición de selección post-hoc:** Queda prohibido promover máximos retrospectivos tipo `best_r5` ([scripts/verify_phase2.py:118-146](../scripts/verify_phase2.py#L118-L146)) o ajustar prompts/umbrales sobre fallos del conjunto de test. Todo método candidato (`C_A3`) o hiperparámetro (`<= 3` escalares de `G-TEMP-v3`) debe seleccionarse únicamente en la partición disjunta de calibración (`1.024` clústeres en Track A; `N >= 128` `Cal` en `G-TEMP-v3`) y congelarse por SHA-256 antes de puntuar en test.

### 3.3 Auditoría de procedencia y cortafuegos Trampas A, B y C

- **Invariantes de peso y código (`pcl/provenance.py`):**
  - Verificación `pre_run_source.zip == post_run_source_sha256` y `protocol_sha256` vía `scripts/lock_phase3.py`.
  - Igualdad exacta de `decoder_sha256` y `encoder_sha256` antes y después de cada corrida (`pcl/provenance.py:identify()`), además de aserción `sum(p.requires_grad) == 0` sobre todos los pesos congelados.
  - Intangibilidad absoluta de los **`228` artefactos históricos** registrados en [`results/SHA256SUMS`](../results/SHA256SUMS) y de todos los JSON de `results/phase2/`.
- **Cortafuego Trampa A (Separación simbólico-latente):** Toda memoria basada en `BeliefStore`, `TemporalSearch`, `SupportGate`, grafos de entidades o recuperación BM25/densa se etiqueta exclusivamente como **Plano de Control Bitemporal No Latente** (o **Lector LLM Congelado sobre Texto Recuperado**). Cualquier brazo híbrido que reclame ganancia latente debe superar una **ablación anti-trivialidad de 3 brazos** (`Control-Plane-Only` vs `Latent-Only` vs `Combined`, exigiendo `Combined - Control-Plane-Only >= +10,0 pp` con `CI_low > 0`). En `E-P3-3` (`Q-CAM v2`), queda prohibida la presencia de planificadores regex o diccionarios `aliases` dentro del brazo latente.
- **Cortafuego Trampa B y C:** Cero horas GPU en los brazos cerrados por `V8`/`V3.3`, cero reutilización de `QQP validation` y cuarentena inmediata en `exploratory/` ante cualquier árbol sucio o inspección previa del panel de prueba (`G-OAKS-DIAG` permanece marcado como diagnóstico).

---

## 4. Qué hacer según los resultados obtenidos (Árbol maestro de decisiones y matriz de publicación)

### 4.1 Diagrama maestro de decisiones de extremo a extremo

```mermaid
flowchart TD
    S30A["Etapa 3.0A: G-ENG-v3 y G-DIAG-J en CPU (0,00 GPU-hr)"] -->|"PASS: pytest 100%, r<=58, PAWS>=1792, pre_run_source OK"| S30B["Etapa 3.0B: G-SYS-0 6 celdas n=30 y E-P3-1 (0,85 GPU-hr)"]
    S30A -->|"FAIL"| HALT0["Bloqueo 3.0A: corregir deuda de pruebas o CPU antes de usar GPU (0,00 GPU-hr)"]

    S30B -->|"G-SYS-0 FAIL o >125%"| HALT_SYS["Revisar aislamiento single-cache o deriva WDDM antes de E-P3-2"]
    S30B -->|"G-SYS-0 PASS y E-P3-1 Res. 0.1 o 0.2 (>=80%)"| PAR_RUN["Desbloqueo de Etapas 3.1A, 3.1B y 3.2"]
    S30B -->|"E-P3-1 Res. 0.3: 1.7B < 70% en LongStream"| NOCOMP["Cancelar E-P3-2 y E-P3-3 (0,00 GPU-hr) - Ruta Bitemporal + Migracion"]

    PAR_RUN --> S31A["Etapa 3.1A: G-MIG-v3 y G-READ-v3 (<= 3,50 GPU-hr)"]
    PAR_RUN --> S31B["Etapa 3.1B: G-TEMP-v3 k=1, G-EXTRACT-v3 1.7B, G-OAKS-DIAG (<= 2,30 GPU-hr)"]
    PAR_RUN --> S32["Etapa 3.2: Q-CAM v2 E-P3-2 128d <=64x (<= 2,00 GPU-hr)"]
    NOCOMP --> S31A
    NOCOMP --> S31B

    S31A -->|"G-MIG-v3 PASS y G-READ-v3 PASS"| MIG_A["Branch A-Mig: migracion 768->384 y lectura acoplada OOD"]
    S31A -->|"G-MIG-v3 MPNet->MiniLM PASS, falla C_A4 o G-READ-v3"| MIG_B["Branch B-Mig: ley asimetrica 768->384; limite 384->768"]
    S31A -->|"G-MIG-v3 FAIL en PAWS/Factual (o R@1 < 70%)"| MIG_C["Branch C-Mig: acantilado natural en migracion y aborto Q3-B"]

    S31B -->|"G-TEMP-v3 PASS y G-EXTRACT-v3 PASS"| S33A["Etapa 3.3A: G-EXT-v3 FactConsolidation y LongMemEval-S cond. (<= 4,00-4,50 GPU-hr)"]
    S31B -->|"G-TEMP-v3 FAIL o G-EXTRACT-v3 FAIL"| BR_3C["Branch 3C: bloquear descarga externa (0,00 GPU-hr a 3.3A)"]

    S33A -->|"G-EXT-v3 PASS (C_E1..C_E3)"| BR_3A["Branch 3A: Control bitemporal vence a RAG plano en benchmark externo"]
    S33A -->|"G-EXT-v3 FAIL (+5/+10 pp)"| BR_3B["Branch 3B: frontera externa sub-2B atribuida por techo oraculo"]

    S32 -->|"Regimen A y B PASS en 3/3 semillas"| S33B["Etapa 3.3B: E-P3-3 LongStream-2048 vs Lectura Selectiva (<= 3,00 GPU-hr)"]
    S32 -->|"FAIL en >= 1/3 semillas"| RULE_C1["Activar Rule C1 + Rule C2: cierre definitivo Q-CAM; Lectura Selectiva ganadora"]

    S33B -->|"G-SYS-1 PASS (C_Q3 y C_Q4)"| LAT_PASS["Compresion Pareto-viable <=64x y <=1,00x Lectura Selectiva"]
    S33B -->|"G-SYS-1 FAIL"| RULE_C1

    MIG_A --> S34["Etapa 3.4: verify_phase3.py, lock_phase3.py y verify_results.py (0,00 GPU-hr)"]
    MIG_B --> S34
    MIG_C --> S34
    BR_3A --> S34
    BR_3B --> S34
    BR_3C --> S34
    LAT_PASS --> S34
    RULE_C1 --> S34

    S34 -->|"G-EXT-v3 PASS + G-MIG-v3 PASS + Q-CAM/G-SYS-1 PASS"| RAMA_A["Rama A: Confirmacion completa de los tres pilares"]
    S34 -->|"G-EXT-v3 PASS + G-MIG-v3 PASS + Rule C1 (Q-CAM/G-SYS-1 FAIL)"| RAMA_B["Rama B: Victoria control bitemporal + migracion; compresion latente cerrada"]
    S34 -->|"G-TEMP/EXTRACT PASS + (G-EXT-v3 FAIL o Res. 0.3)"| RAMA_C["Rama C: Control interno y migracion OK; frontera externa sub-2B"]
    S34 -->|"G-TEMP-v3 FAIL o G-MIG-v3 FAIL"| RAMA_D["Rama D: Ley de frontera negativa de alto rigor"]
```

---

### 4.2 Matriz de contingencia cruzada y reglas de decisión (`Rule C1/C2`, externos y Línea C)

| Punto de decisión / Resultado observado | Regla activada | Acción inmediata obligatoria | Impacto en etapas y presupuesto |
|---|---|---|---|
| **`E-P3-1` Resultado `0.1`** (`0.6B < 80 %` en `LongStream`; `1.7B >= 80 %`) | Enrutamiento a `1.7B` | Descalificar `0.6B` de `E-P3-3`. Verificar `G-HW` de `1.7B` en caché única (`<= 8,0 GiB`, `<= 0,55×`): si pasa, entrenar `E-P3-2` en `1.7B`; si falla `G-HW`, cancelar `E-P3-2/3`. | `0,00 GPU-hr` en `3.2/3.3B` si `1.7B` no pasa `G-HW` |
| **`E-P3-1` Resultado `0.2`** (`0.6B thinking=True >= 80 %`, `False < 80 %`) | Enrutamiento a `0.6B` CoT | Confirmar `0/768` por restricción zero-CoT. Ejecutar `E-P3-2` en `0.6B`; si pasa, `E-P3-3` compite contra `0.6B (thinking=True)` Lectura Selectiva en exactitud y `e2e_p95`. | Mantiene tope `<= 2,00` (`3.2`) + `<= 3,00` (`3.3B`) |
| **`E-P3-1` Resultado `0.3`** (`1.7B thinking=True < 70 %` en `LongStream`) | **Cierre de compresión** | Cancelar permanentemente `E-P3-2` y `E-P3-3` (`0,00 GPU-hr`). Enrutar toda lectura de memoria vía `BeliefStore` + Lectura Selectiva (`Rule C2`). | Ahorra hasta `5,00 GPU-hr` |
| **`E-P3-2` falla Régimen A o B en `>= 1/3` semillas** (o **`E-P3-3` falla `C_Q3`/`C_Q4`**) | **`Rule C1` + `Rule C2`** | Retirar permanentemente `Q-CAM` y la compresión por tokens blandos de contexto largo (`0,00 GPU-hr` adicionales). Adoptar **`Rule C2`**: **Lectura Selectiva (`K_tok <= 300` o `600–1.000` sobre Plano de Control Bitemporal No Latente + `Qwen3-1.7B`/`0.6B`)** como único lector ganador. | Libera hasta `3,00 GPU-hr` (permite `<= 4,50 GPU-hr` en `3.3A`) |
| **`Track A` `R@1(n=300) < 70 %`** en una dirección (o `Projector` nativo `< 85 %` OOD) | Bloqueo `Q3-B` | Prohibir el entrenamiento `G-READ-v3` en esa dirección (`MiniLM -> MPNet` excluida si `< 70 %`), o abortar `G-READ-v3` tras verificación nativa. | Ahorra hasta `1,50 GPU-hr` (`Branch B-Mig` o `C-Mig`) |
| **`G-TEMP-v3` o `G-EXTRACT-v3` FAIL** (`Branch 3C`) | Bloqueo externo | Prohibir descarga de Etapa 3.3A (`HF_HUB_OFFLINE=1` intacto, `0,00 GPU-hr` en `G-EXT-v3`). Documentar cotas inferiores de testigo único `k=1` y misbinding sin diccionario `aliases`. | Ahorra `4,00–4,50 GPU-hr` |
| **Pre-vuelo `10` historiales de `LongMemEval-S` proyecta `> 4,50 GPU-hr`** | **Pivote a `FactConsolidation`** | Mantener **`MemoryAgentBench FactConsolidation`** (`N >= 256`, `<= 4,00 GPU-hr`) como único benchmark externo primario; abortar `LongMemEval-S` sin relajar el requisito de ingesta 100 % ciega a la consulta (prohibido filtrar turnos usando la pregunta). | Protege el techo duro `<= 16,00 GPU-hr` (`FM-3.3`) |
| **`E-P3-2` FAIL** y pregunta de reapertura de **Línea C (`V3.7`)** | **Aplazamiento `V3.7`** | Mantener Línea C cerrada en Fase 3 (`0,00 GPU-hr`). Solo puede proponerse una **enmienda separada de Fase 4** si `E-P3-2` falla **Y** una sonda diagnóstica en BERT neutro supera primero **`>= 90 %` de enlace OOD nativo (`>= 58/64` en ambas versiones)**. | `0,00 GPU-hr` en Fase 3; protege foco de portafolio |
| **Cualquier etapa proyecta `> 125 %` del presupuesto** (Semilla 1 o `10 %` inicial) | **Aborto por presupuesto** | Terminación limpia automática; clasificar la etapa en su rama negativa o de respaldo sin tomar presupuesto de etapas cerradas (`FM-3.9`). | Garantiza `<= 16,00 GPU-hr` totales |

---

### 4.3 Matriz de publicación garantizada (`Ramas A, B, C y D`)

El diseño del Consejo garantiza una contribución científica cerrada, verificable y publicable en cualquiera de las cuatro salidas posibles tras la Etapa 3.4:

| Rama final | Condición lógica de entrada | Estado Q1–Q7 | Argumento científico central publicable (con procedencia SHA-256 completa) |
|---|---|---|---|
| **Rama A — Confirmación completa de los tres pilares** | `G-EXT-v3` PASS $\land$ `G-MIG-v3` PASS $\land$ (`G-QCAM-v2` $\land$ `G-SYS-1` PASS) | Los 3 pilares validados (`Q1–Q7`) | **Arquitectura completa validada:** (1) Plano de control bitemporal no latente + extracción natural `Qwen3-1.7B` superando a RAG plano en `FactConsolidation`/`LongMemEval-S` (`>= +5/+10 pp`); (2) migración `MPNet -> MiniLM` sin reindexar en prosa natural (`PAWS-Wiki` + Paráfrasis Factuales, más lectura acoplada en `Branch A-Mig`); y (3) compresión latente `Q-CAM v2` Pareto-válida (`<= 64×` UTF-8, `<= 1,00×` Lectura Selectiva y `<= 0,55×` `L=2048` en `9,21 GiB`). |
| **Rama B — Victoria híbrida de control y migración; compresión latente cerrada** | `G-EXT-v3` PASS $\land$ `G-MIG-v3` PASS $\land$ (`G-QCAM-v2` FAIL $\lor$ `G-SYS-1` FAIL [`Rule C1`]) | Control (`Q4/Q5`) y migración (`Q3`) PASS; compresión (`Q2/Q6`) cerrada | **Síntesis limpia de sistemas y representación:** Cierra formalmente la compresión de contexto largo mediante tokens blandos y caché KV persistente (`Rule C1`, completando el `Voto V8`), demostrando que **Lectura Selectiva (`Rule C2`, `K_tok <= 300–1.000` sobre el Plano de Control Bitemporal No Latente)** domina en exactitud y eficiencia en GPU de `9,21 GiB`, junto a migración verificada `768 -> 384` sin reindexar (`Branch A-Mig` o `B-Mig`). |
| **Rama C — Control interno y migración en verde; frontera externa sub-2B** | (`G-TEMP-v3` $\land$ `G-EXTRACT-v3`) PASS $\land$ (`G-EXT-v3` FAIL [`Branch 3B`] $\lor$ `E-P3-1` Res. `0.3`) | Interno (`Q3/Q4`) PASS; externo (`Q5`) acotado | **Frontera cuantitativa de modelos sub-2B en mundo abierto:** Demuestra que la revisión bitemporal y la extracción natural funcionan en prosa controlada (`stream_v3`) y delimita con exactitud —mediante la ablación de Techo Oráculo— el punto en que la correferencia abierta y el ruido de `FactConsolidation`/`LongMemEval-S` impiden a un extractor congelado de `1.7B` superar a RAG sin estado. |
| **Rama D — Ley de frontera negativa de alto rigor** | `G-TEMP-v3` FAIL $\lor$ `G-MIG-v3` FAIL (`Branch 3C` y/o `Branch C-Mig`) | Leyes negativas unificadas (`Q1–Q7`) | **Artículo de falsación rigurosa:** Fija leyes exactas de imposibilidad y fronteras empíricas en cuatro ejes: (1) capacidad de vector único y enlace de roles (`V8`, `G-DIAG-J` `r <= 58`); (2) asimetría de rango en migración y acantilado adversarial `PAWS-Wiki` (`Branch C-Mig`); (3) límites Bayesianos de testigo único `k=1` y misbinding por correferencia sin diccionario `aliases` (`Branch 3C`); y (4) dominancia Pareto de Lectura Selectiva en `9,21 GiB` (`G-SYS-0`), con `100 %` de provenance prerregistrada y cero gasto en coste hundido. |
