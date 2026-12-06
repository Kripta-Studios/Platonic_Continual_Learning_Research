# Plan de Fase 3: Compresión de Contexto Largo, Capacidad del Lector Congelado y Puerta Condicional de `Q-CAM v2` (Q2, Q6 y Q7)

**Base evaluada:** commit `c85d1f7` (*Implementa y documenta los experimentos y resultados auditados de la fase 2*) · **Autoridad:** Carta de Consenso Vinculante del Consejo de Investigación de Fase 3 (`V3.1`, `V3.2`, `V3.3`, `V3.4`, `V3.10`) · **Envolvente hardware y offline:** `1× NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`12.227 MiB` VRAM total / `9.432 MiB` $\approx 9,21\text{ GiB}$ libres en [RUNTIME.md](RUNTIME.md); `11.561.598.976 B` libres al arranque de [`hardware.json`](../results/phase2/hardware.json); Windows WDDM, controlador `591.86`), intérprete `..\marine-echo-jepa\.venv\Scripts\python.exe` (Python `3.12.13`, PyTorch `2.11.0+cu128`, Transformers `5.17.0`), `HF_HUB_OFFLINE=1` obligatorio, topes de VRAM **`<= 7,5 GiB`** (`Qwen3-0.6B`) / **`<= 8,0 GiB`** (`Qwen3-1.7B` con aislamiento de caché única) y techo de cartera `<= 16,00 GPU-hr` (`0,85 GPU-hr` obligatorias en `Stage 3.0B` + `<= 2,00 GPU-hr` condicionales en `E-P3-2` + `<= 3,00 GPU-hr` condicionales en `E-P3-3`; máximo `5,85 GPU-hr`).  
**Checkpoints locales verificados:** `Qwen/Qwen3-0.6B` (`c1899de`), `Qwen/Qwen3-1.7B` (`70d244c`), `all-mpnet-base-v2` (`e8c3b32`), `platonic-captioner-photo/text_jepa` (`c93499d`), `paraphrase-multilingual-MiniLM-L12-v2` (`e8f8c21`).  
**Referencias cruzadas:** [Consejo de Fase 3 (ES)](CONSEJO_FASE3_ES.md) · [Diagnóstico y Auditoría (ES)](FASE3_DIAGNOSTICO_Y_AUDITORIA.md) · [Plan de Migración y Lectura (ES)](FASE3_PLAN_MIGRACION_Y_LECTURA.md) · [Plan de Memoria Temporal y Externos (ES)](FASE3_PLAN_MEMORIA_TEMPORAL_Y_EXTERNOS.md) · [Protocolo de Pruebas y Decisiones (ES)](FASE3_PROTOCOLO_PRUEBAS_Y_DECISIONES.md) · [Consejo de Fase 2 (ES)](CONSEJO_FASE2_ES.md) · [Ejecución de Fase 2 (ES)](PHASE2_EXECUTION_ES.md) · [Barrido hardware](../results/phase2/hardware.json) · [Puerta hardware](../results/phase2/hardware-gate.json) · [Puerta de enlaces](../results/phase2/binding-gate.json) · [Auditoría KV](../results/phase2/kv.json)

---

## Resumen ejecutivo y diagnóstico forense (`c85d1f7`)

Este documento operacionaliza las preguntas **Q6** (compresión de contexto largo y frontera de Pareto hardware), **Q2** (capacidad de lectura latente en LLM congelado y exclusión definitiva de códigos exactos) y **Q7** (rigor experimental, higiene de medida y reproducibilidad) en la campaña de Fase 3. El plan resuelve de forma determinista cuatro aparentes paradojas heredadas de Fase 2:

1. **Triaje `256/512` en [`binding-gate.json`](../results/phase2/binding-gate.json) (`Q-CAM` texto explícito):** `Qwen3-0.6B` obtuvo **`256/256 (100,0 %)`** en los ítems pares (`"For {a}, the assigned hue reads {x}."`) y **`0/256 (0,0 %)`** en los impares (`"{x.title()} designates {a}."` / `"Which shade designates {target}?"`). El análisis fila a fila de `binding-paired.jsonl.gz` demuestra que **`156/256 (60,9 %)`** de los fallos impares son **errores puros de capitalización** (`'Purple'` frente a `'purple'`) producidos al combinar `x.title()` ([pcl/binding_data.py:25](../pcl/binding_data.py#L25)), la instrucción literal ([pcl/reader.py:145](../pcl/reader.py#L145)) y comparación sensible a mayúsculas ([pcl/qcam.py:122](../pcl/qcam.py#L122)). Bajo `.casefold()`, la precisión real en texto explícito asciende a **`412/512 (80,47 %)`**; los **`100/256`** fallos restantes son **`92` ecos del nombre objetivo** (`73` completos y `19` primera palabra) y **`8` colores intercambiados** en Title Case, exponiendo un techo real de inversión sintáctica *zero-CoT* en `0.6B`.
2. **Triaje `0/768` en `LongStream` y `12/768` aciertos de subcadena en [`kv.json`](../results/phase2/kv.json):** En pasajes de `948–979` tokens (media `963,42`) con `5` sentencias soporte intercaladas entre `~115` distractores homogéneos, [`pcl/kv_fallback.py:167`](../pcl/kv_fallback.py#L167) fijó `enable_thinking=False` (inyectando `<think>\n\n</think>\n\n`). Sin fichas de razonamiento intermedio, `Qwen3-0.6B` se detiene tras el primer salto (`389/768 = 50,65 %` emiten `new` sin resolver `new -> c`) o repite el sujeto (`267/768 = 34,77 %`), arrojando `0/768` incluso en subcadena en texto completo. Por su parte, la aproximación KV Pre-RoPE (`CacheBlend`) duplicó las violaciones de formato (`"is based in"`: `30,47 % -> 61,20 %`; `**negrita**`: `3,39 % -> 13,02 %`), anulando en la comparación exacta [`kv_fallback.py:211`](../pcl/kv_fallback.py#L211) los **`12/768`** casos donde acertó la respuesta `c` (`11/12` gracias a que `supp[4]` caía en la cola `tokens[768:]` recalculada en fresco).
3. **Reconciliación `0,160x` ([`hardware.json`](../results/phase2/hardware.json)) frente a `1,607x` y `20.037x` ([`kv.json`](../results/phase2/kv.json)):** `hardware.json` aprobó `G-HW` (`16/45` celdas `<= 0,55x`; mejor punto en `L=2048, B=4, T_out=4` con **`0,1599x`** y sonda backward `1,2168 GiB`) únicamente al cruzar el régimen *compute-bound* por lote (`B * L >= 4096`). A `B=1, L <= 1024`, incluso el oráculo ideal de `16` tokens con coste cero falla (`1,0299x` en `T=4`; `0,9090x` en `T=16`). `kv_fallback.py` ejecutó en `B=1, L ≈ 963, T_out=12` y sustituyó un *prefill* SDPA vectorizado (`0,7244 s` media, `0,9054 s` p95) por `84,00 MiB` (`88.080.384 B`) de transferencia CPU→GPU síncrona, `28` rotaciones RoPE, una pasada completa de `768` tokens en capa 0 y **`27` llamadas eager en Python** sobre `76` tokens (`1,1522 s` media, **`1,4550 s` p95 = `1,6071x`**, `mean_ingest_s = 0,5514 s`, `R* = None`), ocupando `88.083.456 B = 84,0029 MiB` frente a `4.396,13 B` medios UTF-8 (**`20.036,61×`**). Además, [`pcl/breakeven.py:125-133`](../pcl/breakeven.py#L125-L133) sufrió deriva térmica con `repetitions = 5` (`0,0892 s -> 0,3082 s` en oráculo `L=2048` y `3,0612 s -> 3,9742 s` en texto `L=4096`) y `18/45` OOM artificiales por mantener simultáneamente residentes las cachés `oracle` y `text`.
4. **Invariante KV `0.6B` frente a `1.7B` y colapso de `Q-CAM` v1 (`141/512`, `103/512`, `56/512`):** La inspección de los `config.json` locales confirma que **`Qwen3-0.6B` y `Qwen3-1.7B` comparten topología KV idéntica** (`28` capas, `8` cabezas KV, `head_dim=128`, `151.936` vocabulario ligado), consumiendo exactamente **`114.688 B/token` (`112 KiB/tok`)** en BF16 (`3,461 GiB` base en `1.7B` frente a `1,154–1,217 GiB` en `0.6B`). Mientras tanto, `Q-CAM` v1 colapsó al suelo de entropía uniforme ($\ln(8)/2 = 1,0397\text{ nats/tok}$) con `82,0 %–87,9 %` de pares permutados con predicción idéntica y fuga de evaluación vía `slots.roll(1, 0)` ([pcl/qcam.py:116-117](../pcl/qcam.py#L116-L117)) por **seis defectos concretos de arquitectura, escala de salida, codificación posicional, presupuesto y partición sintáctica**.

### Cortafuegos de integridad científica (Trampas A, B y C)

- **Trampa A (Bypass simbólico):** Ningún componente léxico, relacional o de recuperación simbólica (`BeliefStore`, `TemporalSearch`, `SupportGate`, `exact_codes.py`) puede etiquetarse ni incrustarse dentro de `Q-CAM v2` como *"memoria latente"*. En `E-P3-3`, `Q-CAM v2` debe operar sin planificador simbólico, sin expresiones regulares y sin diccionario `aliases`, compitiendo contra el **Plano de Control Bitemporal No Latente + Lectura Selectiva Recuperar-y-Leer**.
- **Trampa B (Coste hundido):** Se asignan **`0,00 GPU-hr`** a hipótesis ya cerradas por la evidencia de Fases 1–2 (`Voto V8` y `V3.3`): claves exactas de 4 dígitos en `Q-CAM` (`E-P3-4`), reintento de `CacheBlend` Pre-RoPE (`B=4, L=2048`), compresión de hechos cortos o `B=1, L <= 1024`, y evaluación de `Q-CAM v2` sin acreditar primero `>= 80,0 %` en texto sin comprimir (`G-SYS-1` Criterio 1).
- **Trampa C (Fuga exploratorio → confirmatorio):** Ninguna tasa se repara ajustando plantillas tras inspeccionar fallos de test. Toda corrida confirmatoria de `E-P3-1`, `E-P3-2` y `E-P3-3` exige congelar **`pre_run_source.zip` + `protocol_sha256`** sobre árbol Git limpio mediante `scripts/lock_phase3.py` antes de la inferencia de prueba (cuarentena en `exploratory/` en caso contrario).

---

## 1. Qué hacer y cómo

La ejecución del bloque Q2/Q6/Q7 sigue cuatro fases secuenciales con compuertas bloqueantes estrictas: **cierres inmediatos sin gasto (`V3.3`)**, **higiene de sistemas y capacidad de lector en texto (`Stage 3.0B`: `G-SYS-0` + `E-P3-1`)**, **reintento diagnóstico único acotado de `Q-CAM v2` (`Stage 3.2`: `E-P3-2`)** y **evaluación condicional a escala `L=2048` frente a Lectura Selectiva (`Stage 3.3B`: `E-P3-3`)**.

### 1.1 Cierres definitivos de partida (`V3.3`, `0,00 GPU-hr`)

Antes de ejecutar cualquier prueba en GPU, quedan **permanentemente cerrados** tres frentes por dominancia de Pareto y Trampa B:

1. **Retiro permanente de `E-P3-4` (claves exactas de 4 dígitos en memoria latente, `0,00 GPU-hr`):**
   - Aun si `Q-CAM v2` superara el enlace semántico, `K=16` ranuras BF16 (`32.768 B` en `1024d` o `24.576 B` en `768d`) más los estados pre-almacenados (`~260–512 KiB` en `L=2048`) amplían el almacenamiento en **`12.288×–16.384×`** frente al esquema tipado [`pcl/exact_codes.py`](../pcl/exact_codes.py) (`uint16` de **`2 B/hecho`**, `200/200` exactos y `120/120` abstenciones) y **`600×–800×`** frente al texto UTF-8 (`~35,5–41 B`). Incluso la demostración posicional de 4 ranuras [`pcl/slot_stream.py`](../pcl/slot_stream.py) (`6.144 B`, `200/200` solo bajo `" ".join(value)` y plantilla fija) cuesta `3.072×` más que `uint16`. El almacenamiento de códigos exactos de alta entropía queda asignado de forma permanente al sustrato simbólico (`uint16` / texto UTF-8).
2. **Retiro permanente de `CacheBlend` Pre-RoPE KV (`B=4, L=2048`, `0,00 GPU-hr`):**
   - A `L=2.048`, la caché Pre-RoPE BF16 (`114.692 B/tok` incluyendo `int32` ID) requiere **`224,0 MiB` por pasaje** (`20.037×` texto UTF-8; `2,24 TB` para `10.000` pasajes y `112,0 MiB` = `10.018×` incluso en INT8), violando el techo `<= 64×` de `G-SYS-1` en **`> 313×`**. A ello se suma la degradación intrínseca de seguimiento de instrucciones documentada en [`kv.json`](../results/phase2/kv.json) (`"is based in"` del `30,47 %` al `61,20 %`) y la imposibilidad física de amortizar descarga CPU→GPU en `B=1, L <= 1024` (`1,607x` p95, `R* = None`).
3. **Cuarentena de `Rule C3` fuera de Q1–Q7 (`0,00 GPU-hr`):**
   - La reutilización exacta de prefijos KV residentes en VRAM (`StaticCache` o árbol de prefijos sin aproximación por bloques Pre-RoPE y sin descarga a host) solo es físicamente viable como optimización efímera de *serving* conversacional multi-turno cuando el prefijo exacto compartido satisface $L_{\text{shared}} \ge 2048$ (o $B \cdot L_{\text{shared}} \ge 4096$) en $\ge 2$ turnos inmediatos dentro del techo de VRAM disponible (`~40k–51k` tokens totales en `0.6B` y `~28k–40k` tokens en `1.7B`). Queda explícitamente **en cuarentena fuera de las afirmaciones científicas Q1–Q7** y con presupuesto nulo en Fase 3.

### 1.2 Etapa 3.0B — Higiene de sistemas `G-SYS-0` (`<= 0,35 GPU-hr`) y Puerta 0B `E-P3-1` / `G-READER-0` (`<= 0,50 GPU-hr`)

**Prerrequisitos:** `G-ENG-v3` (suite `pytest` activa en verde al `100 %`, `0` llamadas de red HF) y `G-DIAG-J` aprobados en Etapa 3.0A. `HF_HUB_OFFLINE=1`.

#### Trabajo 1 — `G-SYS-0`: Refactorización y calibración térmica en `pcl/breakeven.py` (`<= 0,35 GPU-hr`)
1. **Aislamiento estricto de caché única:** Modificar [`pcl/breakeven.py`](../pcl/breakeven.py#L123-L149) para eliminar la co-residencia simultánea de `engines["oracle"]` y `engines["text"]` en VRAM (causa de los `18/45` OOM en Fase 2, incluido `L=4096, B=4` a `4,305 GiB`). En cada celda y cada ensayo pareado, construir `DecodeGraph` para un único brazo, capturar su traza, liberar el objeto (`del engine`), ejecutar `gc.collect()` y `torch.cuda.empty_cache()`, y solo entonces instanciar el otro brazo (o alternar en bloques pareados aleatorizados con un único `StaticCache` residente en VRAM cuando se evalúen ambos dentro del límite `<= 7,5 GiB` / `<= 8,0 GiB`, garantizando siempre que el máximo reservado corresponda a un solo motor).
2. **Barrido acotado a `6` celdas operativas activas:** En lugar de `45` celdas con `n=5`, ejecutar exactamente **`6` celdas representativas** de los regímenes reales de Fase 3, tanto en **`Qwen3-0.6B` (`<= 7,5 GiB`)** como en **`Qwen3-1.7B` (`<= 8,0 GiB`)**:
   - `(B=1, L=300, T_out=4)` y `(B=1, L=300, T_out=16)` — régimen de **Lectura Selectiva Recuperar-y-Leer** de salto único (`K_tok <= 300`).
   - `(B=1, L=1024, T_out=16)` — régimen de **Lectura Selectiva multi-salto** (`K_tok = 600–1.000`) y `LongStream-1024`.
   - `(B=1, L=2048, T_out=4)` y `(B=1, L=2048, T_out=16)` — régimen objetivo de compresión de pasaje único en `E-P3-3`.
   - `(B=4, L=2048, T_out=4)` — celda de referencia *compute-bound* de `G-HW` (`0,1599x` en `0.6B`; verifica si `1.7B` cabe en `<= 8,0 GiB` con caché única).
3. **Protocolo estadístico (`N >= 30`), control térmico y métricas desagregadas:**
   - Ejecutar `5` iteraciones de calentamiento seguidas de **`N >= 30` repeticiones temporizadas** con aleatorización / intercalado A/B (`oracle` vs `text`) y verificación de paridad exacta de `12` tokens entre CUDA Graph y generación *eager* (`graph_eager_parity_token_ids`).
   - Registrar en cada ensayo mediante `nvidia-smi` y `torch.cuda.mem_get_info()` la temperatura, potencia (W), reloj de GPU y VRAM pico reservada.
   - **Disparador de enfriamiento y puerta térmica:** Si la razón térmica entre el bloque final y el inicial supera `1,10`, activar pausa de enfriamiento de **`30 s`** y etiquetar la celda; se exige **paridad térmica `median(trials 21..30) / median(trials 1..10) <= 1,15`** para validar la celda.
   - Medir y reportar por separado **TTFT** (`prefill + 1er token` con `torch.cuda.synchronize()`), **TPOT** ($(t_{\text{e2e}} - t_{\text{ttft}}) / (T_{\text{out}} - 1)$), **E2E p95 y mediana** (con IC bootstrap al `95 %` en [`pcl/stats.py`](../pcl/stats.py)), y medir aparte la latencia del recuperador (`T_encode` en `all-mpnet-base-v2` GPU/CPU + `T_search` en `BeliefStore`/BM25/coseno sobre `10k–25k` docs, proyectada en **`~10–30 ms`** frente a `T_read`) para calcular el punto de equilibrio $R^* = \lceil C_{\text{ingest}} / (T_{\text{base}} - T_{\text{cand}}) \rceil$ tanto contra texto completo como contra Lectura Selectiva.

#### Trabajo 2 — `E-P3-1` (`G-READER-0`): Matriz `2 × 2` de capacidad en texto explícito (`<= 0,50 GPU-hr`)
Obligatoria antes de entrenar ningún adaptador (`Q-CAM v2` o `Projector`) y antes de elegir el extractor/lector de `Stage 3.1B` / `3.3A`:
1. **Diseño factorial `2 × 2` + control vacío (`empty`):** Evaluar en inferencia de solo texto (`0` entrenamiento, `1` semilla de pasaje, `<= 7,5 GiB` `0.6B` / `<= 8,0 GiB` `1.7B`):
   - `Qwen3-0.6B` (`enable_thinking=False`, `max_new_tokens=16`).
   - `Qwen3-0.6B` (`enable_thinking=True`, `max_new_tokens=256` acotado para analizar la etiqueta `</think>` + respuesta final).
   - `Qwen3-1.7B` (`enable_thinking=False`, `max_new_tokens=16`).
   - `Qwen3-1.7B` (`enable_thinking=True`, `max_new_tokens=256`).
   - Control negativo paramétrico sin evidencia (`empty`) para verificar el suelo de azar (`~0 %`).
2. **Conjuntos evaluados y comparación selectiva:**
   - **`binding_data` (`N=512`, `256` pares `NAMES[128:]`):** Evaluación cruda y normalizada con **`.strip().casefold()`**, desglosando estratos par e impar.
   - **`LongStream` (`N=256` mundos × `L ≈ 1024` y `L=2048`):** Evaluar texto completo (`L ≈ 1024` y `L=2048`) **y** **Lectura Selectiva Recuperar-y-Leer** (`K_tok <= 300` para consultas directas/enlace y `K_tok = 600–1.000` para pasajes multi-salto con recuperación de `5–10` fragmentos).
3. **Desglose obligatorio de fallos y telemetría:** Registrar VRAM pico (`<= 7,5 GiB` / `<= 8,0 GiB`), latencia E2E y taxonomía automática por ítem: (i) discrepancia de capitalización (eliminada por `.casefold()`), (ii) eco de sujeto (`target` completo o primera palabra), (iii) parada en 1.er salto (`new` en lugar de `c`) o fuga de valor obsoleto (`a`/`b`), (iv) deriva de formato (`"is based in"`, `**negrita**`), y (v) sobrecoste de tokens `<think>` (tokens generados, truncamientos en `256` y penalización temporal `~1,8–4,2 s` en `0.6B` / `~2,5–9,0 s` en `1.7B`).

### 1.3 Etapa 3.2 — Reintento único acotado de `Q-CAM v2` (`E-P3-2 <= 2,00 GPU-hr`)

**Condición estricta de entrada:** `E-P3-2` se ejecuta **únicamente si** en `E-P3-1` el decodificador objetivo (`Qwen3-0.6B` o `Qwen3-1.7B`) alcanza **`>= 80,0 %` en texto sin comprimir** sobre la tarea objetivo (`G-SYS-1` Criterio 1) **y** supera la puerta `G-HW` de caché única en `G-SYS-0` (`<= 0,55×` texto completo y VRAM `<= 7,5 GiB` / `<= 8,0 GiB`).

Se aplica un **único reintento acotado (`<= 2,00 GPU-hr`)** incorporando simultáneamente las **6 correcciones estructurales** al diseño defectuoso de [`pcl/qcam.py`](../pcl/qcam.py):

1. **Proyección `768 -> 128` sin compresión aleatoria y tope `<= 64×` sin re-codificación:** Sustituir la matriz ortogonal aleatoria de [`pcl/qcam.py:145-147`](../pcl/qcam.py#L145-L147) (que atenuaba en $\sqrt{128/768} \approx 0,408\times$ y descartaba el `83,3 %` del subespacio) por estados pre-almacenados de `all-mpnet-base-v2` en **`128d`** obtenidos mediante **PCA-128 ajustado en calibración** o proyección lineal aprendida en escritura **`Linear(768, 128)`** conjunta. El almacenamiento persistente en disco queda estrictamente acotado a `128d` **INT8** (`130 B/tok` = `128 B + 2 B` escala FP16 $\approx 22,7\times\text{–}27,7\times$ texto UTF-8; `~260 KiB` en `L=2.048`) o `128d` **BF16** (`256 B/tok` $\approx 44,7\times\text{–}54,4\times$ texto UTF-8; `512 KiB` en `L=2.048`), siempre **`<= 64×`** y con **cero re-codificación en tiempo de consulta** (la consulta utiliza únicamente su proyección ligera o caché de consulta).
2. **Ventanas solapadas de `448` tokens (paso `64`) + codificación posicional global `0..L-1`:** Eliminar el corte arbitrario en fragmentos aislados de `96` palabras de [`pcl/qcam.py:76`](../pcl/qcam.py#L76). Segmentar el pasaje en ventanas de **`448` tokens con desplazamiento (`stride`) de `64` tokens** dentro del límite verificado `max_length = 512` de MPNet ([`pcl/models.py:52-58`](../pcl/models.py#L52-L58)), conservando únicamente los estados interiores no duplicados y sumando una **codificación posicional sinusoidal 1D global (`0..L-1`)** a los estados de memoria `m` y de consulta `q` antes de la atención.
3. **Arquitectura compacta de 2 bloques con autoatención entre ranuras (~`2,5M` parámetros):** Reducir el adaptador desde `15.070.720` parámetros a ~`2,5M` parámetros (`hidden=256` o proyección compacta sobre `K=16` ranuras aprendidas), apilando **2 bloques completos** de `(Autoatención entre las 16 ranuras -> Atención cruzada hacia memoria m condicionada por q -> FFN + LayerNorm)` para que las ranuras coordinen la asignación de roles `(sujeto, valor)` en dos saltos en lugar de competir ciegamente en un único salto.
4. **Puerta residual condicionada con norma RMS:** Sustituir la cabeza de salida sin escalado RMS ni compuerta de [`pcl/qcam.py:32-37, 50`](../pcl/qcam.py#L32-L37) por `LayerNorm` + escalado dinámico al RMS objetivo de `reader.embeddings.weight` (`~0,02–0,04`) multiplicado por una **puerta escalar acotada inicializada en `0,1`**, suprimiendo los picos de pérdida en el paso 2 (`17,40`, `16,93`) y las explosiones tardías (`10,75`, `6,36`).
5. **Presupuesto de entrenamiento y calendario coseno:** Entrenar **`1.500` pasos** con tamaño de lote `B=16` (`24.000` presentaciones frente a `1.600` en v1), tasa de aprendizaje coseno **`3e-4 -> 1e-5`** con calentamiento lineal de `100` pasos, *gradient checkpointing* y `sparse_loss`, en las **`3` semillas pre-registradas `{7, 17, 29}`**.
6. **Normalización `.casefold()` y control `deranged` estricto sin fugas:** Corregir [`pcl/qcam.py:122`](../pcl/qcam.py#L122) a `.strip().casefold()` (registrando ambas métricas) y reemplazar `slots.roll(1, 0)` ([`pcl/qcam.py:116-117`](../pcl/qcam.py#L116-L117)) por permutación `deranged` disjunta por pares (`assert pair_id[donor] != pair_id[target]`). Evaluar sobre `NAMES[128:]` en dos regímenes independientes:
   - **Régimen A (Misma sintaxis en distribución, `N=256` pares / `512` filas):** Sintaxis canónica de entrenamiento con sujetos inéditos `NAMES[128:]`, aislando la capacidad de enlace multientidad de la transferencia sintáctica.
   - **Régimen B (Sintaxis OOD sin solapamiento, `N=256` pares / `512` filas):** Entrenamiento sobre `3` plantillas sintácticas diversas (activa, pasiva, posesiva) y evaluación sobre `2` plantillas estrictamente reservadas (incluidas `"{x.title()} designates {a}."` y `"For {a}, the assigned hue reads {x}."`).
   - **Controles negativos obligatorios:** (i) `deranged` disjunto por pares (`~12,5 %` azar), (ii) proyector de `8` ranuras sobre `MPNet` agrupado congelado con igual presupuesto de `1.500` pasos, y (iii) evidencia vacía (`empty`, `~0 %`).

### 1.4 Etapa 3.3B — Evaluación condicional en `LongStream-2048` (`E-P3-3`, `<= 3,00 GPU-hr`)

**Condición estricta de entrada:** Se ejecuta **únicamente si** `E-P3-2` aprueba **ambos** regímenes (`A` y `B`) en todas las `3` semillas `{7, 17, 29}` y el decodificador ganador aprobó `G-HW` de caché única en `G-SYS-0`. En cualquier otro caso, se activa de inmediato la **Regla `C1`** y se destinan **`0,00 GPU-hr`** a `Etapa 3.3B`.

1. **Banco y régimen de evaluación:** `LongStream-2048` (`L=2.048`, `B ∈ {1, 4}`, `N=256` mundos independientes × `3` semillas `{7, 17, 29}`), codificando el pasaje con ventanas solapadas de `448` tokens (paso `64`) + PE sinusoidal global `0..2047` + estados `128d` (`<= 64×` UTF-8).
2. **Comparativa obligatoria bajo `G-SYS-1`:** `Q-CAM v2` compite simultáneamente contra:
   - **Texto Completo (`L=2.048`)** en el mismo decodificador ganador de `E-P3-1`.
   - **Lectura Selectiva Recuperar-y-Leer (`K_tok <= 300` o `K_tok = 600–1.000` adecuado en *recall* según `E-P3-1` / `G-TEMP-v3`)** ejecutado sobre el Plano de Control Bitemporal No Latente / recuperador externo.
3. **Telemetría de sistemas y aislamiento anti-Trampa A:** Medición de latencia E2E (`N >= 30` repeticiones aleatorizadas con paridad térmica `<= 1,15`, comparando `T_QCAM + T_decode` frente a `T_encode + T_search + T_read`), consumo de VRAM pico (`<= 7,5 GiB` `0.6B` / `<= 8,0 GiB` `1.7B`), tamaño de carga persistente en bytes (`<= 64×` UTF-8) y prohibición absoluta de cualquier planificador simbólico, regex o diccionario `aliases` dentro del brazo `Q-CAM v2`.

### Comandos operativos previstos (referencia tras aprobar Etapa 3.0A)

```powershell
$py = "..\marine-echo-jepa\.venv\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"

# 1. Etapa 3.0B — G-SYS-0 (<= 0.35 GPU-hr) y Gate 0B E-P3-1 (<= 0.50 GPU-hr)
& $py scripts/lock_phase3.py --stage 3.0b --out results/phase3/lock-3.0b.json
& $py -m pcl.breakeven --single-cache --cells-phase3 --repetitions 30 --thermal-parity 1.15 --models qwen3-0.6b,qwen3-1.7b --out results/phase3/sys0-breakeven.json
& $py -m pcl.reader --gate-0b --models qwen3-0.6b,qwen3-1.7b --thinking both --datasets binding,longstream-1024,longstream-2048 --selective-ktok 300,1000 --out results/phase3/ep3-1-reader0

# 2. Etapa 3.2 — Q-CAM v2 condicional (<= 2.00 GPU-hr, solo si E-P3-1 >= 80% y G-HW pasa)
& $py scripts/lock_phase3.py --stage 3.2 --out results/phase3/lock-3.2.json
& $py -m pcl.qcam --v2 --dim 128 --window 448 --stride 64 --steps 1500 --seeds 7,17,29 --regimes A,B --out results/phase3/ep3-2-qcam-v2

# 3. Etapa 3.3B — LongStream-2048 condicional (<= 3.00 GPU-hr, solo si E-P3-2 pasa Regimen A y B en 3/3 semillas)
& $py scripts/lock_phase3.py --stage 3.3b --out results/phase3/lock-3.3b.json
& $py -m pcl.qcam --v2 --eval-longstream 2048 --batches 1,4 --repetitions 30 --compare-selective --out results/phase3/ep3-3-longstream2048
```

---

## 2. Qué resultados esperar

La tabla siguiente especifica las cotas cuantitativas pre-registradas por escenario (**Optimista**, **Base** y **Pesimista**) frente a los umbrales vinculantes de `G-SYS-0`, `G-READER-0` (`E-P3-1`), `G-QCAM-v2` (`E-P3-2`, familia $M=2$, $\alpha_1 = 0,0250$) y `G-SYS-1` (`E-P3-3`, familia $M=2$, $\alpha_1 = 0,0250$). Las tasas de Fase 3 son cotas operativas esperadas, no resultados observados.

| Puerta / Submétrica | Umbral vinculante (Holm-Bonferroni $\alpha = 0,05$) | Escenario optimista | Escenario base | Escenario pesimista |
|---|---|---|---|---|
| **`G-SYS-0` (`6` celdas, `N >= 30`)** — Paridad térmica y VRAM (`0.6B` / `1.7B`) | `median(21..30)/median(1..10) <= 1,15` (pausa `30 s` si `> 1,10`); paridad `12`-tok; VRAM `<= 7,5` / `<= 8,0 GiB`; `T_encode+T_search` medido | `1,00×–1,06×` deriva térmica; `1.7B` pasa `G-HW` en `(B=4, L=2048)` con `<= 6,5 GiB`; `T_encode+T_search = 10–18 ms`; `K_tok=300` `1.7B` `~0,55–0,70 s` | `1,06×–1,13×` deriva (`<= 1,15`); `1.7B` pasa `<= 8,0 GiB` en `B=1, L<=2048` pero ajusta en `B=4, L=2048` (`~7,2–7,9 GiB`); `T_enc+search = 15–30 ms` | Deriva `> 1,15` persistente pese a enfriamiento `30 s`, o `1.7B` supera `8,0 GiB` en `(B=4, L=2048)` (bloquea `Q-CAM` en `1.7B` en `B=4`) |
| **`E-P3-1` (`G-READER-0`)** — `binding_data` `.casefold()` (`N=512`) | Piso `>= 80,0 %` sin comprimir (`G-SYS-1` Criterio 1) | `0.6B (think=False)` `80,5 %` (base Fase 2); `0.6B (think=True)` `>= 90 %`; `1.7B (think=False)` `>= 92 %` | `0.6B (think=False)` `80,47 %` (`92` ecos); `1.7B (think=False)` `85 %–91 %` y `1.7B (think=True)` `>= 94 %` | `0.6B` estancado en `~80 %` sin CoT y `< 85 %` incluso con CoT; `1.7B` `< 80 %` sin CoT |
| **`E-P3-1` (`G-READER-0`)** — `LongStream` (`N=256`, `L=1024/2048`) + Selectivo `K_tok` | Identifica `Outcome 0.1 / 0.2 / 0.3` (`>= 80,0 %` piso o `< 70 %` cierre total) | **`Outcome 0.2`** o **`0.1`**: `1.7B` o `0.6B(think=True)` logra `>= 85 %` en `L=1024`, mientras Lectura Selectiva (`K_tok<=300–1000`) logra `>= 92 %` en `~0,55–1,25 s` | **`Outcome 0.1`**: `0.6B` `< 80 %` incluso con `think=True` (`30 %–65 %`), `1.7B (think=True)` `80 %–88 %` (latencia `+3–7 s`), Selectivo `1.7B` `>= 90 %` | **`Outcome 0.3`**: incluso `1.7B (think=True)` `< 70 %` en `LongStream` completo (`~45 %–68 %`) $\to$ **cancelación inmediata de `E-P3-2` y `E-P3-3`** |
| **`E-P3-2` (`G-QCAM-v2`, $M=2$)** — Régimen A (`C_Q1`, `NAMES[128:]`) | `both_exact >= 85,0 %` (`>= 218/256`) en las **3 semillas** **Y** `Q-CAM v2 - deranged >= +60,0 pp` (`p_holm < 0,05`, $\alpha_1=0,0250$) | `both_exact` `91 %–96 %` (`233–246/256`) en `3/3` semillas; `deranged` `~12,5 %`; margen `+78` a `+84 pp`; pérdida estable sin picos (`< 0,25` nats) | `both_exact` `85 %–90 %` (`218–230/256`) o falla `1/3` semilla si el cuello es la proyección `128d`; margen `+72` a `+78 pp` | `both_exact < 85 %` (`25 %–75 %`) en `>= 1/3` semillas por incapacidad del lector congelado para enrutar `16` ranuras (`Rule C1`) |
| **`E-P3-2` (`G-QCAM-v2`, $M=2$)** — Régimen B OOD (`C_Q2`, `3->2` plantillas) y payload | `exact >= 80,0 %` (`>= 410/512`) **Y** `swapped >= 85,0 %` (`>= 218/256`) en **3/3 semillas** **Y** `>= +20,0 pp` vs `pooled_MPNet` (`p_holm < 0,05`); `<= 64×` UTF-8 | `exact` `85 %–92 %`; `swapped` `88 %–94 %`; `pooled_MPNet` `~52 %–58 %` (`+30` a `+38 pp`); `128d` INT8 (`22,7×–27,7×`) | `exact` `76 %–83 %` y `swapped` `80 %–86 %` (al límite de OOD sintáctico; `128d` BF16 `44,7×–54,4×`); `pooled_MPNet` `~52 %` | `exact < 75 %` o `swapped < 80 %` en plantillas invertidas OOD (`Rule C1` definitivo, `0,00 hr` en `E-P3-3`) |
| **`E-P3-3` (`G-SYS-1`, $M=2$)** — Calidad en `LongStream-2048` (`C_Q3`) | `>= 95,0 %` de Lectura Selectiva **Y** `>= 80,0 %` abs. **Y** `Q-CAM v2 - deranged >= +50,0 pp` (`p_holm < 0,05`); cero Trampa A | `85 %–92 %` abs. (`96 %–100 %` de Selectivo); `+75` a `+82 pp` sobre `deranged`; cruce correcto entre ventanas de `448` tok | `70 %–81 %` abs. (`80 %–93 %` de Selectivo); pérdida de correferencia a través de fronteras `448`-tok en 2 saltos | `< 70 %` abs. (`< 80 %` de Selectivo): fallo de composición de 2 saltos sobre estados `128d` comprimidos |
| **`E-P3-3` (`G-SYS-1`, $M=2$)** — Frontera de Pareto (`C_Q4`, `N >= 30`) | `e2e_p95 <= 0,55×` texto `L=2048` **Y** `<= 1,00×` Lectura Selectiva (`K_tok <= 300–1000`, `p_holm < 0,05`); `<= 64×` UTF-8; `<= 7,5 / 8,0 GiB` | En `B=4` (`0,18×–0,28×` full) y `B=1, T_out<=16` (`0,40×–0,52×` full, `0,75×–0,95×` Selectivo si Selectivo usa `K_tok=1000` o CoT) | Cumple `<= 0,55×` frente a `L=2048` (`0,35×–0,48×`), pero **supera `1,00×`** (`1,05×–1,45×`) frente a Selectivo `K_tok <= 300` o en `T_out >= 16` | `e2e_p95 > 1,00×` Lectura Selectiva incluso en `K_tok=1000` (el coste de 2 capas `Q-CAM` + `16` tokens blandos no compensa en `B=1`) |

---

## 3. Qué testear

Todas las pruebas unitarias de sistemas, higiene de puntuación, ventana deslizante, almacenamiento y trazabilidad se concentrarán en **`tests/test_phase3_reader.py`** y deberán ejecutarse en verde al **`100 %`** dentro de `G-ENG-v3` (junto con los `46` casos existentes y el resto de módulos activos) antes de autorizar `Stage 3.0B` o `Stage 3.2`.

### 3.1 Especificación detallada de `tests/test_phase3_reader.py`

1. **Aislamiento de caché única en `pcl/breakeven.py`:**
   - Verificar mediante *mocks* de `DecodeGraph` y rastreo de ciclos de vida en memoria que `oracle` es explícitamente liberado (`del` + `gc.collect()` + `torch.cuda.empty_cache()`) **antes** de asignar `text`, asegurando que nunca coexisten dos objetos `StaticCache` activos en VRAM simultáneamente.
2. **Protocolo `N >= 30`, aleatorización A/B y deriva térmica `<= 1,15`:**
   - Probar el agregador estadístico de `breakeven.py` sobre series sintéticas estacionarias y con rampa térmica simulada (`1,05×`, `1,12×`, `1,22×`): verificar que el barrido Fase 3 contiene exactamente las **`6` celdas activas**, ejecuta `5` calentamientos + `30` muestras, alterna/aleatoriza el orden A/B, dispara el gancho de enfriamiento de `30 s` cuando `ratio > 1,10` y marca `thermal_parity_pass = False` cuando `median(21..30) / median(1..10) > 1,15`. Verificar cálculo exacto de **TTFT**, **TPOT** y **E2E p95**.
3. **Paridad `.strip().casefold()` en `pcl/qcam.py:122`:**
   - Comprobar sobre casos de `binding_data` (`"White"` frente a `"white"`, `"Purple"` frente a `"purple"`, espacios extremos) que la función de evaluación normaliza con `.strip().casefold()` y registra simultáneamente `correct_raw` y `correct_casefold`, elevando los `156` casos de Title Case sin alterar el azar ni los aciertos genuinos.
4. **Ausencia total de colisiones en `deranged` (`pcl/qcam.py:116-117`):**
   - Sustituir `slots.roll(1, 0)` por la permutación controlada `derange` y verificar determinísticamente para lotes de tamaño `2..32` (incluidos lotes ordenados `[item0_swap0, item0_swap1, ...]`) que `assert pair_id[donor] != pair_id[target]` y `assert subject[donor] != subject[target]` se cumplen sin excepción (cero fugas de `swap0 -> swap1`).
5. **Ventanas solapadas `448`-tok con paso `64` + PE sinusoidal global (`0..L-1`):**
   - Verificar sobre secuencias de longitud `128`, `448`, `512`, `1.024` y `2.048` tokens que el troceador no corta por palabras (`96` palabras de `qcam.py:76` eliminado), respeta `input_ids.size(1) <= 512` para `all-mpnet-base-v2`, reconstruye exactamente `L` estados de token únicos tras descartar los bordes solapados (`stride = 64`) y aplica la codificación posicional sinusoidal global `0..L-1` de forma monótona e inyectiva a lo largo de las fronteras de ventana.
6. **Cota estricta `<= 64×` en almacenamiento `128d` y acondicionamiento RMS:**
   - Verificar que el serializador `128d` produce exactamente `130 B/token` en INT8 (`128` bytes `int8` + `2` bytes escala `float16`) y `256 B/token` en BF16, asegurando que la razón frente al texto UTF-8 de `LongStream-2048` es **`<= 64,0×`** (esperada `~22,7×–27,7×` INT8 y `~44,7×–54,4×` BF16).
   - Verificar que la salida del bloque `Q-CAM v2` recién inicializado iguala el RMS de `reader.embeddings.weight` dentro de tolerancia relativa `<= 5 %` y que la puerta residual inicializada en `0,1` impide picos de activación al paso 0.
7. **Invariancia `decoder_sha256` / `encoder_sha256`, congelación de pesos y paridad CUDA Graph / *eager*:**
   - Verificar en prueba unitaria con lector real o simulado que `sum(p.requires_grad) == 0` en decodificador y codificador congelados, que `decoder_sha256` y `encoder_sha256` ([`pcl/provenance.py`](../pcl/provenance.py)) son idénticos antes y después del paso hacia atrás/inferencia, y que en `0.6B` y `1.7B` el vector `graph_eager_parity_token_ids` coincide exactamente en `12/12` tokens generados.

### 3.2 Ablaciones y controles negativos obligatorios

| Control / Ablación | Experimento | Propósito metodológico |
|---|---|---|
| **Evidencia vacía (`empty`)** | `E-P3-1`, `E-P3-2`, `E-P3-3` | Mide el conocimiento paramétrico o sesgo de clase sin contexto (`~0 %` esperado en `LongStream`; `~12,5 %` en `8` colores). |
| **`enable_thinking=False` vs `True`** | `E-P3-1` (`0.6B` y `1.7B`) | Separa el bloqueo por ausencia de cadena de pensamiento (`<think>\n\n</think>\n\n`) del límite real de capacidad del decodificador. |
| **Texto completo vs Selectivo (`K_tok <= 300–1000`)** | `E-P3-1`, `E-P3-3` | Evita evaluar compresión frente a un texto completo artificialmente lento (`L=2048`) sin incluir el competidor real Recuperar-y-Leer. |
| **`deranged` disjunto por pares** | `E-P3-2`, `E-P3-3` | Verifica que `Q-CAM v2` lee realmente los estados de memoria del pasaje emparejado y no colapsa a distribución marginal de clases. |
| **Proyector `8`-ranuras `MPNet` agrupado congelado** | `E-P3-2` (Régimen B) | Demuestra si la atención cruzada multivectorial por token aporta ganancia real (`>= +20 pp`) frente a un único vector agrupado bajo igual presupuesto (`1.500` pasos). |
| **PCA-128 vs `Linear(768, 128)` en escritura** | `E-P3-2` (diagnóstico previo/ablación) | Comprueba qué reducción `768 -> 128` preserva mejor las señales de enlace dentro de `<= 64×` sin re-codificación en consulta. |
| **Aislamiento anti-Trampa A** | `E-P3-3` | Verifica explícitamente que `Q-CAM v2` no invoca `BeliefStore`, `TemporalSearch`, regex ni `aliases` internos. |

---

## 4. Qué hacer según los resultados obtenidos

Cada desenlace posible de `G-SYS-0`, `E-P3-1`, `E-P3-2` y `E-P3-3` activa una regla de ramificación vinculante y pre-registrada, sin ajustes post-hoc:

| Resultado observado / Disparador | Desenlace / Rama | Acción obligatoria inmediata | Alcance científico publicable |
|---|---|---|---|
| **`G-SYS-0`: `1.7B` falla VRAM (`> 8,0 GiB`) o `G-HW` (`> 0,55×` en `6` celdas), o deriva térmica `> 1,15`** | Restricción hardware `1.7B` | Si falla por deriva térmica, repetir celda tras enfriamiento `30 s`. Si `1.7B` supera `8,0 GiB` en `B=4, L=2048`, marcar `B=4` como inviable para `1.7B` en `9,21 GiB`; si falla incluso `B=1, L=2048`, **prohibir `Q-CAM v2` sobre `1.7B`** (`0` GPU-hr). | Fija la envolvente física real de `Qwen3-1.7B` (`112 KiB/tok` KV + `3,46 GiB` base) en GPU portátil de `12 GB`. |
| **`E-P3-1` (`Outcome 0.1`): `0.6B` `< 80 %` en ambos modos; `1.7B >= 80 %` en `LongStream`** | **Resultado `0.1`** | **Descalificar definitivamente a `Qwen3-0.6B` de `E-P3-3`**. Verificar si `1.7B` aprobó `G-HW` de caché única en `G-SYS-0`; si aprobó (`<= 8,0 GiB`, `<= 0,55×`), correr `E-P3-2` sobre **`Qwen3-1.7B`** (aborto automático si Semilla 1 proyecta `> 50 min` o `> 125 %`); si `1.7B` falló `G-HW`, **cancelar `E-P3-2` y `E-P3-3` (`0,00` hr entrenamiento)**. | Confirma muro duro de capacidad multi-salto en `0.6B` e identifica el límite exacto de viabilidad hardware de `1.7B`. |
| **`E-P3-1` (`Outcome 0.2`): `0.6B (thinking=True) >= 80 %`, `thinking=False < 80 %`** | **Resultado `0.2`** | Prueba que `0/768` fue un bloqueo *zero-CoT*. Ejecutar `E-P3-2` sobre `Qwen3-0.6B` (lectura directa sin `<think>` tras verificar `>= 80 %` `.casefold()` en `binding_data`). Si desbloquea `E-P3-3`, `Q-CAM v2` (directo) deberá vencer a **`0.6B (thinking=True)` Recuperar-y-Leer** en precisión (`>= 95 %`) **y** en `e2e_p95` (`<= 1,00×`). | Separa cuantitativamente el coste de latencia del *scratchpad* `<think>` frente a una lectura comprimida directa. |
| **`E-P3-1` (`Outcome 0.3`): incluso `1.7B (thinking=True) < 70 %` en `LongStream`** | **Resultado `0.3` (Cierre total)** | **Cancelar permanentemente `E-P3-2` y `E-P3-3` (`0,00 GPU-hr` en `Stage 3.2` y `3.3B`)**. Enrutar toda la memoria continua a través de **`Rule C2`** (`BeliefStore` + Recuperar-y-Leer selectivo `K_tok <= 300–1.000`), conduciendo la cartera hacia **`Branch C`** o **`Branch B`** según `G-EXT-v3`. | Ley negativa contundente: los decodificadores congelados sub-2B no ejecutan seguimiento temporal de 2 saltos sin filtro en `L >= 1024`. |
| **`E-P3-2` falla Régimen A (`< 85 %`) o Régimen B (`< 80 %` exacto o `< 85 %` swapped) en `>= 1/3` semillas** | **Ratificación definitiva de `Rule C1` + `Rule C2`** | **Cerrar permanentemente `Q-CAM` y toda compresión *soft-prefix* de contexto largo (`0,00 GPU-hr` a `E-P3-3`)**. Consolidar **`Rule C2`** (Recuperar-y-Leer selectivo `K_tok <= 300–1.000` sobre Plano de Control Bitemporal No Latente) como única arquitectura lectora ganadora. Track C BERT neutro permanece **aplazado (`V3.7`, `0,00 GPU-hr` en Fase 3)**. | Demuestra de forma no confundida (con los 6 defectos corregidos) la imposibilidad o falta de generalización OOD de la lectura *soft-slot* en sub-2B, cerrando **`Branch B`** si `G-EXT-v3` y `G-MIG-v3` aprueban. |
| **`E-P3-2` aprueba en `3/3` semillas, pero `E-P3-3` falla `G-SYS-1` (`> 1,00×` Selectivo, `> 0,55×` texto `2048`, `< 95 %` / `< 80 %`, o `> 64×` / VRAM)** | **Frontera exacta de Pareto (`Rule C1` en `L=2048`)** | **Cerrar definitivamente la compresión latente en `L=2048`** (`Rule C1`). Publicar la frontera empírica exacta entre enlace en texto corto (`E-P3-2`) y dominancia de **Lectura Selectiva Recuperar-y-Leer** en latencia E2E, almacenamiento (`1,0–1,4×` vs `<= 64×`) y precisión sin pérdida de extracción. | Constituye la síntesis más limpia de sistemas (`Branch B`): ni el KV Pre-RoPE (`20.037×`, `1,607x`) ni `Q-CAM v2` superan a Recuperar-y-Leer en GPU de `9,21 GiB`. |
| **`E-P3-2` aprueba Y `E-P3-3` aprueba `C_Q3` y `C_Q4` (`G-SYS-1` completo)** | **Éxito Q2/Q6 (`Branch A` habilitada)** | Ejecutar `scripts/verify_phase3.py` y `scripts/lock_phase3.py`, validar `pre_run_source.zip`, `decoder_sha256` y `results/SHA256SUMS`. Si `G-EXT-v3` y `G-MIG-v3` también aprueban, consolidar **`Branch A` (confirmación completa de los tres pilares)**. | Establece la primera compresión de memoria latente `<= 64×` con atención cruzada por ventanas `448`-tok competitiva en Pareto frente a Lectura Selectiva en `L=2048`. |
| **Cualquier ejecución proyecta `> 125 %` del tope horario o excede `7,5 / 8,0 GiB` VRAM** | Aborto limpio de etapa (`V3.10`) | Detener al cierre de la semilla activa, archivar traza incompleta en `exploratory/` y no tomar horas prestadas de otras etapas (`<= 16,00 GPU-hr` techo global). | Preserva el presupuesto para `Stage 3.1` y `Stage 3.3A` (`MemoryAgentBench FactConsolidation`). |

### 4.1 Árbol de decisión secuencial (Q2 / Q6 / Q7)

```mermaid
flowchart TD
    S0["Etapa 3.0A: G-ENG-v3 (test_phase3_reader.py 100% verde) y cierres V3.3 (0.00 GPU-hr en E-P3-4 y CacheBlend)"]
    S0 -->|"G-ENG-v3 OK"| S0B["Etapa 3.0B: G-SYS-0 (6 celdas, N>=30, cache unica, paridad <= 1.15) + E-P3-1 (0.6B vs 1.7B x think=F/T)"]
    S0 -->|"Falla G-ENG-v3"| ABORT0["Abortar GPU: reparar pruebas antes de gastar GPU-hr"]

    S0B --> OUT{"Resultado Gate 0B (E-P3-1) en LongStream?"}
    OUT -->|"Outcome 0.3: 1.7B think=T < 70%"| CLOSE0["Cancelar E-P3-2 y E-P3-3 (0.00 hr) -> Enrutar todo a Rule C2 (BeliefStore + Lectura Selectiva)"]
    OUT -->|"Outcome 0.2: 0.6B think=T >= 80%"| GHW06["Seleccionar 0.6B (verificar G-HW <= 0.55x y <= 7.5 GiB)"]
    OUT -->|"Outcome 0.1: 0.6B < 80% y 1.7B >= 80%"| GHW17{"1.7B pasa G-HW cache unica (<= 8.0 GiB y <= 0.55x)?"}

    GHW17 -->|"No"| CLOSE0
    GHW17 -->|"Si"| EP32["Etapa 3.2: E-P3-2 Q-CAM v2 (<= 2.00 GPU-hr, 128d <= 64x, 448-tok stride 64, 1500 pasos, 3 semillas)"]
    GHW06 --> EP32

    EP32 --> QCAMGATE{"Pasa C_Q1 (Regimen A >= 85%) Y C_Q2 (Regimen B >= 80% / >= 85%) en 3/3 semillas?"}
    QCAMGATE -->|"No (falla >= 1/3 semillas)"| RULEC1["Ratificar Rule C1 (retiro permanente Q-CAM) + Rule C2 (Recuperar-y-Leer K_tok <= 300-1000) -> Branch B/C"]
    QCAMGATE -->|"Si (ambos regimenes)"| EP33["Etapa 3.3B: E-P3-3 LongStream-2048 (<= 3.00 GPU-hr) bajo G-SYS-1 vs Texto L=2048 y Lectura Selectiva"]

    EP33 --> SYS1{"Pasa G-SYS-1: C_Q3 (>= 95% Selectivo, >= 80% abs, sin Trampa A) Y C_Q4 (<= 0.55x full, <= 1.00x Selectivo, <= 64x)?"}
    SYS1 -->|"No"| PARETO["Frontera exacta de Pareto: cerrar compresion en L=2048 (Rule C1) -> Rule C2 domina -> Branch B"]
    SYS1 -->|"Si"| BRANCHA["Exito Q2/Q6: Q-CAM v2 viable en L=2048 -> Branch A (si G-EXT-v3 y G-MIG-v3 aprueban)"]
```
