# Plan de Fase 3: Geometría Platónica, Migración sin Reindexación, Lectura Semántica Post-Cambio y Estado de la Línea C (Q2, Q3 y Q4)

**Base evaluada:** commit `c85d1f7` (`Implementa y documenta los experimentos y resultados auditados de la fase 2`) · **Autoridad:** Acta de Consenso del Consejo de Investigación de Fase 3 (`V3.1`, `V3.3`, `V3.5`, `V3.6`, `V3.7`, `V3.10`) · **Entorno físico y offline:** `1× NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`12.227 MiB` VRAM total / `9.432 MiB` $\approx 9,21\text{ GiB}$ VRAM libre; Windows WDDM, controlador `591.86`), intérprete `..\marine-echo-jepa\.venv\Scripts\python.exe` (Python `3.12.13`, PyTorch `2.11.0+cu128`, Transformers `5.17.0`), `HF_HUB_OFFLINE=1` por defecto y checkpoints locales fijados (`Qwen/Qwen3-0.6B` [`c1899de`], `Qwen/Qwen3-1.7B` [`70d244c`], `all-mpnet-base-v2` [`e8c3b32`], `platonic-captioner-photo/text_jepa` [`c93499d`], `paraphrase-multilingual-MiniLM-L12-v2` [`e8f8c21`]).

**Referencias cruzadas:** [Consejo Fase 2 (ES)](CONSEJO_FASE2_ES.md) · [Ejecución Fase 2 (ES)](PHASE2_EXECUTION_ES.md) · [Resultados Fase 2 (ES)](FASE2_RESULTADOS_OBTENIDOS.md) · [Consejo Fase 1 (ES)](CONSEJO_INVESTIGACION.md) · [Inventario de entorno](RUNTIME.md) · [Auditoría Fase 2](../results/phase2/audit.json) · [Geometría Fase 2](../results/phase2/geometry.json) · [Migración Fase 2](../results/phase2/migration.json) · [Lector Track B Fase 2](../results/phase2/reader.json)

---

## Resumen ejecutivo y diagnóstico de partida (`c85d1f7`)

Este plan operacionaliza las preguntas de investigación **Q2, Q3 y Q4** para la campaña de Fase 3 bajo un techo estricto de **`<= 3,50 GPU-hr`** (`0,00 GPU-hr` en `Q3-Diag` CPU, `<= 2,00 GPU-hr` en Track A `Q3-A`, `<= 1,50 GPU-hr` en Track B `Q3-B` y `0,00 GPU-hr` en Línea C), dentro del presupuesto global de cartera de `<= 16,00 GPU-hr`. El diseño parte de cuatro hechos verificados en la auditoría forense sobre `c85d1f7`:

1. **Paradoja de `MPNet → MiniLM` y artefacto de puerta en Fase 2:** En [migration.json](../results/phase2/migration.json), `MPNet → MiniLM` (`768d → 384d`, `n = 50` anclas, `procrustes + CSLS`) alcanzó **`82,10 %` R@5** (superando en `+4,56 pp`, IC 95 % `[+1,04, +8,08]`, al R@5 nativo de MiniLM `77,54 %`, relación `105,88 % >= 85 %`). Sin embargo, [audit.json](../results/phase2/audit.json) reportó `qualifying_configurations = []` porque [verify_phase2.py](../scripts/verify_phase2.py#L121-L132) excluyó a `ridge` sin prior (`78,32 %` a `n = 50`; `89,65 %` CSLS a `n = 300`) y exigió simultáneamente un margen de `+15,00 pp` sobre `identity_prior_ridge` (`73,70 %` CSLS a `n = 50`, dejando a `procrustes + CSLS` en `+8,40 pp`). Además, solo se registró `R@5` (`R@1`, `R@10` y `MRR@10` no fueron almacenados).
2. **Fallos geométricos genuinos en las demás direcciones y en blanqueo JEPA:**
   - `MiniLM → MPNet` (`384d → 768d`) quedó limitado a `62,11 %` (`n = 50`) y `74,80 %` (`n = 300`, frente a `83,20 %` nativo de MPNet y `78,71 %` / `85,94 %` del control `PCA-384(MPNet) → MPNet`) por su menor rango efectivo de covarianza en calibración (`36,29` frente a `49,48` y `50,48`), menor predictibilidad lineal ($R^2 = 0,6305$ a `n = 50`) e infradeterminación al expandir de `384d` a `768d`.
   - `MPNet → JEPA` con `procrustes` colapsó a **`0,00 %` R@5** en todo `n ∈ {5, 10, 50, 300}` porque `JEPA` presenta un vector medio constante masivo ($\|\nu\| = 9,2342$ frente a $\text{media}\|(q - \mu)W\| = 0,9546$), comprimiendo todas las consultas tras normalización L2 en un cono (`cos(mapped_q, nu) = 0,9947`, `mean_pairwise_cos = 0,9911`), mientras que `wip`, `wip_dual` y `geodesic` con `Whitening.fit(..., rank=64, shrinkage=0.1)` dejaron `15` ejes sin anclar a `n = 50` (`rank <= 49 < 64`), reamplificados por `sy.scales` (razón `11,05×` en JEPA: `1,6912` frente a `0,1530`).
   - En Etapa 0 ([geometry.json](../results/phase2/geometry.json)), el blanqueo de `text_jepa` con `rank = 128, shrinkage = 0.1` colapsó en evaluación a rango efectivo `7,990` (FP32) / `8,034` (BF16) y `+8,13 pp` de solapamiento 10-NN con MPNet (`38,40 % → 46,52 %`) porque solo **`58` de `768` ejes** superan el suelo de contracción (`shrinkage_floor = 0,002040` frente a `var_fit[0] = 14,3756 / 15,6706 = 91,74 %`), amplificando `~22,1×` los ejes de cola `58..127` sobre los que proyecta el cambio de distribución `EC*` frente a `EX*` (`69,51 → 265,81` en varianza centrada de prueba).
3. **Validez acotada de Track B y agotamiento de `QQP validation`:** Track B ([migration_reader.py](../pcl/migration_reader.py), [reader.json](../results/phase2/reader.json)) aprobó `reader_gate = true` (`38/40, 37/40, 35/40` histórico; `235/256, 232/256, 235/256` en `256` sujetos frente a `33/256` permutado; `+78,52 pp`, IC 95 % `[73,70, 83,33]`), pero restringido a registro oráculo, `8` colores y una única plantilla rígida. A su vez, `pcl/unpaired_migration.py` consumió `50.000` de las `72.747` cadenas únicas de `qqp/validation-00000-of-00001.parquet`, dejando únicamente `901` clústeres positivos sin usar (frente a `1.792` necesarios).
4. **Cortafuegos obligatorios (Trampas A, B y C):** Cero horas GPU en reclamos ya falsados (claves de 4 dígitos en vector único, `J1` LeJEPA, `text_jepa` como arquitectura primaria y Línea C de vector único `CLS`: **Trampa B**); separación estricta entre plano simbólico/recuperación y lectura latente (**Trampa A**); y congelación previa de `pre_run_source.zip` + `protocol_sha256` sobre árbol git limpio antes de toda inferencia confirmatoria (**Trampa C**).

---

## 1. Qué hacer y cómo (`G-DIAG-J`, `G-MIG-v3`, `G-READ-v3` y estado de Línea C)

La ejecución sigue una secuencia estricta de **puertas bloqueantes** en cuatro frentes: diagnóstico CPU (`Stage 3.0A`), migración sobre prosa natural (`Stage 3.1A — Track A`), lectura semántica acoplada (`Stage 3.1A — Track B`) y cierre/aplazamiento formal de Línea C (`V3.3` y `V3.7`).

### 1.1 Etapa 3.0A — Diagnóstico CPU `Q3-Diag` (`G-DIAG-J`, `0,00 GPU-hr`)

Antes de consumir cualquier hora de GPU en Fase 3, se ejecuta sobre CPU (`0,00 GPU-hr`, `~5 min`) el cierre matemático del techo de blanqueo de JEPA y la re-evaluación determinista de las cachés de Fase 2:

1. **Truncamiento de rango adaptativo (`r <= 58`) en `pcl/geometry.py`:**
   - Modificar `Whitening.fit(matrix, rank, shrinkage)` para admitir truncamiento espectral adaptativo al suelo de contracción: `r_eff = int((variance >= shrinkage_floor).sum())`, con `shrinkage_floor = shrinkage * variance.sum() / x.size(1)`, acotando `rank = min(rank, r_eff, numerical_rank)`. En `results/e2/jepa-vectors.pt` (`n_fit = 384`, `n_val = 128`, `n_test = 256`, `shrinkage = 0.1`), `r_eff = 58`.
   - Verificar sobre los tensores ya en caché (`results/e2/jepa-vectors.pt` y `runs/phase2-migration/*.pt`) que el truncamiento adaptativo `r <= 58` suprime la amplificación de cola `22,1×` en los ejes `58..127` y estabiliza la varianza centrada fuera de muestra a **`test_var <= 2,0 * fit_var`** (frente al salto `69,51 → 265,81 = 3,82×` con `rank = 128`).
   - Verificar en CPU que acotar el subespacio blanqueado a `rank <= min(64, n - 1)` en `runs/phase2-migration/*.pt` (`n = 50` → `rank <= 49`) junto con regresión ridge en espacio blanqueado elimina el colapso de `wip` (`8,66 %` en `MPNet → JEPA` y `19,53 %` en `MPNet → MiniLM`).
   - **Bloqueo de rol de `text_jepa`:** Incluso sin colapso de cola ni de media, el límite nativo de `text_jepa` (`65,23 %` R@5) y su predictibilidad hacia MPNet ($R^2 = 0,5688$ a `n = 50`) obligan a mantener `text_jepa` estrictamente como **codificador de estrés**, nunca como codificador primario.
2. **Repetición sin reentrenamiento de cachés Fase 2 con métricas completas:**
   - Ampliar `pcl/migration.py` y `scripts/verify_phase2.py` (y su homólogo de Fase 3) para calcular y registrar **`R@1`, `R@5`, `R@10` y `MRR@10`** (tanto en `cosine` como en `CSLS`) sobre las predicciones y vectores ya almacenados en `runs/phase2-migration/*.pt`, exigiendo reproducción al `100 %` de todos los valores `R@5` auditados de Fase 2.
3. **Auditoría previa de particiones `PAWS-Wiki` (`0` descargas, `0` fuga QQP):**
   - Verificar en CPU el archivo local ya presente en `HF_HUB_CACHE`: `datasets--google-research-datasets--paws/snapshots/161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final/test-00000-of-00001.parquet`, confirmando `2.228` clústeres conectados (`>= 1.792` necesarios) y **cero solapamiento** exacto/normalizado con `qqp/validation-00000-of-00001.parquet`.

### 1.2 Etapa 3.1A — Track A: Migración en prosa natural (`Q3-A` / `G-MIG-v3`, `<= 2,00 GPU-hr`, offline)

**Prerrequisitos:** `G-ENG-v3` y `G-DIAG-J` aprobados en Etapa 3.0A; `HF_HUB_OFFLINE=1`.

1. **Retiro definitivo de `QQP validation` y reemplazo por dos regímenes naturales complementarios (`pcl/migration_data.py`):**
   - **`QQP validation` queda permanentemente retirado** (solo restan `22.747` cadenas, `1.459` pares positivos y `901` clústeres conectados no consumidos por `unpaired_migration.py`, insuficientes para `1.024 + 512 + 256 = 1.792`). Se retira también el generador sintético `12^4` de Fase 2 como banco principal.
   - **Régimen 1 — `PAWS-Wiki` (paráfrasis factuales adversariales de alto solapamiento léxico):** Carga local offline de `labeled_final/test-00000-of-00001.parquet` (`8.000` pares de Wikipedia: **`3.536` positivos** en **`2.228` clústeres** de componentes conexas + **`4.464` negativos duros de intercambio de roles** con `939` sentencias distractoras únicas adicionales). Los `2.228` clústeres se particionan de forma estrictamente disjunta en `1.024` clústeres de calibración, `512` consultas previas al cambio y `256` escrituras posteriores al cambio (`1.792` clústeres usados; `436` de reserva). El banco congelado se completa hasta **`10.000` documentos** mediante los negativos de intercambio de roles de PAWS y oraciones factuales disjuntas en caché local (verificando `0` solapamiento con `QQP`). Este régimen evalúa si la migración resiste distractores donde el léxico / BM25 falla por intercambio de roles entidad-sujeto/objeto.
   - **Régimen 2 — Banco de paráfrasis factuales continuas de bajo BM25 (`BM25 R@10 < 0,30`, `10.000` docs):** Construcción en `pcl/migration_data.py` de un corpus factual multirregistro (`1.024` calibración + `9.744` índice antiguo + `256` escrituras post-cambio; paráfrasis activas, pasivas, nominalizadas y con cláusulas de relativo sobre hechos abiertos entidad-relación-valor alineados al dominio de Track B), verificado con `lexical_hits(...) < 0,30` (`BM25 R@10 < 0,30`) antes de codificar.
2. **Direcciones, anclas, semillas y métodos evaluados (`pcl/migration.py`):**
   - **Direcciones:**
     - Primaria: `MPNet ↔ MiniLM` (`768d ↔ 384d`).
     - Control dimensional: `PCA-384(MPNet) ↔ MPNet` (`Whitening.fit(mpnet[:1024], 384, 0.1)`).
     - Estrés únicamente: `JEPA ↔ MPNet` (`text_jepa` nunca actúa como brazo primario).
   - **Presupuestos de anclas:** `n ∈ {5, 10, 50, 300}` (junto con `n = 0` `untrained` como control mínimo de calibración).
   - **Semillas:** `SEEDS = (7, 17, 29)` sobre identidades de consulta pareadas (`N = 512` previas al cambio + `256` escrituras posteriores).
   - **Métodos comparados:**
     - **`zero_prior_ridge`** (`fit(x, y, method="ridge", penalty=0.1)` en [alignment.py](../pcl/alignment.py#L27-L32)), **rehabilitado explícitamente** como línea base lineal de referencia tras su exclusión en `verify_phase2.py:121`.
     - `procrustes` (`alignment.py:33-35`).
     - `wip` y `wip_dual` corregidos mediante truncamiento adaptativo **`rank <= min(64, n - 1)`** (y `r <= 58` para JEPA) para evitar ejes no anclados cuando `n <= 50`.
     - `geodesic` (descenso riemanniano en $O(r)$ con $r = \min(64, n - 1)$ y `24` pasos).
     - Métricas de puntuación: **`cosine`**, **`CSLS`** (estimación de densidad con `512` consultas de calibración retenidas) y **producto interno blanqueado** (`--whitened-metric` con normas FP16 por documento).
     - Controles de calibración registrados (no usados como umbral de aprobación): `untrained` (`n = 0`) e `identity_prior_ridge`.
   - **Familia confirmatoria pre-registrada ($M = 4$, Holm-Bonferroni $\alpha = 0,05$, $\alpha_1 = 0,0125$, bootstrap pareado de `10.000` réplicas sobre `N >= 512` clústeres promediados en 3 semillas):**
     - `C_A1`: `MPNet → MiniLM` (`n = 50`, `CSLS`) retiene `>= 85 %` del `R@1` nativo **Y** `>= 85 %` del `R@5` nativo en `PAWS-Wiki`.
     - `C_A2`: `MPNet → MiniLM` (`n = 300`, `CSLS`, `zero_prior_ridge`) retiene `>= 95 %` del `R@1` nativo **Y** `>= 95 %` del `R@5` nativo en ambos corpus (`PAWS-Wiki` y paráfrasis factuales de bajo BM25).
     - `C_A3`: Superioridad algorítmica — cualquier método no-ridge (`procrustes`, `wip` adaptativo, `geodesic`, métrica blanqueada) que reclame superioridad debe superar a `zero_prior_ridge` (`CSLS R@5`, `n = 50`, `MPNet → MiniLM`) con `CI_low > 0` y `p_holm < 0,05`.
     - `C_A4`: `MiniLM → MPNet` (`n = 300`, `CSLS`, `zero_prior_ridge`) retiene `>= 85 %` del `R@5` nativo (prueba de expansión natural `384d → 768d`).

### 1.3 Etapa 3.1A — Track B: Lectura semántica acoplada (`Q3-B` / `G-READ-v3`, `<= 1,50 GPU-hr`, offline)

**Compuerta estricta de entrada (Pre-Gate):** Track B **solo se ejecuta** en direcciones donde Track A alcance **`R@1(n = 300) >= 70 %`** (típicamente `MPNet → MiniLM` y estrés `JEPA → MPNet`; si `MiniLM → MPNet` queda por debajo de `70 %` en `R@1(n = 300)`, queda **excluida** de `Q3-B`).

1. **Generalización multi-atributo no cromática en un único proyector por fuente (`pcl/migration_reader.py`):**
   - Sustituir el dominio único de 8 colores por **2 familias semánticas no cromáticas** entrenadas **conjuntamente** en **un único `Projector` multi-atributo y multirredacción por codificador fuente** (`MPNet` nativo y `MiniLM` nativo, `3` semillas `{7, 17, 29}` = `6` corridas en total sobre `Qwen3-0.6B` congelado; `Qwen3-1.7B` excluido de `Q3-B`):
     - **Familia 1:** `16` materiales/sustancias (clases léxicas de 1–2 tokens, cero códigos alfanuméricos).
     - **Familia 2:** `24` ocupaciones/roles (clases léxicas de 1–2 tokens, cero códigos alfanuméricos).
   - **Partición estricta de redacciones (sin solapamiento):** `3` plantillas de entrenamiento y `2` plantillas de redacción reservada OOD sobre sujetos disjuntos (`N = 256` por panel de evaluación, `3` semillas; `512` sujetos de calibración previos al cambio, `n ∈ {50, 300}` anclas pareadas).
   - **Regla de aborto inmediato:** Si el `Projector` nativo (`MPNet` o `MiniLM` sin migración) obtiene **`< 85 %`** en las `2` redacciones reservadas OOD, se aborta `Q3-B` de inmediato (`0` corridas acopladas posteriores).
2. **Evaluación en tres vías (Oráculo frente a Acoplado Track A → B frente a Texto recuperado):**
   - **Track B Oráculo:** Vector de registro dorado migrado (`Whitening` adaptativo + `Procrustes`/`ridge` + `sy.inverse` + normalización L2) $\to$ `Projector` congelado $\to$ `Qwen3-0.6B` congelado.
   - **Acoplado Track A (banco `10k`) → Track B:** Consulta en codificador nuevo $\to$ mapa de migración hacia banco antiguo de `10.000` documentos $\to$ **vector Top-1 recuperado** $\to$ `Projector` congelado $\to$ `Qwen3-0.6B` congelado (para `n ∈ {50, 300}`).
   - **Control honesto de recuperación a texto (`Track A Top-1 → Texto recuperado`):** Los **mismos IDs Top-1 recuperados** por Track A pasados como texto explícito al mismo `Qwen3-0.6B` congelado, aislando el error de recuperación (`1 - R@1`) del error de proyección/lectura latente.
   - **Controles negativos obligatorios:** `deranged` **disjunto por pares** (`assert pair_id[donor] != pair_id[target]` y `subject[donor] != subject[target]`), `empty` (evidencia vacía) y `native` (cota superior sin migración).
   - **Familia confirmatoria pre-registrada ($M = 2$, Holm-Bonferroni $\alpha = 0,05$, $\alpha_1 = 0,0250$):**
     - `C_B1` (Oráculo): `>= 85 %` del lector nativo **Y** `>= 75 %` absoluto, superando a `deranged` en `>= +60 pp` (`p_holm < 0,05`).
     - `C_B2` (Acoplado `Track A Top-1 → Track B`): `>= 85 %` de `(R@1 × Oráculo)` **Y** `>= +50 pp` sobre `deranged` (`p_holm < 0,05`), reportado junto a `Track A Top-1 → Texto recuperado`.

### 1.4 Política de Línea C (Q3 — `V3.3` y `V3.7`)

Aunque el fracaso conjunto en Fase 2 de la Puerta 1 (`migration_gate_possible = false`) y la Puerta 3B (`binding_pass = false`) activó formalmente la condición de bifurcación **Rama 4C** de `V9`, el Consejo de Fase 3 dicta un régimen de dos niveles sin excepciones:

1. **Cierre definitivo de la Línea C de vector único `CLS` (`V3.3` / Trampa B, `0,00 GPU-hr`):** Queda permanentemente cerrada toda búsqueda de vistas o adaptación contrastiva/LeJEPA sobre representación agrupada de un único vector `CLS`. En Fase 1, `J1` frente a `C1` (`49,61 %` frente a `50,74 %`, `-1,13 pp`, IC `[-5,23, +2,77]`), la búsqueda de vistas (`positions-300` `32/120` frente a `natural-300` `34/120`, `-1,67 pp`) y `native_gate` (`19/64` canónico, `0/64` reservado en MPNet; `0/64` en JEPA) ya falsaron esta hipótesis.
2. **Aplazamiento de la Línea C multivectorial desde BERT neutro (`V3.7`, `0,00 GPU-hr` en Fase 3):** No se asigna presupuesto GPU en Fase 3 a reentrenar codificadores desde `google-bert/bert-base-uncased` (modelo que ni siquiera está en la caché local offline). Su **única vía de reapertura** será mediante una **enmienda separada en Fase 4** si y solo si se cumplen **simultáneamente** estas condiciones:
   - (i) El diagnóstico `E-P3-2` (`Q-CAM v2` sobre MPNet congelado) **fracasa** en Etapa 3.2;
   - (ii) Se autoriza explícitamente una descarga fijada por SHA-256 de `google-bert/bert-base-uncased`; y
   - (iii) Una sonda multivectorial (a nivel de tokens, no `CLS`) sobre dicho BERT neutro supera primero **`>= 90 %` de competencia nativa en enlaces sobre redacciones OOD** (`>= 58/64` en ambas versiones en `3` semillas) *antes* de financiar alineamiento entre codificadores o repetición de flujo (`>= +5 pp` sobre el mejor control de vista fija en `>= 2/3` cambios independientes).

### 1.5 Módulos `pcl/` afectados, hiperparámetros, envolvente de VRAM y comandos CLI exactos

| Módulo / Script | Estado en Fase 3 | Cambios técnicos exactos |
|---|---|---|
| [pcl/geometry.py](../pcl/geometry.py) | Modificado | Añadir en `Whitening.fit` truncamiento espectral adaptativo (`r <= count(var_fit >= shrinkage_floor) <= 58`) y soporte opcional de tope por rango de anclas (`min(rank, n - 1)`). |
| [pcl/migration_data.py](../pcl/migration_data.py) | Modificado | Retirar uso primario de `12^4` y prohibir `QQP validation`; añadir cargador offline de `PAWS-Wiki` (`2.228` clústeres + negativos de rol hasta `10k` docs, verificación de `0` solapamiento con QQP) y generador de paráfrasis factuales continuas con aserción `BM25 R@10 < 0,30`. |
| [pcl/migration.py](../pcl/migration.py) | Modificado | Registrar `R@1`, `R@5`, `R@10` y `MRR@10` (`cosine` + `CSLS`); añadir modo CPU `--replay-phase2` / `--diag-jepa`; rehabilitar `zero_prior_ridge` como candidato primario; fijar `rank <= min(64, n - 1)` en `wip`/`wip_dual`/`geodesic`; añadir `--corpus {paws,factual}`. |
| [pcl/migration_reader.py](../pcl/migration_reader.py) | Modificado | Extender de 8 colores/oráculo a `16` materiales + `24` roles en `1` `Projector` compartido por codificador (`Qwen3-0.6B`); añadir evaluación acoplada `Track A Top-1 → Track B` y `Track A Top-1 → Texto`, pre-puertas `R@1 >= 70 %` y `OOD >= 85 %`, `deranged` disjunto por pares y verificación `decoder_sha256` / `projector_sha256`. |
| `scripts/lock_phase3.py` | Nuevo | Empaquetar `pre_run_source.zip` y calcular `protocol_sha256` antes de cualquier inferencia confirmatoria; verificar igualdad pre/post ejecución de pesos congelados y `results/SHA256SUMS`. |

**Hiperparámetros y envolvente de VRAM:**
- **Envolvente VRAM (`9,21 GiB` libres):** Techo estricto de reserva **`<= 7,5 GiB`** para `Qwen3-0.6B` en BF16 (invocando `torch.cuda.empty_cache()` y liberando codificadores antes de cargar el lector congelado). `Qwen3-1.7B` queda fuera de `Q3-B`.
- **Entrenamiento del `Projector` multi-atributo (`Q3-B`):** MLP `d_enc -> 256 -> 8 × 1024` (GELU), `200` pasos AdamW (`lr = 1e-3`, `batch = 8`, acondicionamiento `center-rms` a `0.25`), `3` semillas `(7, 17, 29)`, estimación `~8–10 min/corrida` (`~1,00 GPU-hr` para `6` corridas + `~0,50 GPU-hr` de inferencia acoplada = `<= 1,50 GPU-hr`). Cualquier etapa que en la Semilla 1 o al `10 %` del progreso proyecte `> 125 %` del tope horario se aborta automáticamente hacia su rama de contingencia.

```powershell
# Entorno estricto offline desde la raíz del repositorio
$env:HF_HUB_OFFLINE = '1'
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path

# 0. Bloqueo previo de código fuente y pruebas unitarias (Etapa 3.0A, 0.00 GPU-hr)
& $py -m pytest tests/test_phase3_migration.py -q
& $py scripts/lock_phase3.py --stage 3.0a --out results/phase3/lock-3.0a.json

# 1. Etapa 3.0A: Diagnóstico CPU Q3-Diag (r <= 58 JEPA + replay Fase 2 R@1/5/10/MRR@10 + auditoría PAWS)
& $py -m pcl.migration --diag-jepa --replay-phase2 --cache runs/phase2-migration --out results/phase3/diag-jepa.json

# 2. Etapa 3.1A — Track A (Q3-A <= 2.00 GPU-hr, offline)
& $py scripts/lock_phase3.py --stage 3.1a-mig --out results/phase3/lock-3.1a-mig.json
& $py -m pcl.migration --corpus paws --out results/phase3/mig-paws
& $py -m pcl.migration --corpus paws --whitened-metric --out results/phase3/mig-paws
& $py -m pcl.migration --corpus paws --geodesic --out results/phase3/mig-paws
& $py -m pcl.migration --corpus paws --legacy-control --out results/phase3/mig-paws

& $py -m pcl.migration --corpus factual --out results/phase3/mig-factual
& $py -m pcl.migration --corpus factual --whitened-metric --out results/phase3/mig-factual
& $py -m pcl.migration --corpus factual --geodesic --out results/phase3/mig-factual
& $py -m pcl.migration --corpus factual --legacy-control --out results/phase3/mig-factual

# 3. Etapa 3.1A — Track B (Q3-B <= 1.50 GPU-hr, condicionado a R@1(n=300) >= 70% y nativo OOD >= 85%)
& $py scripts/lock_phase3.py --stage 3.1a-read --out results/phase3/lock-3.1a-read.json
& $py -m pcl.migration_reader --phase3 --families materials,roles --coupled --out results/phase3/reader-v3
```

---

## 2. Qué resultados esperar

La tabla siguiente fija los rangos esperados pre-registrados por escenario (**Optimista**, **Base** y **Pesimista**) respecto a los umbrales vinculantes de `G-DIAG-J`, `G-MIG-v3` ($M = 4$) y `G-READ-v3` ($M = 2$). Los valores de Fase 2 incluidos como referencia provienen de los artefactos verificados; los intervalos de Fase 3 representan cotas operativas esperadas, no mediciones ejecutadas.

| Puerta / Submétrica | Umbral vinculante (Holm-Bonferroni $\alpha = 0,05$) | Escenario optimista | Escenario base | Escenario pesimista |
|---|---|---|---|---|
| **`G-DIAG-J` (CPU `0,00 hr`)** — Razón `test_var / fit_var` en JEPA (`r <= 58`) | `test_var <= 2,0 × fit_var`; replay Fase 2 `100 %` idéntico en `R@5` | `1,05×–1,30×`; `wip(n=50)` sube a `~55–62 %` R@5; replay `100 %` exacto | `1,30×–1,85×` (`<= 2,0×`); `wip(n=50)` iguala a `ridge` (`~62 %` `MPNet→JEPA`); replay `100 %` | `> 2,0×` (shift `EC*/EX*` persiste aun dentro de `r <= 58`, confirmando límite estructural de JEPA) |
| **`G-MIG-v3` — Retención operativa (`C_A1`, `n=50`, `MPNet→MiniLM`)** | `>= 85 %` del `R@1` nativo **Y** `>= 85 %` del `R@5` nativo en `PAWS-Wiki` | `95 %–105 %` de nativo en `R@1` y `R@5` (`CSLS`); `MPNet→MiniLM` supera a MiniLM nativo | `87 %–95 %` de nativo en `R@1` y `R@5` con `zero_prior_ridge` / `procrustes + CSLS` | `< 85 %` en `R@1` o `R@5` por confusión de negativos de intercambio de roles en `PAWS-Wiki` (`Rama C-Mig`) |
| **`G-MIG-v3` — Retención operativa (`C_A2`, `n=300`, `MPNet→MiniLM`)** | `>= 95 %` del `R@1` nativo **Y** `>= 95 %` del `R@5` nativo en `PAWS-Wiki` y Factual (`BM25 < 0,30`) | `98 %–104 %` de nativo en `R@1` y `R@5` en ambos corpus (`R@1 >= 80 %`) | `95 %–98 %` de nativo en `R@1` y `R@5` (`R@1 >= 70 %`, habilita `Q3-B`) | `< 95 %` de nativo o `R@1(n=300) < 70 %` (bloquea `Q3-B` acoplado en esa dirección) |
| **`G-MIG-v3` — Expansión inversa (`C_A4`, `n=300`, `MiniLM→MPNet`)** | `>= 85 %` del `R@5` nativo de MPNet | `86 %–91 %` del nativo (supera brecha `74,80 % / 83,20 % = 89,9 %` en prosa natural) | `80 %–86 %` del nativo (al límite por rango `36,29` de MiniLM; `R@1 < 70 %` excluye `Q3-B`) | `< 80 %` del nativo (confirma ley asimétrica `alto→bajo` en `Rama B-Mig`) |
| **`G-MIG-v3` — Superioridad algorítmica (`C_A3`, `n=50`, `MPNet→MiniLM`)** | Método no-ridge supera a `zero_prior_ridge` (`CSLS R@5`) con `p_holm < 0,05` y `CI_low > 0` ($\alpha_1 = 0,0125$) | `procrustes` o `wip(r<=49)` supera a `zero_prior_ridge` en `+3,0` a `+5,0 pp` (`CI_low > 0`, `p_holm < 0,05`) | Empate estadístico (`±1,5 pp`, `CI_low <= 0`, `p_holm >= 0,05`): `zero_prior_ridge` retiene liderazgo como mejor lineal | `zero_prior_ridge` supera significativamente a los métodos ortogonales/blanqueados |
| **`G-READ-v3` — Nativo OOD (`Q3-B` Pre-Gate, `0.6B`)** | `>= 85 %` en `2` redacciones OOD reservadas (`16` materiales, `24` roles) | `92 %–97 %` OOD en `MPNet` y `88 %–94 %` en `MiniLM` | `86 %–92 %` OOD en `MPNet` y `85 %–89 %` en `MiniLM` | `< 85 %` OOD en proyector compartido multi-atributo (aborto inmediato de `Q3-B`) |
| **`G-READ-v3` — Oráculo (`C_B1`, $M=2$, $\alpha_1=0,0250$)** | `>= 85 %` del nativo **Y** `>= 75 %` absoluto; `>= +60 pp` frente a `deranged` (`p_holm < 0,05`) | `90 %–96 %` de nativo (`82 %–90 %` abs.); `+72` a `+82 pp` sobre `deranged` (~`4 %–6 %`) | `85 %–90 %` de nativo (`76 %–83 %` abs.); `+65` a `+74 pp` sobre `deranged` | `< 85 %` de nativo o `< 75 %` abs. por transferencia OOD entre codificadores |
| **`G-READ-v3` — Acoplado `Track A→B` (`C_B2`, banco `10k`)** | `>= 85 %` de `(R@1 × Oráculo)` **Y** `>= +50 pp` sobre `deranged` (`p_holm < 0,05`); reportado con `Track A→Texto` | `92 %–97 %` de `(R@1 × Oráculo)`; `+60` a `+70 pp` sobre `deranged`; paridad con `Track A→Texto` | `85 %–91 %` de `(R@1 × Oráculo)`; `+52` a `+60 pp` sobre `deranged` (`Track A→Texto` ligeramente superior por sensibilidad del proyector) | `< 85 %` de `(R@1 × Oráculo)` o `< +50 pp` sobre `deranged` (compounding de ruido Top-1, `Rama B-Mig`) |

---

## 3. Qué testear

Todas las invariantes estructurales, métricas y de aislamiento de particiones se implementarán en **`tests/test_phase3_migration.py`** y deberán ejecutarse en verde al `100 %` (junto con los `46` tests ya existentes y el resto de módulos activos de `G-ENG-v3`) antes de lanzar corridas en GPU.

### 3.1 Especificación detallada de `tests/test_phase3_migration.py`

1. **Invarianza a relleno hasta `512` tokens:**
   - Para `mpnet`, `minilm` y `jepa` con `max_length = 512`, verificar que la codificación de una frase corta (`"The material of unit u1 is steel."`) y una frase larga de exactamente `512` tokens (`input_ids`) produce vectores idénticos entre `batch_size = 1` y `batch_size = 2` dentro de `atol = 2e-5, rtol = 2e-4` (replicando el protocolo de [phase2_geometry.py](../pcl/phase2_geometry.py#L38-L44)).
2. **Truncamiento de rango adaptativo (`r <= 58`) y cota de varianza:**
   - Probar `Whitening.fit` con truncamiento adaptativo sobre tensores sintéticos con espectro sesgado tipo JEPA (`PC1 > 90 %`) y sobre `results/e2/jepa-vectors.pt`, verificando `axes.shape[1] <= 58` (`count(var_fit >= shrinkage_floor) == 58`) y **`test_var <= 2.0 * fit_var`**.
   - Probar la restricción `rank <= min(64, n - 1)` en `wip`, `wip_dual` y `geodesic` para `n ∈ {5, 10, 50}`, asegurando que ningún eje blanqueado quede sin anclar (`axes.shape[1] <= n - 1`) y que las matrices ortogonales sean cuadradas de orden `<= n - 1`.
3. **Disjuntividad de clústeres en `PAWS-Wiki` y cualificación `BM25 R@10 < 0,30`:**
   - Construir el grafo de componentes conexas sobre los `3.536` pares positivos de `PAWS-Wiki` (`2.228` clústeres) y verificar intersección vacía exacta (cadenas normalizadas y `cluster_id`) entre calibración (`1.024`), consulta pre-cambio (`512`), escritura post-cambio (`256`) y distractores del banco (`10.000` documentos).
   - Confirmar que los `4.464` negativos de intercambio de roles no filtran pares positivos etiquetados como negativos en el subconjunto de prueba y que el banco de paráfrasis factuales continuas cumple `lexical_hits(...) < 0,30` (`BM25 R@10 < 0,30`).
4. **Cero fuga de `QQP validation`:**
   - Comparar mediante hashes SHA-256 normalizados (`.strip().casefold()`) todas las sentencias usadas en `PAWS-Wiki` y en el banco de paráfrasis factuales frente a las `72.747` cadenas únicas de `qqp/validation-00000-of-00001.parquet`, exigiendo **`0` intersecciones**.
5. **Cálculo exacto de `R@1`, `R@5`, `R@10` y `MRR@10` y replay de Fase 2:**
   - Validar con matrices sintéticas deterministas (incluyendo empates y puntuación `CSLS` frente a `cosine`) la exactitud de `R@1`, `R@5`, `R@10` y `MRR@10 = mean(1 / rank_i * 1[rank_i <= 10])`.
   - Verificar que el modo `--replay-phase2` sobre un subconjunto/caché de `runs/phase2-migration/` reproduce al bit (`atol = 1e-6`) el `r5` y `post_write_r5` registrados en `results/phase2/migration.json`.
6. **Control `deranged` disjunto por pares (sin colisiones):**
   - Reemplazar cualquier desplazamiento ciego `roll(1, 0)` por permutación controlada verificando explícitamente `assert pair_id[donor] != pair_id[target]` y `assert subject[donor] != subject[target]` y `assert answer[donor] != answer[target]` (cuando el conjunto de clases lo permita) o aserción estricta de no-colisión de identidad/par, verificando también la tasa esperada de azar (~`1/16` en materiales, ~`1/24` en roles).
7. **Invariancia `decoder_sha256`, `encoder_sha256`, `projector_sha256` y bloqueo `pre_run_source.zip`:**
   - Comprobar en prueba unitaria con lector/proyector simulados y con el contrato de `pcl/provenance.py` que `sum(p.requires_grad) == 0` en los pesos congelados, que `decoder_sha256` y `encoder_sha256` permanecen idénticos antes y después de la inferencia, y que `scripts/lock_phase3.py` falla si el árbol git está sucio en modo confirmatorio.

### 3.2 Controles negativos y ablaciones obligatorias

| Control / Ablación | Alcance | Propósito metodológico |
|---|---|---|
| **`untrained` (`n = 0`)** | Track A (`PAWS-Wiki` y Factual) | Verifica que el espacio sin alinear produce `~0,00 %` en índice pre-cambio (control de no-isomorfismo trivial). |
| **`identity_prior_ridge` (`n ∈ {5, 10, 50, 300}`)** | Track A | Conserva trazabilidad con el control legado de Fase 2 sin usarlo como barra artificial de `+15 pp`. |
| **`zero_prior_ridge` (`n ∈ {5, 10, 50, 300}`)** | Track A | Línea base lineal obligatoria sobre la que `C_A3` exige superioridad (`p_holm < 0,05`, `CI_low > 0`). |
| **`PCA-384(MPNet) ↔ MPNet`** | Track A | Aísla la pérdida puramente dimensional (`768d ↔ 384d`) de la brecha semántica/rango de `MiniLM`. |
| **`JEPA ↔ MPNet`** | Track A y Track B | Brazo de estrés estrictamente secundario (`text_jepa` nunca primario). |
| **`cosine` vs. `CSLS` vs. métrica blanqueada** | Track A | Cuantifica la corrección de *hubness* y la viabilidad dual de almacenar normas FP16 en lugar de reindexar. |
| **Partición de redacción OOD vs. entrenamiento** | Track B (`Q3-B`) | Impide sobreajuste a plantilla única (error de Fase 1 `41/64 → 4/192`). |
| **`deranged` disjunto por pares y `empty`** | Track B (`Q3-B`) | Descarta fugas por memoria paramétrica del decodificador o distribución marginal de clases. |
| **`native` (`MPNet` y `MiniLM`)** | Track B (`Q3-B`) | Fija la cota superior sin migración y activa el aborto inmediato si OOD `< 85 %`. |
| **`Track A Top-1 → Texto recuperado`** | Track B (`Q3-B` acoplado) | Separa la pérdida por fallo de recuperación Top-1 (`1 - R@1`) de la pérdida por lectura latente post-migración. |

---

## 4. Qué hacer según los resultados obtenidos

Ningún umbral se ajusta a posteriori tras observar los resultados. Cada desenlace activa una rama pre-registrada exacta y actualiza las afirmaciones científicas permitidas:

| Evento / Resultado observado | Rama / Decisión activada | Acción inmediata obligatoria | Alcance científico publicable |
|---|---|---|---|
| **`G-DIAG-J` falla (`test_var > 2,0 * fit_var` con `r <= 58`)** | Cierre de diagnóstico JEPA | Mantener `text_jepa` estrictamente como brazo de estrés; no invertir horas GPU adicionales en blanqueo JEPA. | Documentar que la anisotropía y el cambio de dominio `EC*/EX*` superan incluso la sub-base espectral `r <= 58`. |
| **`G-MIG-v3` falla `85 %` (`n=50`) o `95 %` (`n=300`) en `PAWS-Wiki` o Factual** | **`Branch C-Mig`** | **Abortar `Q3-B` acoplado** si `R@1(n=300) < 70 %` (`0,00 GPU-hr` en Track B acoplado); conservar el presupuesto no gastado. | Publicar el **abismo sintético-a-natural**: la migración `12^4` (`82,10 %` / `89,65 %`) no transfiere a prosa factual con negativos de rol o bajo solapamiento BM25. |
| **`R@1(n=300) < 70 %` en una dirección concreta (p. ej. `MiniLM → MPNet`)** | Exclusión selectiva en `Q3-B` | **Bloquear esa dirección** en el acoplamiento `Track A → Track B`; ejecutar `Q3-B` únicamente sobre direcciones con `R@1(n=300) >= 70 %` (p. ej. `MPNet → MiniLM`). | Evitar el colapso compuesto predecible de la tasa Top-1 y cuantificar la asimetría operativa entre direcciones. |
| **`MPNet → MiniLM` aprueba `C_A1..C_A3`, pero `MiniLM → MPNet` (`C_A4`) falla `< 85 %` (o `Q3-B` falla)** | **`Branch B-Mig`** | Cerrar la afirmación de bidireccionalidad simétrica; completar los análisis de rango intrínseco (`36,29` frente a `50,48`) y curva de anclas. | Publicar la **ley platónica asimétrica**: la migración sin reindexación funciona `alto-rango → bajo-rango` (`768d → 384d`), mientras que la expansión `384d → 768d` y/o la lectura acoplada chocan con la cota de rango e índice `R@1`. |
| **`Q3-B` Proyector nativo OOD `< 85 %`** | Aborto inmediato de `Q3-B` | Detener `pcl/migration_reader.py` tras el cribado nativo (`0` corridas acopladas); registrar fallo en `Branch B-Mig`. | Demostrar que la lectura latente de `1` vector en `Qwen3-0.6B` no generaliza de `8` colores a `40` clases (`16` materiales + `24` roles) en redacciones OOD. |
| **Track B Oráculo aprueba (`C_B1`), pero acoplado `Track A → B` falla (`C_B2`: `< 85 %` de `R@1 × Oráculo` o `< +50 pp` vs `deranged`)** | **`Branch B-Mig`** (cuello de botella acoplado) | Comparar inmediatamente contra `Track A Top-1 → Texto recuperado` sobre los mismos IDs para atribuir si el fallo proviene de distractores de rol en `PAWS-Wiki` o de sensibilidad del `Projector` a vectores recuperados imperfectos. | Separar con rigor la migración de recuperación (`G-MIG-v3` positiva) del fallo de composición extrema a extremo hacia un lector latente congelado. |
| **`G-MIG-v3` (`MPNet → MiniLM`) Y `G-READ-v3` (`C_B1` y `C_B2`) aprueban** | **`Branch A-Mig`** | Consolidar artefactos en `results/phase3/`, ejecutar `scripts/verify_phase3.py` y `scripts/lock_phase3.py` (`SHA256SUMS`) y aportar la pieza de Q3 a la Rama Maestra `A` o `B`. | Establecer migración sin reindexación `768d → 384d` en prosa natural adversarial y de bajo BM25 **y** lectura semántica acoplada multi-atributo en redacciones OOD sin plantillas `12^4`. |
| **Cualquier corrida proyecta `> 125 %` de tiempo de etapa o viola `<= 7,5 GiB` VRAM** | Aborto limpio de etapa | Terminar tras la semilla en curso, guardar registro en `exploratory/` si es incompleto y no tomar presupuesto prestado de otras etapas (`V3.10`). | Preservar el techo de `16,00 GPU-hr` y la integridad de las etapas posteriores (`Stage 3.2`, `Stage 3.3A`). |
| **Estado de Línea C durante toda la Fase 3 (`V3.3` y `V3.7`)** | Cierre `CLS` + Aplazamiento Fase 4 | Mantener `0,00 GPU-hr` en Línea C. Solo proponer enmienda independiente en Fase 4 si `E-P3-2` (`Q-CAM v2`) falla **y** un BERT neutro multivectorial supera primero `>= 90 %` nativo OOD. | Evitar coste hundido (Trampa B) y proteger el retorno de cómputo en la RTX 5070 Ti (`9,21 GiB`). |

### 4.1 Árbol de decisión completo (Q2/Q3/Q4)

```mermaid
flowchart TD
    S0["Etapa 3.0A CPU: G-DIAG-J (r <= 58 JEPA, replay R@1/5/10/MRR@10, auditoria PAWS)"]
    S0 -->|"test_var <= 2.0*fit_var y replay 100% OK"| TA["Etapa 3.1A Track A: G-MIG-v3 en PAWS-Wiki + Factual bajo-BM25 (<= 2.00 GPU-hr)"]
    S0 -->|"Falla G-DIAG-J o G-ENG-v3"| ABORT0["Abortar GPU: resolver deuda/diagnostico antes de gastar GPU-hr"]

    TA -->|"Falla C_A1 o C_A2 (retencion < 85%/95%)"| BC["Branch C-Mig: Abismo sintetico-a-natural; abortar Q3-B si R@1 < 70%"]
    TA -->|"Pasa retencion MPNet->MiniLM"| R1GATE{"Pre-puerta Q3-B: R@1(n=300) >= 70%?"}

    R1GATE -->|"No (ej. MiniLM->MPNet)"| EXCL["Excluir direccion de Q3-B acoplado; evaluar C_A4 (MiniLM->MPNet n=300)"]
    R1GATE -->|"Si (ej. MPNet->MiniLM)"| TB_NAT["Etapa 3.1A Track B: Projector multi-atributo (16 materiales, 24 roles) en Qwen3-0.6B"]

    TB_NAT -->|"Nativo OOD < 85%"| ABORT_TB["Aborto inmediato Q3-B (0 corridas acopladas) -> Branch B-Mig"]
    TB_NAT -->|"Nativo OOD >= 85%"| TB_EVAL["Evaluar G-READ-v3: Oraculo (C_B1) + Acoplado 10k Track A->B (C_B2) + Track A->Texto"]

    TB_EVAL -->|"Pasan C_B1 y C_B2 y pasa C_A4"| BA["Branch A-Mig: Migracion platonica natural completa + lectura acoplada OOD"]
    TB_EVAL -->|"Pasa MPNet->MiniLM pero falla C_A4 o C_B1 o C_B2"| BB["Branch B-Mig: Ley asimetrica (768->384 OK; limite de rango/R@1 en expansion o lectura)"]
    EXCL --> BB

    LC_CLS["Linea C vector unico CLS (V3.3 / Trampa B)"] -->|"Cierre permanente (0.00 GPU-hr)"| CLOSED["Cerrada definitivamente"]
    LC_BERT["Linea C multivectorial BERT neutro (V3.7)"] -->|"Aplazada en Fase 3 (0.00 GPU-hr)"| F4{"Enmienda Fase 4: falla E-P3-2 Y BERT neutro >= 90% OOD?"}
    F4 -->|"Si (ambas)"| REOPEN["Reapertura condicional en Fase 4 (descarga SHA-256 + >= +5 pp en >= 2/3 cambios)"]
    F4 -->|"No"| STAY_DEF["Permanece cerrada"]
```
