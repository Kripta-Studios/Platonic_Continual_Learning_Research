# Investigación Forense Orquestada con `codex-auditoria` y Hoja de Ruta Fase 4

**Base auditada:** commit [`aa1d467`](../results/phase3/audit.json) (`main`, cierre oficial de Fase 3 en **Rama D**, `265/265` artefactos verificados en [`results/SHA256SUMS`](../results/SHA256SUMS))  
**Metodología:** Cuatro sesiones independientes de `codex-auditoria` (`codex-cli 0.174.0`, `gpt-6.2-astra`) en modo solo lectura sobre el repositorio, ejecutando análisis cuantitativo directo sobre las trazas completas por ítem con el intérprete del estudio (`Python 3.12.13`), seguidas de una sesión de síntesis cruzada y contraste adversarial.  
**Referencias de Fase 3:** [Resultados de Fase 3](FASE3_RESULTADOS_OBTENIDOS.md) · [Ejecución confirmatoria](PHASE3_EXECUTION_ES.md) · [Trabajo realizado](FASE3_TRABAJO_REALIZADO.md) · [Protocolo de pruebas y decisiones](FASE3_PROTOCOLO_PRUEBAS_Y_DECISIONES.md)

---

## Resumen ejecutivo: qué quedó falsado y qué quedó oculto por el diseño

La auditoría cruzada de las cuatro sesiones `codex-auditoria` confirma que el cierre en **Rama D** bajo el protocolo prerregistrado de Fase 3 es estadísticamente exacto, pero separa con precisión quirúrgica **cuatro leyes empíricas duras** de **tres artefactos corregibles de protocolo y calibración** que censuraron parte de la capacidad real de los sistemas evaluados:

| Dimensión | Qué quedó demostrado sin ambigüedad (Ley empírica dura) | Qué quedó censurado u oculto por el protocolo / calibración |
|---|---|---|
| **1. ICL y `LongStream` (`E-P3-1`)** | `Qwen3-0.6B` resolvió `512/512` en `binding` con razonamiento, pero en `LongStream` cerró `</think>` y terminó autónomamente **`726`** trazas con **`0/726`** aciertos (fracaso real en seguimiento multi-salto). | En **`Qwen3-1.7B`** con `thinking=True`, **`1.532/1.536`** trazas chocaron con el tope fijo de `256` tokens ([`pcl/reader.py`](../pcl/reader.py#L357)) y **`1.531/1.536`** quedaron cortadas **antes de cerrar `</think>`**, produciendo predicción vacía por diseño de `score_answer`; en **`40`** de esas trazas ya figuraba la ciudad correcta dentro del razonamiento. |
| **2. Memoria bitemporal y PMI (`G-TEMP-v3`)** | El PMI contextual literal de `Qwen3-1.7B` alcanza **`44,6001` nats** (`p95`) en respuestas temporalmente falsas o mal atribuidas (`retracted` = `44,2501`; `unknown` = `44,6876`). La verosimilitud literal de copia textual no basta para certificar vigencia ni sujeto. | `calibrate()` mezcló etiquetas de **consulta** (`available & answer != truth`) con la puerta de **almacenamiento/activación** (`tau_overwrite = 35,2083`) y de emisión (`tau_pmi = 44,6001`, `margin = 0,9575`), eliminando **`46.004/46.080`** consultas respondibles antes de emitir. Además, `count` devolvió `0` en **`1.536`** consultas limpias cuya verdad era `2` por rankings vacíos. Con almacén permisivo (`tau_overwrite = 0,0` en `Cal`), la exactitud bruta subía a **`104/128`** en `two_hop` y **`108/128`** en `replace`. |
| **3. Migración platónica y `JEPA` (`G-MIG-v3`)** | Con `50` anclas en prosa adversarial (`PAWS-Wiki`) la migración lineal pierde casi todo el Top-1 (`3,39 %`–`4,17 %` R@1), en `Factual` (bajo BM25) ningún método supera `14,26 %` R@1 para lectura acoplada (`< 70 %`), y el blanqueo `JEPA` a `r = 58` sigue inestable (`2,152× > 2,0×`). | En `PAWS-Wiki` (`n = 300`, `MPNet → MiniLM`, `ridge + CSLS`), **`613/805` (`76,15 %`) de los fallos Top-1 ya conservan el documento positivo entre los puestos 2 y 5** (techo `87,50 %` R@5; `344/344` en `MiniLM` nativo), abriendo la vía directa a un **reranker de 2 etapas**. |

---

## 1. Auditoría #1 · Forense de ICL y `LongStream` (`10.240` trazas)

**Fuentes verificadas:** [`results/phase3/reader0-ep31.jsonl.gz`](../results/phase3/reader0-ep31.jsonl.gz) · [`results/phase3/reader0-ep31.json`](../results/phase3/reader0-ep31.json) · [`pcl/reader.py`](../pcl/reader.py) · [`pcl/reader_gate.py`](../pcl/reader_gate.py) · [`pcl/stream_v2.py`](../pcl/stream_v2.py)

### 1.1 El techo de `256` tokens frente a fallos genuinos de razonamiento

En [`pcl/reader.py`](../pcl/reader.py#L357), `Reader.generate()` fija `limit = 256` cuando `thinking=True`, mientras [`pcl/reader_gate.py`](../pcl/reader_gate.py#L22-L31) toma únicamente el texto posterior a `</think>`. Si el modelo agota los 256 tokens antes de cerrar `</think>`, `prediction` es cadena vacía `""`.

| Modelo | Longitud | Brazo (`thinking=True`) | Truncadas (`T / 256`) | Sin cerrar `</think>` (`U / 256`) | Cerradas (`C / 256`) | `gold` dentro de `<think>` (`B / 256`) | Aciertos finales |
|---|---|---|---:|---:|---:|---:|---:|
| `qwen` (`0.6B`) | `1024` | `text` | `125` | `123` | `133` | `3` | `0/256` |
| `qwen` (`0.6B`) | `1024` | `selective-300` | `144` | `142` | `114` | `7` | `0/256` |
| `qwen` (`0.6B`) | `1024` | `selective-1000` | `149` | `143` | `113` | `1` | `0/256` |
| `qwen` (`0.6B`) | `2048` | `text` | `94` | `91` | `165` | `1` | `0/256` |
| `qwen` (`0.6B`) | `2048` | `selective-300` | `161` | `153` | `103` | `8` | `0/256` |
| `qwen` (`0.6B`) | `2048` | `selective-1000` | `137` | `134` | `122` | `1` | `0/256` |
| **`qwen17` (`1.7B`)** | `1024` | `text` | **`255`** | **`254`** | `2` | `2` | `0/256` |
| **`qwen17` (`1.7B`)** | `1024` | `selective-300` | **`256`** | **`256`** | `0` | **`17`** | `0/256` |
| **`qwen17` (`1.7B`)** | `1024` | `selective-1000` | **`255`** | **`255`** | `1` | `3` | `0/256` |
| **`qwen17` (`1.7B`)** | `2048` | `text` | **`255`** | **`255`** | `1` | `0` | `0/256` |
| **`qwen17` (`1.7B`)** | `2048` | `selective-300` | **`255`** | **`255`** | `1` | **`13`** | `0/256` |
| **`qwen17` (`1.7B`)** | `2048` | `selective-1000` | **`256`** | **`256`** | `0` | `5` | `0/256` |

- **Asimetría `0.6B` frente a `1.7B`:** en `0.6B` (`thinking=True`), `726/1.536` trazas cerraron `</think>` y emitieron respuesta final dentro del límite, pero **fallaron las 726 (`0/726`)**. En `1.7B` (`thinking=True`), **`1.531/1.536` (`99,67 %`) nunca llegaron a emitir respuesta final** por el corte de 256 tokens (y en **`40/1.531`** ya habían escrito el nombre exacto de la ubicación dentro de `<think>`). Por ejemplo, en el ítem `58` (`2048 · selective-1000 · gold = Moss Isle`), `Qwen3-1.7B` razonó literalmente *"So Elm Ridge team's current location is Moss Isle"* justo un token antes del corte.
- **Sin `thinking` (`thinking=False`):** `T = 0` en las 16 celdas de `LongStream` (longitudes `3`–`13` tokens); `0.6B` sacó `0/256` en todas y `1.7B` logró solo `2/256` (`selective-300` en 1024 y 2048) y `1/256` (`text` en 2048).

### 1.2 Taxonomía de errores en `LongStream` y cobertura selectiva

Clasificando las respuestas finales no truncadas frente a los conjuntos de entidades reconstruidos de `world(item)` (`U` = sin cerrar `</think>`, `F` = parada en 1.er salto/equipo nuevo [entre paréntesis estricto], `S` = obsoleto `old`/`a`/`b`, `A` = alias/oficina, `D` = distractor del texto, `N` = entidad fuera del texto, `R` = resto/eco de 1 palabra):

- **En `thinking=False` con evidencia:** domina la **parada en el primer salto (`F`)** seguida del **eco del sujeto/alias (`A`)** y **valores obsoletos (`S`)**. Por ejemplo, en `selective-300` (`1024` y `2048`), `qwen` entrega el equipo nuevo en `181/256` y `199/256` (`176` y `188` estrictos) y `qwen17` en `144/256` y `142/256` (`132` y `122` estrictos).
- **Auditoría de cobertura real de 2 saltos en los selectivos:** aunque `support_recall` promedio fue `0,441`/`0,951` (`1024`) y `0,324`/`0,591` (`2048`), la presencia simultánea de **las dos frases decisivas** (cambio de equipo + traslado de operaciones) fue:
  - `selective-300`: **`3/256`** en `1024` y **`0/256`** en `2048` (el recuperador léxico falla antes que el lector porque no alcanza el 2.º salto en `300` tokens).
  - `selective-1000`: **`199/256`** en `1024` y **`13/256`** en `2048`.
- **En `qwen thinking=True` cerradas (`726` filas):** predominan respuestas **obsoletas `S`** (`95, 52, 76, 82, 21, 44`) y paradas en primer salto **`F`** (`23, 37, 15, 32, 48, 44`), confirmando incapacidad real de `0.6B` incluso cuando termina el razonamiento.

---

## 2. Auditoría #2 · Autopsia del `0/55.296` en `G-TEMP-v3` y simulación contrafactual

**Fuentes verificadas:** [`pcl/support_gate.py`](../pcl/support_gate.py) · [`pcl/belief_store.py`](../pcl/belief_store.py) · [`pcl/stream_v3.py`](../pcl/stream_v3.py) · [`pcl/natural_extractor.py`](../pcl/natural_extractor.py) · [`results/phase3/support-frozen.json`](../results/phase3/support-frozen.json) · [`results/phase3/support-calibration-paired.jsonl.gz`](../results/phase3/support-calibration-paired.jsonl.gz) · [`results/phase3/temp-v3-paired.jsonl.gz`](../results/phase3/temp-v3-paired.jsonl.gz) · [`results/phase3/temp-v3-sensitivity.jsonl.gz`](../results/phase3/temp-v3-sensitivity.jsonl.gz)

### 2.1 Cómo `calibrate()` fabricó umbrales imposibles

En [`pcl/support_gate.py`](../pcl/support_gate.py#L59-L99), `calibrate()` parte de `1.536` consultas de `128` mundos `Cal` (ingestados con `tau_overwrite = 0,0`): **`832` correctas (`available & answer == truth`)**, **`105` negativas (`available & answer != truth`)** y `599` sin candidato (`available == False`). Para cada señal, fija `max(p5(correctos), p95(negativos))`:

| Señal | Correctos (`n=832`): mín / p5 / med / p95 / máx | Negativos (`n=105`): mín / p5 / med / p95 / máx | Umbral congelado |
|---|---:|---:|---:|
| **`ground_logodds`** | `0,030 / 1,488 / 13,796 / 32,991 / 48,222` | `0,000 / 1,279 / 16,226 / 35,208 / 48,222` | **`tau_overwrite = 35,208304`** |
| **`pmi`** | `-4,977 / 3,762 / 35,999 / 46,083 / 47,063` | `-14,608 / -13,132 / 25,377 / 44,600 / 46,335` | **`tau_pmi = 44,600091`** |
| **`margin`** | `-0,0333 / 0,4575 / 0,9567 / 0,95751 / 0,95751` | `-0,4685 / 0,4672 / 0,9465 / 0,95751 / 0,95751` | **`floor = 0,9575138754096297`** |

1. **Qué filas fijaron los cortes:** los índices `98` y `99` de los `105` negativos pertenecían todos a `seed=1007 · misbinding · noise=0,25`:
   - `ground_logodds` (`34,9669` en `Cal 95` [`replace` y `retracted`, duplicando peso de una sola afirmación mal atribuida] y `35,2686` en `Cal 101` [`retracted`]) fijó **`tau_overwrite = 35,2083`**, por encima de **más del 95 % de las consultas correctas** (`p95(correctos) = 32,991`).
   - `pmi` (`44,2501` en `Cal 5 retracted` y `44,6876` en `Cal 11 unknown`, donde la frase dice literalmente `"The unit now reports to Cal Birch Sands"` aunque `truth = null`) fijó **`tau_pmi = 44,6001`**, mientras el `margin` conformal subió `alpha` a `0,0825` y fijó un suelo **`0,957514`** superior incluso al `p95` de todos los correctos.
2. **Desajuste de unidad:** `ground_logodds` se midió a nivel de **consulta agregada** (`min` de versiones activas), pero se aplicó dentro de `BeliefStore.versions()` a la **activación de eventos individuales**.

### 2.2 Localización exacta del colapso en Test (`55.296` y `36.864` consultas)

En el panel primario `k = 1` (`55.296` consultas = `46.080` respondibles + `9.216` con `truth = null`):
- **Antes de la puerta final:** **`36.774` consultas sin candidato** y **`9.230` con candidato incorrecto** (**`46.004/46.080 = 99,84 %`** perdidas aguas arriba!). Además, **`count` y `compare` devolvieron respuestas erróneas en todas sus filas (`1.536/1.536` ceros en `count` con ruido `0 %` cuando la verdad era `2`, y `"tie"` en `compare`)** por evaluar rankings vacíos tras `NEEDS_RECHECK`.
- **En la puerta final:** solo **`76` candidatos correctos** (todos en `replace`) llegaron a `SupportGate`; apenas **`7` pasaron `margin`** y **`0` pasaron `tau_pmi = 44,6001`**, resultando en **`0/46.080` respondidas** y `9.216/9.216` abstenciones correctas (`3.072/18.432` por semilla).
- **En sensibilidad `k = 2` (`36.864` consultas):** con `ρ = 0`, el segundo testigo sí rescató **`275` candidatos correctos** (incluidos `two_hop`, `stable20/50` y `symmetric`; **`150` pasaron `margin`**) y con `ρ = 0,5`, **`184` candidatos correctos** (**`81` pasaron `margin`**), pero `tau_pmi = 44,6001` volvió a anularlos todos (**`0/36.864`**).

### 2.3 Contrafactuales sobre `Cal` (con `tau_overwrite = 0,0` donde el almacén sí ingesta)

Sobre los `128` mundos `Cal` (donde el almacén sí activó eventos), el desglose bruto y tres políticas de emisión reproducibles arrojan:

| Política sobre los mismos candidatos (`n = 128` por estrato) | `two_hop` | `replace` | `unknown` FAR | `retracted` FAR | `stable20` / `stable50` | `symmetric` |
|---|---:|---:|---:|---:|---:|---:|
| **Candidato bruto (`BeliefStore`, `tau_overwrite = 0,0`)** | **`104/128`** (`81,3 %`) | **`108/128`** (`84,4 %`) | `9/128` (`7,0 %`) | `32/128` (`25,0 %`) | `46/128` | **`96/128`** (`75,0 %`) |
| **A · Solo `margin >= 0,9575` (sin PMI)** | `0/128` | `16/128` | `0/128` | `3/128` | `0/128` | `4/128` |
| **B · Sin `margin` + `PMI >= p5(correctos) = 3,762`** | `104/128` | `108/128` | `9/128` | `32/128` | `46/128` | `96/128` |
| **C · `ground_logodds > 0` + veto de marcas `[CONFLICT/RECHECK/RETRACTED/gap]`** | `71/128` | `80/128` | `5/128` | **`4/128`** (`3,1 %`) | `46/128` | **`85/128`** |

*Nota sobre OAKS (`oaks-budget-88b1b28a.json`):* consumió `334,78 s` de `1.800 s` bajo `88b1b28a` y terminó con `returncode=1` tras escribir [`results/phase3/manifest_v3.json`](../results/phase3/manifest_v3.json), pero el diario no guardó `stderr` ni *traceback*, por lo que la excepción concreta no puede atribuirse sin re-ejecución instrumentada.

---

## 3. Auditoría #3 · Forense de Migración `3.1A` (`PAWS-Wiki`, `Factual` y `JEPA`)

**Fuentes verificadas:** [`results/phase3/migration-v3.json`](../results/phase3/migration-v3.json) · [`results/phase3/paws/migration.json`](../results/phase3/paws/migration.json) · [`results/phase3/paws/migration-paired.jsonl.gz`](../results/phase3/paws/migration-paired.jsonl.gz) · [`results/phase3/factual/migration.json`](../results/phase3/factual/migration.json) · [`results/phase3/factual/migration-paired.jsonl.gz`](../results/phase3/factual/migration-paired.jsonl.gz) · [`results/phase3/diag-jepa.json`](../results/phase3/diag-jepa.json)

### 3.1 `PAWS-Wiki`: por qué falla Top-1 mientras R@5 llega al `87,5 %`–`93,2 %`

| Dirección (`n = 300`, `512` previas × `3` semillas = `1.536`) | Método / Métrica | `R@1` | `R@5` | `R@10` | `MRR@10` | `post_write_r5` |
|---|---|---:|---:|---:|---:|---:|
| **`MPNet → MiniLM`** (`n=50`) | `zero_prior_ridge` (`CSLS`) | `3,4 %` | `18,8 %` | `33,5 %` | `10,4 %` | `100,0 %` |
| **`MPNet → MiniLM`** (`n=300`) | `zero_prior_ridge` (`CSLS`) | **`47,6 %`** | **`87,5 %`** | `92,1 %` | `65,8 %` | `100,0 %` |
| **`MPNet → MiniLM`** (`n=300`) | `procrustes` (`CSLS`) | `53,7 %` | `93,2 %` | `96,2 %` | `71,3 %` | `100,0 %` |
| **`MiniLM → MPNet`** (`n=300`) | `zero_prior_ridge` (`CSLS`) | **`45,8 %`** | **`89,4 %`** | `93,9 %` | `65,0 %` | `100,0 %` |
| **`MiniLM → MPNet`** (`n=300`) | `procrustes` (`CSLS`) | `52,0 %` | `91,7 %` | `95,8 %` | `69,9 %` | `100,0 %` |
| **`JEPA → MPNet`** *(estrés, `n=300`)* | `zero_prior_ridge` (`CSLS`) | `16,5 %` | `52,0 %` | `68,3 %` | `31,1 %` | `100,0 %` |
| **`MiniLM` nativo / `MPNet` nativo** | `CSLS` | `77,6 % / 80,2 %` | `100 % / 100 %` | — | — | — |

Cruzando los IDs de [`results/phase3/paws/migration-paired.jsonl.gz`](../results/phase3/paws/migration-paired.jsonl.gz) con el parquet local de PAWS (`3` semillas = `1.536` consultas):
- En `MPNet → MiniLM` (`300` anclas, `ridge + CSLS`) hubo **`805` fallos Top-1**:
  - En **`613/805` (`76,15 %`)**, **el documento positivo correcto sigue dentro de los puestos 2–5** (en `MiniLM` nativo: **`344/344 = 100 %`**). Esto fija un **techo directo de `87,50 %` (`MPNet → MiniLM`) y `89,39 %` (`MiniLM → MPNet`)** para un reranker de 2 etapas sobre el Top-5.
  - En **`240/805` (`29,81 %`)** (y `107/344 = 31,10 %` en `MiniLM` nativo), el ganador en puesto 1 es explícitamente la pareja **`label == 0` de la propia consulta** en PAWS (p. ej. consulta `"The long history of freshwater is a European history..."` vencida por `"The European history of Freshwater is a long one..."`).
  - Además, `post_write_r5 = 100 %` incluso con `n = 0` (`untrained`), demostrando por qué nunca debe mezclarse recuperación post-escritura con migración del índice antiguo.

### 3.2 `Factual` (bajo BM25) y separación dimensional frente a brecha entre familias

En `Factual` (`bm25_r10 = 0,001302`), el generador exige identificar simultáneamente **lugar, pieza, material y oficio** con sinónimos de registro distinto (`"tin cover"` ↔ `"lid made of stannum"`):
- **Colapso nativo y migrado:** `MiniLM` nativo (`CSLS`) cae de `77,54 %` R@5 en plantillas `12^4` (Fase 2) a **`5,66 %` R@1 / `18,82 %` R@5** en `Factual`; `MPNet` nativo cae a **`18,68 %` R@1 / `43,03 %` R@5**. Al migrar `MPNet → MiniLM` (`n = 300`), alcanza **`14,26 %` R@1 / `33,66 %` R@5**, superando al nativo de destino (`+14,84 pp` R@5, IC 95 % `[+10,94; +18,75]`) solo porque la consulta en MPNet separa mejor la combinación que MiniLM, pero quedando muy lejos del `70 %` de R@1.
- **Control dimensional `PCA-384(MPNet) ↔ MPNet` (`n = 300`, `ridge + CSLS`):**
  - En `PAWS`: `MPNet` nativo = `80,21 % / 100 %`; `PCA → MPNet` pierde solo **`5,34 pp`** (`74,87 % / 100 %`), mientras `MiniLM → MPNet` pierde **otros `29,04 pp` de R@1** (`45,83 % / 89,39 %`).
  - En `Factual`: `PCA → MPNet` (`19,60 % / 45,57 %`) iguala al nativo (`18,68 % / 43,03 %`), mientras `MiniLM → MPNet` cae a `8,98 % / 22,01 %`. La mayor parte de la pérdida proviene de la **divergencia entre arquitecturas/espacios** (`MPNet` vs `MiniLM`), no de reducir `768d → 384d`.
- **Geometría `JEPA`:** con `rank_cap = 58`, `fit_var = 48,675` y `test_var = 104,750` (`2,1520× > 2,0×`), cerrando el blanqueo de `text_jepa` como brazo confirmatorio; su brazo de estrés sin blanqueo (`JEPA → MPNet`, `n = 300`) obtuvo `16,47 % / 51,95 %` en `PAWS` y `8,59 % / 21,48 %` en `Factual`.

---

## 4. Hoja de ruta priorizada para una eventual Fase 4

Con la **Rama D** de Fase 3 intacta y auditada en [`aa1d467`](../results/phase3/audit.json), toda nueva experimentación debe prerregistrarse sobre particiones nuevas y mantener las tres barreras (**Trampa A**: el almacén bitemporal + lector LLM se etiqueta como plano de control no latente; **Trampa B**: `0,00 GPU-h` a blanqueo JEPA o hipótesis cerradas sin cambio causal; **Trampa C**: `pre_run_source.zip` + `protocol_sha256` antes de correr).

```mermaid
flowchart TD
    F3["Cierre Fase 3: Rama D verificada en aa1d467"] --> BA1["Bloque A1 Local: Recalibrar BeliefStore y SupportGate por operador"]
    F3 --> BA2["Bloque A2 Local: LongStream 1.7B a 512/1024 tokens y 2 pasos"]
    F3 --> BA3["Bloque A3 Local: Reranker Top-5 PAWS y seleccion nativa en Factual"]

    BA1 -->|"G-TEMP-v4 PASS en mundos nuevos"| GEXT4["Ejecutar G-EXTRACT-v4 y FactConsolidation"]
    BA1 -->|"G-TEMP-v4 FAIL"| STOP1["Cierre definitivo del control sin extractor"]

    BA2 -->|"1.7B >= 80% al desbloquear cierre o 2 pasos"| LOC_WIN["Resuelto en 1.7B local: parar escala"]
    BA2 -->|"1.7B cierra </think> y sigue < 80%"| BB["Bloque B RunPod: Escala Qwen3-4B y 8B en LongStream y FactConsolidation"]

    BA3 -->|"R@1 PAWS >= 70% con cross-encoder"| PAWS_OK["Cuantificar techo 2 etapas vs degradacion Top-1"]
```

### Bloque A · Experimentos rápidos y gratuitos en local (RTX 5070 Ti `9,21 GiB`)

| Experimento | Qué hacer y cómo | Qué testear (pruebas unitarias y controles) | Qué resultados esperar y criterio de parada |
|---|---|---|---|
| **A1. Recalibración bitemporal desacoplada** | 1. Partir `Cal` por mundos en `Cal-Ingesta` y `Cal-Emisión`.<br>2. Calibrar la admisión de `BeliefStore` con etiquetas de **transición de evento** (fidelidad, sujeto, validez), separada del margen para resolver versiones incompatibles.<br>3. Hacer que `NaturalTemporalSearch` devuelva IDs de soporte y cobertura por operando (vetando `0` o `"tie"` si `first`/`second` son vacíos).<br>4. Ajustar `SupportGate` (`margin`, `retract_risk`, `unparsed_turn_gap`, `PMI`) **por operador** sobre candidatos sobrevivientes del almacén congelado. | Regresión en fechas previas/posteriores a observación tardía; retractación visible; `count`/`compare` con ranking vacío; trazabilidad por evento y consulta; validación confirmatoria en **mundos temporales nuevos** (no los ya inspeccionados). | Con `k=1`: limpio `>= 99 %` (`FAR <= 1 %`); `10 %` omisión `two_hop >= 92 %` (cob. `>= 78 %`, `FAR <= 2 %`); `10 %` misbinding `unknown FAR <= 5 %`, `delayed/compare >= 85 %`; `stable/symmetric >= 98 %`. Si aprueba, desbloquear **`G-EXTRACT-v4`** (`F1 >= 85 %`, `linker >= 90 %`, VRAM `<= 7,5 GiB`) y **`FactConsolidation`**. |
| **A2. Diagnóstico `LongStream` en `Qwen3-1.7B`** | 1. Repetir `1024` y `2048` (`text`, `selective-300`, `selective-1000`) con `max_new_tokens ∈ {256, 512, 1024}` y generación greedy verificando igualdad de prefijo hasta el token `256`.<br>2. Cruzar con regla explícita de formato tras `</think>` (solo el lugar actual).<br>3. Descomponer en **2 llamadas** (`oficina → equipo vigente → lugar vigente`), comparando equipo predicho vs equipo verdadero y control con solo las 2 frases decisivas. | Igualdad exacta de prefijo al ampliar límite; auditoría por ítem de si las **2 frases decisivas** entraron en `selective-300/1000`; medición separada de cierre `</think>`, mención en razonamiento y respuesta final. | Separar cuántas de las `1.531` trazas truncadas pasan a acierto al ampliar presupuesto vs dónde falla el enlace oficina→equipo o el traslado. Si `1.7B` alcanza `>= 80 %` en local con descomposición/presupuesto, parar escala; si cierra `</think>` y sigue `< 80 %`, habilitar **Bloque B**. |
| **A3. Reranker Top-5 en `PAWS-Wiki` y cribado en `Factual`** | 1. Congelar los Top-5 de `PAWS-Wiki` (`n = 300`, `ridge + CSLS`) y aplicar un *cross-encoder* local sobre esos 5 candidatos.<br>2. Medir primero recuperadores nativos modernos en `Factual` (con igual partición e índice) manteniendo `PCA-384` como control dimensional antes de intentar nueva alineación. | Unicidad de los 5 candidatos, cero inserción de `gold` fuera de Top-5, conteo exacto de rescates sobre los `613` fallos vs degradaciones de Top-1 ya acertados. | En `PAWS`, techo de `R@1` fijado en **`87,50 %`** (`MPNet → MiniLM`) y **`89,39 %`** (`MiniLM → MPNet`). En `Factual`, el Top-5 actual limita a `33,66 %` cualquier reranker, por lo que exige primero un codificador nativo competente antes de migrar. |

### Bloque B · Escala opcional en RunPod (condicional)

- **Condición de entrada estricta:** abrir **solo si** en A2 `Qwen3-1.7B` ya cierra `</think>` con respuesta evaluable y sigue por debajo del **`80 %`** en `LongStream` (y/o si `G-EXTRACT-v4` necesita mayor capacidad en `MemoryAgentBench FactConsolidation`).
- **Qué ejecutar:** replicar los paneles idénticos (`1024/2048`, mismo scorer y descomposición de 2 saltos) en **`Qwen3-4B`** y **`Qwen3-8B`**, más la evaluación externa ciega a la consulta en **`FactConsolidation`** (exigiendo `>= +5 pp` global, `>= +10 pp` en conflictos/actualizaciones y `FAR <= 5 %` frente a RAG plano `BM25 + MPNet` con el mismo lector, con `p_holm < 0,05` y `CI_low > 0`). En **`LongMemEval-S`**, mantener el prevuelo de `10` historiales (`<= 4,50 GPU-h` proyectadas) como puerta obligatoria antes de correr el lote completo.
- **Trazabilidad OAKS-B (opcional):** si se re-ejecuta `pcl/oaks_phase2.py --phase3-diag`, añadir captura persistente de `stderr`, *traceback* y último estado antes de lanzarlo para diagnosticar la salida `1` de [`oaks-budget-88b1b28a.json`](../results/exploratory/phase3/oaks-budget-88b1b28a.json).
