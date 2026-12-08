# Resultados del Bloque A (Fase 4): Validación Local Offline en RTX 5070 Ti

**Contexto:** Ejecución integral offline (`HF_HUB_OFFLINE=1`, `0,00 USD` de gasto en la nube) del **Bloque A** de la [hoja de ruta de Fase 4](FASE4_INVESTIGACION_CODEX_AUDITORIA.md) sobre `1× NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`12.227 MiB` VRAM, tope operativo `<= 7,5–8,0 GiB`), preservando intactos los `265/265` artefactos históricos y de Fase 3 en [`results/SHA256SUMS`](../results/SHA256SUMS).  
**Código y artefactos del Bloque A:** [`pcl/phase4_migration.py`](../pcl/phase4_migration.py) · [`pcl/phase4_icl.py`](../pcl/phase4_icl.py) · [`pcl/phase4_temporal.py`](../pcl/phase4_temporal.py) · [`pcl/reader.py`](../pcl/reader.py) · [`results/phase4/a3_migration.json`](../results/phase4/a3_migration.json) · [`results/phase4/a2_icl.json`](../results/phase4/a2_icl.json) · [`results/phase4/a1_temp_v4.json`](../results/phase4/a1_temp_v4.json)

---

## Resumen ejecutivo del Bloque A

| Experimento | Pregunta clave evaluada | Resultado principal medido | Veredicto operativo / Científico |
|---|---|---|---|
| **A3 · Reranking Top-5 (`PAWS-Wiki`)** | ¿Un cross-encoder local sobre los 5 candidatos congelados recupera el `R@1` perdido en la migración lineal? | Con `BAAI/bge-reranker-v2-m3` (`20,44 ms/consulta`, `2,08 GiB` VRAM), `minilm→mpnet` sube de **`45,83 %` → `84,38 %` R@1** (`+38,54 pp`, IC 95 % `[+34,96, +41,99] pp`; **613/669 = 91,6 %** rescates, solo `21` degradaciones) y `mpnet→minilm` pasa de **`47,59 %` → `82,42 %` R@1** (`+34,83 pp`; **553/613 = 90,2 %** rescates, `18` degradaciones). | **Éxito rotundo (arquitectura en 2 etapas validada)**: supera incluso a los bi-encoders nativos sin reranking (`77,60 %` / `80,21 %`) manteniendo exactamente invariante el `Top-5` (`R@5`). |
| **A3 · Cribado moderno (`Factual` + `PAWS`)** | ¿Encoders modernos en caché (`BAAI/bge-m3`, `Qwen3-Embedding-0.6B`) resuelven `Factual` (bajo BM25) y transfieren entre sí en `PAWS`? | En `PAWS`, la migración moderna **`bge-m3 ↔ qwen3-emb-0.6b`** (`n=300`, CSLS) logra **`99,48 %` y `99,28 %` R@5** (`62,83 %` y `61,72 %` R@1). En `Factual` (`BM25 R@10 = 0,0013`), incluso nativamente `Qwen3-Embedding-0.6B` alcanza solo **`27,15 %` R@1 / `53,45 %` R@5** (CSLS) y `bge-m3` cae a `14,58 %` R@1 (`< mpnet 18,68 %`). `google/embeddinggemma-300m` se omitió por carecer de pesos locales en caché (`config` sin `safetensors`). | **Hallazgo dual**: las familias modernas recientes son mucho más alineables linealmente en `PAWS`, mientras `Factual` demuestra un límite duro de paráfrasis léxica pura para recuperación densa sin reindexación (`R@1 < 30 %` nativo). |
| **A2 · Diagnóstico `LongStream` (`Qwen3-1.7B`)** | ¿El `0 %` de `Qwen3-1.7B` en `LongStream` se debía al corte de `256` tokens / formato post-`</think>`, o a incapacidad real con distractores? | Al subir el límite a `1024` tokens en `1024/text` (`N=64`, paridad greedy verificada `16/16`), `Qwen3-1.7B` sí cierra `</think>` en **`50/64` (`78,1 %`)** sin errores de formato (`format=0`), pero obtiene **`0/64` (`0,00 %`)** con **`32/64` (`50,0 %`) errores `stale`**. En contraste directo, con las **mismas 2 frases decisivas (`oracle_2sent`, `N=256`) logra `100,00 %` (`256/256`)** tanto sin thinking (`7,6 s`) como con thinking (`395,2 s`, `256/256` cerradas). | **Falsada la hipótesis del artefacto de corte**: `Qwen3-1.7B` domina la composición en 2 saltos aislada (`100 %`), pero colapsa ante distractores en `1024`/`2048` tokens (también `0/256` en `decomp_hop1` sin thinking). Justifica probar `Qwen3-4B/8B` solo si el objetivo de Bloque B evalúa escala de lector ICL. |
| **A1 · Recalibración bitemporal desacoplada (`G-TEMP-v4`)** | ¿Separar `tau_admit` (Cal-Ingest), eliminar `0`/`tie` vacíos en `NaturalTemporalSearchV4` y calibrar `SupportGateV4` por operador aprueba `G-TEMP-v4` en `256` mundos reservados nuevos? | `G-TEMP-v4` **NO aprueba (`FAIL`)** ni bajo `thresholds_phase3_literal` ni bajo `thresholds_v4_feasible` (`55.296` consultas en `256` mundos `"P4 "` inéditos × 3 semillas), bloqueando `G-EXTRACT-v4`. Aunque la precisión condicional limpia fue **`100,00 %`** en los 10 estratos respondibles, `omission/0.1/two_hop` alcanzó **`97,30 %`** de precisión condicional (`0,00 %` FAR en toda omisión) y `C2` mejoró `unknown` (`misbinding 0.1`) en **`+7,94 pp`** (`p_holm = 0,0004`), dos defectos de calibración agrupada hundieron la cobertura limpia (`stable20/50 = 9,77 %`, `count = 26,17 %`, `compare = 21,48 %`). | **Bloqueo confirmatorio limpio (Trampa C respetada)**: sin retocar umbrales post-hoc, la autopsia identifica exactamente que `NaturalTemporalSearchV4` pre-gate ya lograba `count=100,0 %`, `compare=97,7 %`, `alias/symmetric=97,3 %`, `two_hop=92,6 %` en `0.0`, y señala la reparación exacta (normalización de grounding por relación y reglas estructurales sin cuantiles agrupados de `min_active_score`). |

---

## 1. Experimento A3: Reranking Top-5 en `PAWS-Wiki` y Cribado Moderno (`Factual` y `PAWS`)

**Implementación y pruebas:** [`pcl/phase4_migration.py`](../pcl/phase4_migration.py) · [`tests/test_phase4_migration.py`](../tests/test_phase4_migration.py) (`3/3 passed`) · [`results/phase4/a3_migration.json`](../results/phase4/a3_migration.json) · [`results/phase4/a3_paws_rerank_paired.jsonl.gz`](../results/phase4/a3_paws_rerank_paired.jsonl.gz)

### 1.1 Incidencias de caché detectadas y resueltas en frío (`HF_HUB_OFFLINE=1`)

1. **`google/embeddinggemma-300m`** (`snapshot 57c266a740f537b4dc058e1b0cda161fd15afa75`): omitido limpiamente (`skipped_missing_local_weights`), ya que el snapshot local contenía únicamente archivos JSON de configuración y carecía de pesos (`model.safetensors` / `pytorch_model.bin`).
2. **`BAAI/bge-reranker-v2-m3`** (`snapshot 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`): su carpeta de snapshot solo contenía `config.json` y `model.safetensors`, provocando que `AutoTokenizer.from_pretrained()` devolviera silenciosamente un tokenizador degradado de `vocab_size = 5` (mapeando todas las palabras a `<unk>`). El cargador se fijó para utilizar el tokenizador exacto de `BAAI/bge-m3` (`5617a9f61b028005a4858fdac845db406aefb181`, `vocab_size = 250.002`, mismo `_name_or_path`), validado con aserción de vocabulario y contraste de logits calibrados (`+8,125` paráfrasis vs `-11,0625` no relacionado).

### 1.2 Reranking congelado Top-5 en `PAWS-Wiki` (`n = 300`, `zero_prior_ridge + CSLS`)

Evaluación sobre `16.258` pares únicos `(consulta, documento)` extraídos directamente de los `top10_ids[:5]` y `native_top10_ids[:5]` congelados de [`results/phase3/paws/migration-paired.jsonl.gz`](../results/phase3/paws/migration-paired.jsonl.gz) (`3` semillas = `1.536` evaluaciones `pre_change` y `768` `post_change` por dirección; **invarianza estricta verificada: `stage2_r5 == stage1_r5`** en el 100 % de los casos).

| Modelo Reranker (`ms/consulta`, VRAM pico) | Dirección (`pre_change`, `N=1.536`) | R@1 Etapa 1 | **R@1 Etapa 2** | ΔR@1 (IC 95 % pareado) | R@5 (techo fijo) | Rescates (`de fallos en Top-5`) | Degradaciones |
|---|---|---:|---:|---:|---:|---:|---:|
| **`mmarco-mMiniLMv2`** (`3,05 ms/q`, `0,86 GiB`) | `minilm → mpnet` | `45,83 %` | **`63,93 %`** | `+18,10 pp` `[+13,87, +21,94]` | `89,39 %` | `395 / 669` (`59,0 %`) | `117` (`16,6 %`) |
| `mmarco-mMiniLMv2` | `mpnet → minilm` | `47,59 %` | **`62,96 %`** | `+15,36 pp` `[+11,85, +19,01]` | `87,50 %` | `356 / 613` (`58,1 %`) | `120` (`16,4 %`) |
| `mmarco-mMiniLMv2` | `native-mpnet` | `80,21 %` | `69,99 %` | `-10,22 pp` `[-14,84, -5,47]` | `100,00 %` | `154 / 304` (`50,7 %`) | `311` (`25,2 %`) |
| **`BAAI/bge-reranker-v2-m3`** (`20,44 ms/q`, `2,08 GiB`) | **`minilm → mpnet`** | `45,83 %` | **`84,38 %`** | **`+38,54 pp`** `[+34,96, +41,99]` | `89,39 %` | **`613 / 669` (`91,6 %`)** | **`21`** (`3,0 %`) |
| **`BAAI/bge-reranker-v2-m3`** | **`mpnet → minilm`** | `47,59 %` | **`82,42 %`** | **`+34,83 pp`** `[+31,58, +37,96]` | `87,50 %` | **`553 / 613` (`90,2 %`)** | **`18`** (`2,5 %`) |
| **`BAAI/bge-reranker-v2-m3`** | `native-minilm` | `77,60 %` | **`94,92 %`** | `+17,32 pp` `[+14,00, +20,77]` | `100,00 %` | `280 / 344` (`81,4 %`) | `14` (`1,2 %`) |
| **`BAAI/bge-reranker-v2-m3`** | `native-mpnet` | `80,21 %` | **`94,99 %`** | `+14,78 pp` `[+11,59, +17,90]` | `100,00 %` | `245 / 304` (`80,6 %`) | `18` (`1,5 %`) |

En `post_change` (`N=768`), `bge-reranker-v2-m3` retiene el `95,05 %` (`minilm→mpnet`, frente a `96,74 %` Etapa 1) y `94,53 %` (`mpnet→minilm`, frente a `97,40 %` Etapa 1), mientras eleva los controles nativos `native-minilm` (`79,56 % → 93,49 %`) y `native-mpnet` (`82,03 % → 92,58 %`).

### 1.3 Cribado nativo y migración entre familias modernas (`Factual` y `PAWS`)

| Corpus (`BM25 R@10`) | Encoder (`dim`) | Nativo Cos `R@1 / R@5` | Nativo CSLS `R@1 / R@5` | Nativo CSLS `R@10` | Mejor par cruzado (`n=300, CSLS, pre`) |
|---|---|---|---|---|---|
| **`Factual`** (`0,0013`) | `mpnet` (`768`) | `19,53 % / 45,12 %` | `18,68 % / 43,03 %` | `53,06 %` | — (`R@5 < 50 %`) |
| `Factual` | `minilm` (`384`) | `7,03 % / 18,16 %` | `5,66 % / 18,82 %` | `27,15 %` | — (`R@5 < 50 %`) |
| `Factual` | `bge-m3` (`1024`) | `14,84 % / 38,67 %` | `14,58 % / 37,63 %` | `48,11 %` | — (`R@5 < 50 %`) |
| `Factual` | **`qwen3-emb-0.6b`** (`1024`) | `28,91 % / 52,54 %` | **`27,15 % / 53,45 %`** | **`63,67 %`** | `qwen3 → pca384`: **`28,71 % R@1 / 55,60 % R@5`** (con reranker: `28,97 %`) |
| `Factual` | `qwen3-emb-0.6b-prompted` (`1024`) | `29,69 % / 51,95 %` | `27,86 % / 52,15 %` | `62,70 %` | — |
| `Factual` | `qwen3-emb-0.6b-pca384` (`384`) | `29,30 % / 52,73 %` | `26,37 % / 51,69 %` | `62,63 %` | `pca384 → qwen3`: `26,56 % R@1 / 52,60 % R@5` |
| **`PAWS-Wiki`** (`1,0000`) | `mpnet` (`768`) | `80,86 % / 100 %` | `80,21 % / 100 %` | `100 %` | `mpnet → qwen3`: `47,27 % R@1 / 92,06 % R@5` |
| `PAWS-Wiki` | `minilm` (`384`) | `78,32 % / 100 %` | `77,60 % / 100 %` | `100 %` | `minilm → mpnet`: `45,83 % R@1 / 89,39 % R@5` |
| `PAWS-Wiki` | `bge-m3` (`1024`) | `82,42 % / 100 %` | `81,84 % / 100 %` | `100 %` | **`bge-m3 → qwen3-emb-0.6b`**: **`62,83 % R@1 / 99,48 % R@5`** |
| `PAWS-Wiki` | **`qwen3-emb-0.6b`** (`1024`) | `85,74 % / 100 %` | **`85,42 % / 100 %`** | `100 %` | **`qwen3-emb-0.6b → bge-m3`**: **`61,72 % R@1 / 99,28 % R@5`** |
| `PAWS-Wiki` | `qwen3-emb-0.6b-pca384` (`384`) | `86,33 % / 100 %` | `85,48 % / 100 %` | `100 %` | `qwen3 ↔ pca384`: `80,92 % / 79,62 % R@1` (`100 % R@5`) |

---

## 2. Experimento A2: Diagnóstico `LongStream` en `Qwen3-1.7B`

**Implementación y pruebas:** [`pcl/reader.py`](../pcl/reader.py) · [`pcl/phase4_icl.py`](../pcl/phase4_icl.py) · [`tests/test_phase4_icl.py`](../tests/test_phase4_icl.py) (`2/2 passed`) · [`results/phase4/a2_icl.json`](../results/phase4/a2_icl.json) · [`results/phase4/a2_icl_traces.jsonl.gz`](../results/phase4/a2_icl_traces.jsonl.gz)

### 2.1 Paridad exacta, cobertura de recuperación y presupuesto GPU

- **Identidad y paridad greedy (`N=16`):** `Qwen3-1.7B` (`decoder_sha256`: `4fb0feb9f4149c52f96cdc7f1e8fa91f22c5957ae5472fc1b93b413d60fb10bd`) reprodujo **`16/16` coincidencia bit a bit** hasta el token `256` frente a las trazas congeladas de Fase 3 ([`results/phase3/reader0-ep31.jsonl.gz`](../results/phase3/reader0-ep31.jsonl.gz)).
- **Auditoría exacta de las 2 frases decisivas (`N=256`):**
  - `longstream-1024`: `text = 256/256 (100,0 %)`; `selective-1000 = 206/256 (80,5 %, falla hop2 en 50)`; `selective-300 = 65/256 (25,4 %)`.
  - `longstream-2048`: `text = 256/256 (100,0 %)`; `selective-1000 = 133/256 (52,0 %)`; `selective-300 = 52/256 (20,3 %)`.
- **Nota operativa de ejecución:** Un primer barrido a `N=256` en todas las celdas de `512/1024` tokens proyectó `2,5–4,0 h` (`72,4 s` solo para `1024` sin thinking; `>11 min` para `1024|512`) y se detuvo en el primer intento tras tocar `8,31 GiB` VRAM con `B=32` en `oracle_2sent|think=True`. Con lotes unificados (`B=8` / `B=4`) y limpieza explícita de `_decode_graph`, el pico máximo bajó a **`6,25 GiB`** (`6.712.983.552` bytes) y la ejecución completó todo el Tier-1 (`N=256`) + el barrido diagnóstico principal en `longstream-1024` (`N=64`, `512` y `1024` tokens, deteniéndose limpiamente al alcanzar el tope de `27,5 min`, `2.171,5 s` totales incluyendo paridad).

### 2.2 Resultados comparativos (`Qwen3-1.7B`: contexto largo vs 2 pasos vs oráculo de 2 frases)

| Condición / Experimento | `N` | Thinking (`max_tok`) | `</think>` cerrada | `accuracy` (`.casefold()`) | Desglose de errores dominante | Tiempo (`s`) |
|---|---:|---|---:|---:|---|---:|
| **`shared_256 \| oracle_2sent` (solo 2 frases decisivas)** | `256` | `False` (`32`) | — | **`100,00 %` (`256/256`)** | `correct: 256` | `7,6 s` |
| **`shared_256 \| oracle_2sent` (solo 2 frases decisivas)** | `256` | `True` (`512`) | **`256/256` (`100 %`)** | **`100,00 %` (`256/256`)** | `correct: 256` (`gold_in_think: 256`) | `395,2 s` |
| `longstream-1024 \| text \| fmt=strict` | `256` | `False` (`32`) | — | `1,17 %` (`3/256`) | `other: 204, subject_echo: 36, stale: 13` | `69,4 s` |
| `longstream-2048 \| text \| fmt=strict` | `256` | `False` (`32`) | — | `0,39 %` (`1/256`) | `other: 182, subject_echo: 70, stale: 3` | `146,4 s` |
| `longstream-1024 \| decomp_hop1` (solo salto 1) | `256` | `False` (`32`) | — | **`0,00 %` (`0/256`)** | `other: 224, subject_echo: 32` | `58,0 s` |
| `longstream-1024 \| decomp_hop2_pred` | `256` | `False` (`32`) | — | `4,69 %` (`12/256`) | `other: 184, stale: 36, subject_echo: 16, format: 8` | `63,4 s` |
| `longstream-1024 \| decomp_hop2_gold` (equipo oro dado) | `256` | `False` (`32`) | — | `10,94 %` (`28/256`) | `other: 202, stale: 20, format: 6` | `59,8 s` |
| `longstream-2048 \| decomp_hop1` (solo salto 1) | `256` | `False` (`32`) | — | `0,00 %` (`0/256`) | `other: 215, subject_echo: 39, format: 2` | `123,0 s` |
| `longstream-2048 \| decomp_hop2_pred` | `256` | `False` (`32`) | — | `1,17 %` (`3/256`) | `other: 188, subject_echo: 40, stale: 18` | `125,9 s` |
| `longstream-2048 \| decomp_hop2_gold` | `256` | `False` (`32`) | — | `5,08 %` (`13/256`) | `other: 227, stale: 13, format: 2` | `124,0 s` |
| `longstream-1024 \| text \| fmt=orig` | `64` | `True` (`512`) | `17/64` (`26,6 %`) | **`0,00 %` (`0/64`)** | `other: 53, stale: 8, subject_echo: 3` (`gold_in_think: 1`) | `319,4 s` |
| **`longstream-1024 \| text \| fmt=orig`** | `64` | `True` (`1024`) | **`50/64` (`78,1 %`)** | **`0,00 %` (`0/64`)** | **`stale: 32`, `other: 26`, `subject_echo: 6`, `format: 0`** (`gold_in_think: 5`) | `678,6 s` |

Las transiciones pareadas frente a las trazas de `256` tokens de Fase 3 en los mismos `64` ítems fueron **`0/64` `wrong_to_correct`** tanto en `512` como en `1024`. Con `max_new_tokens=1024`, el modelo cierra `</think>` con salida limpia (`"\n\nCedar Creek"`, cero errores de formato), pero en el **`50,0 %` (`32/64`) emite una ubicación obsoleta (`stale`)**, demostrando incapacidad estructural de `1.7B` para seguir sobrescrituras bitemporales entre distractores incluso tras aislar el problema en `1024` tokens.

---

## 3. Experimento A1: Recalibración Bitemporal Desacoplada (`G-TEMP-v4`)

**Implementación y pruebas:** [`pcl/phase4_temporal.py`](../pcl/phase4_temporal.py) · [`tests/test_phase4_temporal.py`](../tests/test_phase4_temporal.py) (`3/3 passed`) · [`results/phase4/a1_support_frozen.json`](../results/phase4/a1_support_frozen.json) · [`results/phase4/a1_temp_v4.json`](../results/phase4/a1_temp_v4.json) · [`results/phase4/a1_temp_v4_paired.jsonl.gz`](../results/phase4/a1_temp_v4_paired.jsonl.gz)  
**Encuadre (Trampa A):** Control no latente bitemporal de eventos y consultas + lector LLM congelado (`Qwen3-1.7B` + `all-mpnet-base-v2`).

### 3.1 Calibración disjunta y congelación (`Cal-Ingest` + `Cal-Emit`, Trampa C)

Se generaron particiones de entidades 100 % disjuntas respecto a Fase 3 (`CalIn ` índices `0..63`, `CalEm ` índices `64..127` y `P4 ` reservado `0..255` con rotación `+137`). Parámetros congelados en [`results/phase4/a1_support_frozen.json`](../results/phase4/a1_support_frozen.json) (`support_sha256`: `4a91dc1e4eccc12ae98989d9416a583ea84fc08f3d64584834b196b061c52ad5`):

- **`Cal-Ingest` (`N=64` mundos, `3.044` eventos limpios vs `156` misbound):** `tau_admit = -14,1815` (`clean_TPR = 99,51 %`, rechazo de eventos `misbound = 78,85 %`), `tau_conflict = 0,0`, `link_threshold = 0,8263`.
- **`Cal-Emit` (`N=64` mundos, `768` consultas):**
  - `lookup`: `tau_ground = -2,8272`, `tau_pmi = 23,7295`, `tau_margin = 0,0705`
  - `multi_hop`: `tau_ground = 3,5055`, `tau_pmi = 4,2511`, `tau_margin = 0,9617`
  - `count_compare`: `tau_ground = 16,8945`, `tau_pmi = -0,4669`, `tau_margin = 0,9999`

### 3.2 Veredicto confirmatorio en `Test-v4` (`256` mundos × `3` semillas = `55.296` consultas, `47,56 min`)

- **`pass_phase3_literal = False`** (`clean=False`, `omission=False`, `misbinding=False`, `stable_symmetric=False`)
- **`pass_v4_feasible = False`** (`G-EXTRACT-v4` bloqueado en [`results/phase4/a1_extract_v4_pilot.json`](../results/phase4/a1_extract_v4_pilot.json))
- **Contrastes pareados Holm–Bonferroni vs baseline causal no regulado:**
  - `C1` (`omission/0.1/two_hop`): **`-12,76 pp`** (IC 95 % `[-15,76, -9,90] pp`, `p_holm = 0,0004`)
  - **`C2` (`misbinding/0.1/unknown`)**: **`+7,94 pp`** (IC 95 % `[+6,12, +9,90] pp`, `p_holm = 0,0004` — reduce `false_accept` del `16,28 %` baseline al **`8,33 %`**)
  - `C3` (`misbinding/0.1/{delayed, compare}`): **`-56,97 pp`** (IC 95 % `[-60,35, -53,45] pp`, `p_holm = 0,0004`)

| Celda (`ruido / estrato`, `N=768`) | Exactitud (`acc`) | Cobertura (`cov`) | Precisión condicional | FAR (`false_accept`) | Baseline causal (`oracle_ok`) | Pre-puerta estructural (`BeliefStoreV4 + SearchV4`) |
|---|---:|---:|---:|---:|---:|---|
| `omission / 0.0 / two_hop` | `92,19 %` | `92,19 %` | **`100,00 %`** | `0,00 %` | `100,00 %` | `acc = 92,58 %` (`100 %` cond.) |
| `omission / 0.0 / replace` | `87,89 %` | `87,89 %` | **`100,00 %`** | `0,00 %` | `100,00 %` | `acc = 92,58 %` (`100 %` cond.) |
| `omission / 0.0 / alias` | `83,59 %` | `83,59 %` | **`100,00 %`** | `0,00 %` | `0,00 %` | **`acc = 97,27 %`** (`100 %` cond.) |
| `omission / 0.0 / symmetric` | `81,64 %` | `81,64 %` | **`100,00 %`** | `0,00 %` | `0,00 %` | **`acc = 97,27 %`** (`100 %` cond.) |
| `omission / 0.0 / count` | `26,17 %` | `26,17 %` | **`100,00 %`** | `0,00 %` | `100,00 %` | **`acc = 100,00 %`** (`768/768`) |
| `omission / 0.0 / compare` | `21,48 %` | `21,48 %` | **`100,00 %`** | `0,00 %` | `100,00 %` | **`acc = 97,66 %`** (`750/768`) |
| `omission / 0.0 / delayed` | `31,25 %` | `31,25 %` | **`100,00 %`** | `0,00 %` | `100,00 %` | `acc = 46,09 %` (`100 %` cond.) |
| `omission / 0.0 / historical` | `55,08 %` | `55,08 %` | **`100,00 %`** | `0,00 %` | `100,00 %` | `acc = 69,53 %` (`100 %` cond.) |
| `omission / 0.0 / stable20 / 50` | `9,77 %` | `9,77 %` | **`100,00 %`** | `0,00 %` | `100,00 %` | `acc = 53,12 %` (`100 %` cond.) |
| `omission / 0.0 / retracted / unknown` | `100,00 %` | `0,00 %` | — | **`0,00 %`** | `100,00 %` | `FAR = 0,00 %` |
| `omission / 0.1 / two_hop` | `65,76 %` | `67,58 %` | **`97,30 %`** | `0,00 %` | `78,52 %` | `acc = 65,89 %` (`96,02 %` cond.) |
| `omission / 0.1 / retracted + unknown` | `100,00 %` | `0,00 %` | — | **`0,00 %`** | `94,66 %` | `FAR = 0,00 %` |
| `omission / 0.25 / retracted + unknown` | `100,00 %` | `0,00 %` | — | **`0,00 %`** | `86,40 %` | `FAR = 0,00 %` |
| `misbinding / 0.1 / unknown` | **`91,67 %`** | `8,33 %` | — | `8,33 %` | `83,72 %` | `FAR = 8,59 %` |
| `misbinding / 0.1 / two_hop` | `69,27 %` | `77,99 %` | `88,81 %` | `0,00 %` | `81,12 %` | `acc = 69,79 %` (`86,59 %` cond.) |

### 3.3 Autopsia diagnóstica post-hoc (sin modificar resultados publicados)

La comparación entre la salida estructural previa (`BeliefStoreV4 + NaturalTemporalSearchV4`) y la salida tras `SupportGateV4` en `omission/0.0` (`N=256`, semilla `7`) explica exactamente por qué falló el cierre:

1. **Defectos de calibración agrupada en `Cal-Ingest` (`tau_admit = -14,18` global):** `model.ground()` devuelve log-verosimilitudes intrínsecamente más bajas en frases de tipo `registered_at` y `reports_to` (turno 2) que en `visit` o `filed` (turnos `12..50`). Al ajustar un único umbral escalar sobre los `3.044` turnos limpios combinados, `tau_admit` rechazó erróneamente **`120/256` (`46,9 %`)** turnos limpios de `stable20/50` en `0.0` (`unavail_recheck`), y junto al filtro `paths() <= 0,5` descartó `138/256` de `delayed`.
2. **Defectos de cuantiles por operador en `SupportGateV4` (`Cal-Emit`):** Mezclar estratos distintos dentro del mismo grupo de operador elevó artificialmente los suelos a `tau_pmi["lookup"] = 23,73` (rechazando `111/256` aciertos limpios de `stable20/50` y `40/256` de `symmetric`), `tau_ground["count_compare"] = 16,89` y `tau_margin["count_compare"] = 0,9999` (rechazando `189/256` de `count` y `195/256` de `compare`, cuando el buscador estructural previo ya lograba **`100,00 %` en `count`** y **`97,66 %` en `compare`** con **`0,00 %` FAR**).
3. Además, se verificó en [`results/phase3/temp-v3-paired.jsonl.gz`](../results/phase3/temp-v3-paired.jsonl.gz) y aquí mismo que los umbrales literales de Fase 3 para `stable20/50` (`>= 98 %` en `omission/0.25`) son físicamente inalcanzables porque `omission/0.25` elimina literalmente el turno 1 en el `26,3 %` (`oracle_ok = 73,70 %`) de los mundos.

---

## 4. Verificación de integridad y cumplimiento de auditoría

- **Suite de pruebas (`HF_HUB_OFFLINE=1`, `0` intentos de red):** `& $py -m pytest -q` ejecutó **`191` pruebas**: **`187 passed`**, `3 skipped`, `0` fallos en Bloque A (`3/3` en [`test_phase4_migration.py`](../tests/test_phase4_migration.py), `2/2` en [`test_phase4_icl.py`](../tests/test_phase4_icl.py), `3/3` en [`test_phase4_temporal.py`](../tests/test_phase4_temporal.py), y `179/179` pruebas históricas previas). La única prueba en fallo (`tests/test_phase3_engineering.py::test_lock_determinism_dirty_tree_and_tamper`) corresponde al comprobador histórico de `scripts/lock_phase3.py`, que exige exactamente los `8` documentos `*FASE3*.md` originales del commit `88b1b28` previos a la incorporación de los informes finales en `aa1d467`.
- **Artefactos históricos:** `& $py scripts/verify_results.py` verificó **`265/265` artefactos** históricos y de Fase 3 intactos.
- **Cortafuegos Trampa A / B / C:** cumplidos íntegramente (`0,00 h` en códigos discretos, blanqueo `JEPA`, `CacheBlend` y `0.6B`; nomenclatura no latente en A1; particiones reservadas nuevas `P4 ` sin ajuste sobre `Test-v4`).

---

## 5. Recomendación Go / No-Go para el Bloque B (RunPod)

1. **Migración Platónica (A3) — No requiere RunPod (camino local viable):** El patrón **bi-encoder + `zero_prior_ridge` + CSLS + `BAAI/bge-reranker-v2-m3` (`Top-5`)** ya opera en `20,4 ms/consulta` con `2,08 GiB` VRAM y alcanza **`84,38 %` R@1 en `PAWS-Wiki`** (`99,48 %` R@5 con `bge-m3 → Qwen3-Embedding-0.6B`), aunque para `Factual` (paráfrasis sin solapamiento léxico) el cuello sigue siendo la recuperación densa Etapa 1 (`53,45 %` R@5 nativo).
2. **Lector ICL `LongStream` (A2) — **Go condicional** a RunPod (`Qwen3-4B` / `Qwen3-8B`) solo para la pregunta de escalado:** Bloque A demostró que `Qwen3-1.7B` falla al `0 %` en contexto largo incluso con `1024` tokens y formato perfecto (`100 %` solo con las 2 frases oráculo). Una sesión puntual de RunPod está justificada únicamente si se desea medir si `Qwen3-4B/8B` supera `>= 80 %` en `LongStream-1024/2048` y evaluar `LongMemEval`, o probar lectores externos de mayor tamaño.
3. **Memoria bitemporal `G-TEMP` / `G-EXTRACT` (A1) — **No-Go** al Bloque B sin reparación previa en local:** No debe gastarse crédito en GPU en la nube sobre `G-EXTRACT-v4` hasta corregir **localmente en Bloque A-bis** los dos bugs identificados en la autopsia: (i) calibrar `tau_admit` normalizado por relación o tipo de plantilla dentro de `Cal-Ingest`, y (ii) eliminar los cuantiles agrupados destructivos en `SupportGateV4` cuando los flags estructurales ya garantizan `FAR = 0,00 %` con `97–100 %` en `count/compare/alias`.
