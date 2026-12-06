# Plan de Fase 3: Memoria Bitemporal, Extracción Natural, Diagnóstico OAKS-B y Evaluación Externa (Q1, Q5 y Q7)

**Base auditada:** commit `c85d1f7` (`Implementa y documenta los experimentos y resultados auditados de la fase 2`) · **Autoridad:** Carta de Consenso Vinculante del Consejo de Investigación de Fase 3 (`V3.1`, `V3.2`, `V3.8`, `V3.9`, `V3.10`) · **Entorno físico y offline:** `1× NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`12.227 MiB` VRAM total / `9.432 MiB` $\approx 9,21\text{ GiB}$ VRAM libre en [RUNTIME.md](RUNTIME.md); Windows WDDM, controlador `591.86`), intérprete `..\marine-echo-jepa\.venv\Scripts\python.exe` (Python `3.12.13`, PyTorch `2.11.0+cu128`, Transformers `5.17.0`), `HF_HUB_OFFLINE=1` por defecto salvo **1** única descarga aislada fijada por SHA-256 en la Etapa 3.3A, topes operativos de VRAM **`<= 7,5 GiB`** (`Qwen3-0.6B`) / **`<= 8,0 GiB`** (`Qwen3-1.7B` bajo aislamiento de caché única) y presupuesto máximo asignado **`<= 6,30 GPU-hr`** (`<= 2,30 GPU-hr` en Etapa 3.1B + `<= 4,00 GPU-hr` primaria o `<= 4,50 GPU-hr` condicional si se omite `E-P3-3`, dentro del techo global de cartera `<= 16,00 GPU-hr`).

**Checkpoints locales verificados:** `Qwen/Qwen3-0.6B` (`c1899de`), `Qwen/Qwen3-1.7B` (`70d244c`), `all-mpnet-base-v2` (`e8c3b32`), `platonic-captioner-photo/text_jepa` (`c93499d`) y `paraphrase-multilingual-MiniLM-L12-v2` (`e8f8c21`).

**Referencias cruzadas:** [Consejo Fase 3 (ES)](CONSEJO_FASE3_ES.md) · [Diagnóstico y Auditoría](FASE3_DIAGNOSTICO_Y_AUDITORIA.md) · [Plan de Migración y Lectura](FASE3_PLAN_MIGRACION_Y_LECTURA.md) · [Plan de Compresión y Lector](FASE3_PLAN_COMPRESION_Y_LECTOR.md) · [Protocolo de Pruebas y Decisiones](FASE3_PROTOCOLO_PRUEBAS_Y_DECISIONES.md) · [Consejo Fase 2 (ES)](CONSEJO_FASE2_ES.md) · [Ejecución Fase 2 (ES)](PHASE2_EXECUTION_ES.md) · [Auditoría Fase 2](../results/phase2/audit.json) · [Stream Fase 2](../results/phase2/stream.json) · [Mala Atribución Fase 2](../results/phase2/stream-misbinding.json) · [Soporte Fase 2](../results/phase2/support.json) · [OAKS Fase 2](../results/phase2/oaks.json)

---

## Resumen ejecutivo, diagnóstico de partida (`c85d1f7`) y barreras de integridad

Este documento operacionaliza las preguntas de investigación **Q1** (memoria bitemporal y abstención calibrada), **Q5** (saltos indirectos, ruido de extracción, mala atribución y generalización temporal externa) y **Q7** (generalización sobre prosa natural, deuda de pruebas unitarias, rigor estadístico y trazabilidad) tras el cierre de la Fase 2.

La auditoría forense sobre `c85d1f7` demuestra que el plano bitemporal determinista ([pcl/stream_v2.py](../pcl/stream_v2.py), [pcl/belief_store.py](../pcl/belief_store.py) y [pcl/temporal_search.py](../pcl/temporal_search.py)) resuelve **`768/768 (100,00 %)`** en todos los estratos con `0/1.536` falsas aceptaciones bajo extracción limpia, pero colapsa ante cuatro defectos concretos en cuanto aparecen omisiones, errores de atribución o texto natural:

1. **Cuello de botella $(1-p)^2$ y caída de `two_hop` bajo omisión (`stream_v2.py:196-198`):** Al `10 %` de omisión independiente, `two_hop` cae a **`607/768 (79,04 %)`** (`delta = -0,2096`, IC 95 % `[-0,2383, -0,1823]`, `140` valores caducados erróneos + `21` `None`), quedando `0,96 pp` por debajo de la puerta del `80,0 %` ([audit.json](../results/phase2/audit.json#L125-L128)), y al `25 %` desciende a **`415/768 (54,04 %)`** (`delta = -0,4596`, IC 95 % `[-0,4935, -0,4258]`, `214` erróneos + `139` `None`). Como `BeliefStore.versions()` ([belief_store.py:58-97](../pcl/belief_store.py#L58-L97)) promociona a `ACTIVE` el último hecho observado sin detectar enlaces rotos ni dependencias (`decode()` deja `depends=()`), omitir `s4` o `s5` deja activo un predecesor obsoleto (`a` o `b`) bajo un techo Bayesiano puro de testigo único igual a $(1-p)^2 = 81,00\%$ ($p=0,10$) y $56,25\%$ ($p=0,25$).
2. **Explosión de falsas aceptaciones y sobrescritura silenciosa bajo mala atribución (`stream_v2.py:199-205`):** Reasignar `claim.subject` a `old_team` dejando intactos `relation`, `value`, `valid` y `observed` dispara el `FAR` de `unknown` a **`152/768 (19,79 %)`** al `10 %` (`81` por `s4` + `71` por `s1`) y **`255/768 (33,20 %)`** al `25 %` (`150` por `s4` + `105` por `s1`); degrada `delayed` a **`570/768 (74,22 %)`** (`137` `None` + `61` sobrescrituras erróneas a `b` desde `s3`) al `10 %` y **`318/768 (41,41 %)`** (`295` `None` + `155` `b`) al `25 %`; y convierte `compare` en empates `1 vs 1` (`618/768` con `144` empates al `10 %`; `444/768` con `277` empates al `25 %`).
3. **Inversión matemática en `AdaptiveSupport.margin` (`belief_store.py:145-146`, `support_gate.py:55-108`):** La fórmula `0,99 / sqrt(2 * ln(max(2, size)))` es estrictamente decreciente con `size` (`size=7 -> 0,5014`, `size=5 -> 0,5518`, `size=2 -> 0,8408`): cuantas más frases se omiten, **mayor** resulta el margen. Al calibrar únicamente sobre `replace` (`size <= 5`), el umbral cuantil queda anclado en `0,5518` (`missed` siempre `False`, derivando `alpha` de `0,05` a `0,14–0,18`), mientras `pmi = yes - no` es siempre positivo (`22,92–71,13` nats) al evaluar una frase literal aislada frente a `"empty"`. Resultado: acepta el `100 %` de los candidatos no retractados con `size <= 5`, produciendo **`9/1.536 (0,59 %)`** de FAR al `10 %` (`9/63` en `retracted`) y **`104/1.536 (6,77 %)`** al `25 %` (`104/184` en `retracted`).
4. **Estado estrictamente exploratorio de OAKS-B (`oaks_phase2.py`):** El salto de `26/128 (20,31 %)` a `82/128 (64,06 %)` (`+43,75 pp`, IC `[+36,72, +53,91]`) mezcla simultáneamente cambio de representación (`data["facts"]` con `688` frases vs `data["chunks"]` con `871` coincidencias regex y `997` normalizadas, incluyendo `159` falsos positivos en prosa) con cambio de lector (LLM `0.6B` vs intérprete simbólico que inspeccionó plantillas de `manifest["test"]`). Además, el defecto `"Equal"` en [oaks_phase2.py:82](../pcl/oaks_phase2.py#L82) provoca **`20/26`** errores en `comparison_fact` (`6/32` vs `8/32`, ya que el oro acepta `"same"`), y el retardo aguas arriba de `1–11` fragmentos en `chunk_to_answer` limita el seguimiento simple sobre los `3.767` ítems a `2.606/3.767 (69,18 %)` (`9/32` en `prior`; solo `3` `lag_zero` simples).

### Cortafuegos obligatorios de integridad científica

- **Barrera Trampa A (Bypass Simbólico):** `BeliefStore`, `TemporalSearch`, `SupportGate`, `entity_linker`, el extractor estructurado y `oaks_phase2.py` constituyen estrictamente un **Plano de Control Bitemporal No Latente y Referencia Textual** (acoplado, cuando proceda, a un **Lector LLM Congelado**). Queda prohibido etiquetar sus resultados como *"memoria latente"* o *"revisión neuronal de creencias"*. Cualquier brazo híbrido futuro que reclame beneficio latente deberá superar una ablación de 3 brazos (`Control-Plane-Only` vs `Latent-Only` vs `Combined`, exigiendo `Combined - Control-Plane-Only >= +10,0 pp`, `CI_low > 0`).
- **Barrera Trampa B (Coste Hundido):** Se asignan **`0,00 GPU-hr`** a reintentar códigos de 4 dígitos en un único vector global, recuperación `J1` LeJEPA, prefijos blandos de 8 ranuras para hechos cortos (`37–43×` texto, `-12,50 pp` en `changed` OAKS-B) o a intentar superar el retardo estructural de `1–11` fragmentos en OAKS-B (`lag_zero`).
- **Barrera Trampa C (Fuga Exploratorio $\to$ Confirmatorio):** El panel `128-Q` de `manifest["test"]` y la corrección `"Equal" -> "same"` de [pcl/oaks_phase2.py:82](../pcl/oaks_phase2.py#L82) quedan confinados de forma permanente como **diagnóstico exploratorio**. Toda ejecución confirmatoria exige un árbol Git limpio, congelamiento previo de **`pre_run_source.zip` + `protocol_sha256`** mediante `scripts/lock_phase3.py`, eliminación de diccionarios oráculo `aliases` y regexes de plantilla, y respeto estricto a las reglas de partición (`N >= 128` en calibración y `N >= 256` unidades independientes en test).

---

## 1. Qué hacer y cómo (`G-TEMP-v3`, `G-EXTRACT-v3`, `G-OAKS-DIAG`, `G-EXT-v3`)

Todas las etapas de este plan exigen haber aprobado previamente la Etapa 3.0A (`G-ENG-v3`, `0,00 GPU-hr`) y la Puerta 0B (`G-READER-0` / `E-P3-1`, que determina el perfil de lector `Qwen3-1.7B` vs `0.6B` con `>= 80,0 %` de suelo sin comprimir). Cualquier etapa que proyecte `> 125 %` de su tope de GPU-horas al completar la semilla 1 o el primer `10 %` aborta limpiamente hacia su rama de contingencia.

### 1.1 Etapa 3.1B — Sustrato `stream_v3` y `BeliefStore` + `SupportGate` corregidos (`G-TEMP-v3`, `<= 0,30 GPU-hr`)

El objetivo es resolver el colapso por omisiones, mala atribución e inversión de `AdaptiveSupport` **sin introducir atajos específicos de `stream_v2`** (resolución `FM-3.4` del Consejo).

1. **Eliminación explícita de heurísticas frágiles:**
   - **Eliminar la penalización por edad bruta $\Delta v \ge 3$:** Un hecho `stable` establecido en `t = 1` y consultado en `t = 20` o `t = 50` no debe recibir decaimiento alguno por el paso de turnos irrelevantes.
   - **Eliminar el atajo `subject == value`:** En Fase 2 solo capturaba los `71/152` auto-bucles de `s1`, dejaba pasar los `81/152` errores de `s4` (más `delayed` y `compare`) y rompe las relaciones simétricas o reflexivas válidas.
   - **Eliminar el tipado ontológico rígido `PERSON/TEAM`:** Se prohíbe codificar esquemas fijos de 3 relaciones (`"lead"`, `"place"`, `"visit"`) o roles fijos; la cardinalidad relacional (funcional frente a acumulativa) y las restricciones de compatibilidad se **infieren empíricamente del registro de calibración**.

2. **Regla primaria `k = 1` (testigo único) y separación de borrado vs hueco de extracción:**
   - **Primacía absoluta de `k = 1`:** Todo criterio de aprobación/rechazo de `G-TEMP-v3` se evalúa sobre flujos de **testigo único (`k = 1`)**. La corroboración multiparáfrasis **`k = 2`** (evaluada tanto con omisiones independientes `rho = 0` como con omisiones positivamente correlacionadas `rho = 0,5`) queda degradada exclusivamente a **curva secundaria de sensibilidad** y nunca puede rescatar un fallo en `k = 1`.
   - **Separación entre borrado de sensores (`stream_v2`) y hueco de extracción (`stream_v3`):**
     - En **`stream_v2`** (`continue` puro sin rastro del turno), si se borra la única oración que introduce `new` o `c`, el techo Bayesiano insuperable es $(1-p)^2 = 81,00\%$ ($p=0,10$) y $56,25\%$ ($p=0,25$). El objetivo aquí es acotar el riesgo selectivo (convertir los `140` / `214` valores obsoletos emitidos con confianza `0,99` en **abstenciones calibradas** y reducir `FAR <= 2,0 %` al `10 %` y `<= 5,0 %` al `25 %`).
     - En **`stream_v3`**, cuando el extractor falla sobre un **turno observado presente en el registro cronológico** (omisión realista de extracción o confianza insuficiente), el almacén marca explícitamente un hueco **`unparsed_turn_gap`** sobre la entidad/alias mencionada en el turno sin adivinar ni fabricar hechos, habilitando la relectura dirigida del turno o la abstención calibrada.

3. **Propagación de saltos top-$B = 3$ suave-reversible, anclaje `s_ground` e histéresis `tau_overwrite`:**
   - **Señal estructural de hueco/rotura (cero penalización por edad):** `BeliefStore` reduce la verosimilitud efectiva $\ell_{\text{eff}}(c)$ únicamente ante señales estructurales verificables: (i) nodo `RETRACTED` o `NEEDS_RECHECK` en la ruta candidata, (ii) **salto huérfano / dependencia rota** (el candidato de salto 1 $x_1$ carece de salto 2 consistente en la ventana temporal), o (iii) presencia de un **`unparsed_turn_gap`** posterior a `v_claim` que mencione la entidad o alias consultados (lo cual nunca se activa en turnos no relacionados de hechos `stable` en `t >= 20, 50`).
   - **Búsqueda en haz suave-reversible (`TemporalSearch.ask`, $B = 3$):** Sustituye la selección voraz de `first[0].value` ([temporal_search.py:67-68](../pcl/temporal_search.py#L67-L68)) por propagación sobre los top-$B = 3$ haces de salto 1 ponderados por probabilidad conjunta $P_{\text{hop}}(x_1, x_2 \mid v, t) = \sigma(\ell_{\text{eff}}(c_1)) \cdot \sigma(\ell_{\text{eff}}(c_2 \mid x_1))$, absteniéndose cuando el mejor haz cae por debajo del umbral de soporte o entra en conflicto.
   - **Puntuación de anclaje al turno (`s_ground`) e histéresis de sobrescritura (`tau_overwrite`):** Para cada tripleta extraída frente a su turno fuente bruto, se calcula `s_ground` combinando similitud coseno congelada de `all-mpnet-base-v2` y log-probabilidad de implicación contextual en `Qwen` ($\log P(\text{claim} \mid \text{source\_turn}) - \log P(\text{claim} \mid \text{empty})$). Una afirmación entrante entra como `NEEDS_RECHECK` (incapaz de sobrescribir una afirmación `ACTIVE` consolidada en `delayed`, fabricar un enlace en `unknown` o incrementar conteos en `compare`) si su log-odds combinado de extracción y anclaje no supera **`tau_overwrite`**. Ante conflicto sin dominancia clara, `BeliefStore` etiqueta **`CONFLICT`** en lugar de ejecutar una sobrescritura silenciosa. En `stream_v2` heredado, `s_ground` detecta la discordancia de procedencia de forma natural sin `claim.subject in claim.text`; en `stream_v3` con **correferencia consistente**, la ambigüedad pronominal reduce `s_ground` por debajo de `tau_overwrite` y frena la fabricación en `unknown` y las sobrescrituras falsas en `delayed`.
   - **Cardinalidad aprendida de los datos:** Durante la fase de calibración, el sistema infiere automáticamente qué relaciones admiten multiplicidad acumulativa frente a reemplazo funcional sin nombres de relación codificados en duro.

4. **Reparación matemática de `AdaptiveSupport` y congelamiento de `<= 3` escalares por SHA-256:**
   - **Margen extremo no invertido ([pcl/belief_store.py](../pcl/belief_store.py), [pcl/support_gate.py](../pcl/support_gate.py)):** Se reemplaza la constante `0,99` y la división por $\sqrt{2\ln(\max(2, \text{size}))}$ por el margen aditivo:
     $$M(c_{\text{top}}; N_{\text{eff}}) = (s_1 - s_2) - \kappa \sqrt{\frac{2 \ln(\max(2, N_{\text{eff}}))}{d_{\text{eff}}}}$$
     donde $s_1 = \sigma(\ell_{\text{eff}}(c_{\text{top}})) \in (0, 1)$, $s_2 = \max(\sigma(\ell_{\text{eff}}(c_{\text{runner\_up}})), s_{\text{retract\_risk}})$ captura la competencia más fuerte o el riesgo de retractación/hueco omitido, $N_{\text{eff}}$ es el número de afirmaciones competidoras en la ventana de consulta, $d_{\text{eff}}$ es la escala normalizada del bloque y **$\kappa = 1,0$ queda fijado a priori** por concentración subgaussiana (sin ajuste libre). Cuando aumenta el ruido u omisión sin corroboración, $s_1$ cae y $s_{\text{retract\_risk}}$ crece, garantizando que $M$ sea **monótonamente no creciente con el ruido**.
   - **$\Delta_{\text{PMI}}$ contextual frente a `"Unknown"`:** En lugar de comparar una oración aislada contra `"empty"` (`> 0`), el lector evalúa la **ventana cronológica top-$k$** (incluyendo etiquetas de conflicto o huecos) y exige:
     $$\Delta_{\text{PMI}} = \log P(\text{ans} \mid \text{ev}) - \max\big(\log P(\text{ans} \mid \text{empty}),\; \log P(\text{"Unknown"} \mid \text{ev})\big) \ge \tau_{\text{pmi}}$$
   - **Calibración mixta en `N = 128` mundos `Cal*` y actualización válida de `gate.observe()`:** Se calibran y **congelan mediante hash SHA-256 únicamente `<= 3` escalares globales** (**`tau_overwrite`**, **`tau_pmi`** y **`alpha_target`**) sobre **`N = 128` mundos `Cal*` disjuntos (`seed + 1000`, nunca `N = 50`)** que cubren conjuntamente todas las condiciones (`replace`, `retracted`, `unknown`, `stable`, `two_hop`, `symmetric`). Se corrige `gate.observe()` ([support_gate.py:106-108](../pcl/support_gate.py#L106-L108)) para actualizar `alpha` en el rango acotado `[0,005, 0,25]` frente a errores reales de cobertura negativa, nunca frente a un suelo recortado donde `missed` sea idénticamente `False`.

5. **Estratos obligatorios nuevos en `stream_v3` (`N = 256` mundos × `3` semillas `{7, 17, 29}` = `768`/estrato):**
   - **Relaciones simétricas** (p. ej., emparejamientos o colaboraciones mutuas): verifica `0` rechazos falsos por reflexividad y búsqueda bidireccional consistente.
   - **Hechos `stable` de largo horizonte (`t >= 20` y `t >= 50`):** entre `19` y `49` turnos intercalados no relacionados, exigiendo retención `>= 98,0 %` y falsa abstención `<= 1,0 %`.
   - **Mala atribución con correferencia consistente:** oraciones con pronombres o sintagmas nominales definidos ambiguos (*"The unit reports to..."*, *"They completed a visit..."*) donde **es imposible** explotar el atajo léxico `claim.subject in claim.text`.

---

### 1.2 Etapa 3.1B — Extractor natural `Qwen3-1.7B` + `entity_linker` (`G-EXTRACT-v3`, `<= 1,50 GPU-hr`)

El objetivo es sustituir por completo las `6` expresiones regulares de [pcl/stream_v2.py:51-61](../pcl/stream_v2.py#L51-L61), las `4` plantillas `re.fullmatch` de [pcl/temporal_search.py:45-50](../pcl/temporal_search.py#L45-L50), el diccionario oráculo `aliases` y el filtro `device-` por un sistema de ingesta en prosa natural totalmente compatible con la barrera **Trampa A** (clasificado explícitamente como **Plano de Control Bitemporal No Latente + Lector LLM Congelado**).

1. **Ingesta secuencial estrictamente ciega a la consulta (`query-blind sequential turn ingestion`):**
   - Cada turno o sesión de la versión en prosa natural de `stream_v3` entra cronológicamente con `observed_at = turn_index` y marca temporal efectiva explícita si aparece en el texto, **sin ningún conocimiento de consultas futuras ni prefiltrado de relevancia**.
2. **Extractor estructurado agnóstico al dominio (`pcl/natural_extractor.py`):**
   - Ejecuta **`Qwen3-1.7B` BF16 congelado (`HF_HUB_OFFLINE=1`, VRAM `<= 7,5 GiB`)** con un único prompt genérico desarrollado exclusivamente sobre datos sintéticos/dev de `stream_v3` (cero plantillas de prueba), generando tuplas JSON: `(subject, relation, value, op in {assert, retract}, valid_hint, evidence_span, confidence)`.
   - Calcula la probabilidad logarítmica de extracción `p_ext` y verifica la existencia literal de `evidence_span` como subcadena del turno fuente para inicializar los log-odds reversibles y `s_ground` en `BeliefStore`.
   - Registra de forma obligatoria **`extract_fail_rate`** (tasa de turnos sin JSON válido o con falla de esquema) creando automáticamente nodos `unparsed_turn_gap` cuando corresponda.
3. **Enlazador híbrido de entidades sin diccionario `aliases` (`pcl/entity_linker.py`):**
   - Detecta aserciones explícitas de alias emitidas por el propio extractor (`relation in {"alias", "also_known_as", "role_holder"}`).
   - Resuelve menciones no vistas mediante puntuación en 2 etapas: **(i) similitud léxica / acrónimos / solapamiento de iniciales** y **(ii) similitud coseno densa con `all-mpnet-base-v2`** sobre descripciones contextuales acumuladas de cada entidad, fusionando identidades únicamente si la puntuación supera el umbral calibrado $\tau_{\text{link}}$ (o conservando aristas suaves de correferencia revisables con `BeliefStore.revise()`).
4. **Planificador genérico + RRF de 3 canales (`TemporalSearch` v3):**
   - Descompone preguntas naturales mediante un clasificador genérico en `Qwen3-1.7B` hacia el esquema de operadores `{lookup, multi_hop, temporal_as_of, count, compare, abstain_check}` + entidades y ventana temporal objetivo.
   - Recupera sobre `BeliefStore` mediante **RRF de 3 canales** (`BM25 + all-mpnet-base-v2 + vecindario del grafo de entidades`) y entrega al lector congelado las evidencias cronológicas junto con sus etiquetas explícitas de estado (`ACTIVE`, `SUPERSEDED (as of t)`, `RETRACTED`, `LOW_SUPPORT`, `CONFLICT`).
   - **Bloqueo duro:** Si `G-EXTRACT-v3` falla, **bloquea al `100 %` la descarga externa de la Etapa 3.3A (`0,00 GPU-hr` externos)**.

---

### 1.3 Etapa 3.1B — Diagnóstico limpio OAKS-B (`G-OAKS-DIAG`, `<= 0,50 GPU-hr`)

Este bloque desacopla las variables confundidas de Fase 2 en OAKS-B respetando simultáneamente la **Trampa A** y la **Trampa C**. **No bloquea la Etapa 3.3A**.

1. **Corrección pre-registrada de [pcl/oaks_phase2.py:82](../pcl/oaks_phase2.py#L82):**
   - Sustituir `"Equal"` por `"same"` en `return a if x > y else b if y > x else "same"` **únicamente para las ejecuciones de diagnóstico de Fase 3** (manteniendo intacto el histórico `results/phase2/oaks.json` de Fase 2).
2. **Matriz Factorial 2×2 (cortafuegos Trampa A):**
   Evaluada tanto sobre el panel congelado de 128 preguntas (estrictamente etiquetado como **diagnóstico exploratorio**) como sobre el **split disjunto `(qid, tick)` (`manifest_v3.json`)** construido a partir de `OAKSB04..11` en `runs/external/oaks-b.json` (etiquetado **Plano de Control No Latente / RAG**):

| Brazo | Corpus de entrada | Seguimiento / Recuperación | Lector de respuesta | Qué aísla |
|---|---|---|---|---|
| **`A1` (Baseline histórico)** | `data["facts"]` curado (`688` frases) | Top-3 IDF (1 salto) | `Qwen3-0.6B` / `Qwen3-1.7B` congelado | Reproduce `26/128` y separa efecto `0.6B` vs `1.7B` |
| **`A2` (RAG Bitemporal — Primario LLM)** | `data["chunks"]` bruto (`871` cláusulas) | Extractor general Fase 3 $\to$ `BeliefStore` + `TemporalSearch` | `Qwen3-0.6B` / `Qwen3-1.7B` congelado | **Aísla la ganancia del control bitemporal con lector LLM** |
| **`A3` (Control simbólico curado)** | `data["facts"]` curado | Intérprete simbólico / `BeliefStore` | `BeliefStore.answer()` determinista | Aísla la pérdida por omisión curada (`688` vs `871`) |
| **`A4` (Cota superior simbólica bruta)** | `data["chunks"]` bruto | `oaks_phase2` (`"same"`) / Extractor general | Determinista | Cota superior eliminando errores de síntesis LLM |

3. **Reglas de cuarentena Trampa B y Trampa C en OAKS-B:**
   - **Prohibición en el split disjunto:** En `manifest_v3.json` (`A2`), queda **prohibido** usar las regexes `re.fullmatch` de `oaks_phase2.py:43-82` desarrolladas tras ver `manifest["test"]`; debe ejecutarse el extractor general independiente de plantillas validado en `G-EXTRACT-v3`.
   - **Cuarentena de `lag_zero`:** Debido al retardo aguas arriba de `1–11` fragmentos en `chunk_to_answer[t]` (`69,18 %` techo en `3.767` ítems), `lag_zero` permanece como mero indicador ciego de diagnóstico y se asignan `0,00 GPU-hr` a ajustar OAKS-B.

---

### 1.4 Etapa 3.3A — Evaluación externa (`G-EXT-v3`, `<= 4,00 GPU-hr` primaria / `<= 4,50 GPU-hr` condicional)

**Prerrequisitos bloqueantes:** `G-ENG-v3`, `G-READER-0` (`E-P3-1`), `G-TEMP-v3` y `G-EXTRACT-v3` deben haber aprobado en su totalidad.

1. **Protocolo de adquisición única fijada por SHA-256 (`scripts/acquire_external_v3.py`):**
   - Hasta completar los prerrequisitos anteriores, rige **`HF_HUB_OFFLINE=1` estricto**.
   - Una vez desbloqueado, un único script aislado ejecuta `HF_HUB_OFFLINE=0` para descargar el conjunto externo, registra en `results/phase3/external_manifest.json` la revisión exacta del repositorio, licencia, **SHA-256 de los archivos brutos** y el desglose de estratos validado con `validate_panel()`, e inmediatamente vuelve a bloquear **`HF_HUB_OFFLINE=1`** para todas las corridas neuronales.
2. **Objetivo externo primario (`<= 4,00 GPU-hr`): `MemoryAgentBench FactConsolidation`:**
   - Evalúa de forma directa consolidación factual continua, sobrescrituras, intervenciones obsoletas frente a no relacionadas y consolidación multisalto sobre flujos compactos (**$N \ge 256$ ítems reservados**).
   - **Disciplina de calibración:** Se evalúa como brazo primario la **transferencia zero-shot** de los `<= 3` escalares congelados por SHA-256 en `stream_v3`. Solo se permite como máximo **1** brazo opcional de recalibración conforme si el benchmark aporta un split disjunto dedicado de **`N >= 128`** ítems (nunca `N = 50`).
3. **Objetivo secundario estrictamente condicional (`LongMemEval-S`, `N = 100–128` estratificado):**
   - **Sonda previa obligatoria de rendimiento (10 historiales):** Antes de procesar el subconjunto estratificado (`knowledge-update`, `temporal-reasoning`, `multi-session`, `abstention`, `single-session-user`), se ejecuta una sonda de ingesta **100 % cronológica y ciega a la consulta** (cribador ligero de turnos en `Qwen3-0.6B` seguido de extracción JSON estructurada en `Qwen3-1.7B` solo sobre turnos candidatos con cambio de estado, **prohibido cualquier filtrado de relevancia/saliencia respecto a la consulta**).
   - **Regla de presupuesto (`<= 4,50 GPU-hr`):** `LongMemEval-S` solo se desbloquea si la sonda proyecta **`<= 4,50 GPU-hr`** totales (aproximadamente `<= 2,2 min` por historial de `115k` tokens, ya sea dentro del margen restante si no corre `E-P3-3` o sustituyendo a `MAB`). Si la proyección supera `4,50 GPU-hr`, **`LongMemEval-S` se difiere automáticamente** y `MemoryAgentBench FactConsolidation` queda como único benchmark externo confirmatorio.
4. **Cinco controles negativos y ablaciones obligatorios (bajo etiqueta explícita Trampa A — Plano de Control No Latente + Lector LLM Congelado):**
   - **(C1) Evidencia Vacía / Prior Paramétrico:** detecta respuestas memorizadas en el preentrenamiento de `Qwen3-1.7B`.
   - **(C2) RAG Plano `BM25 + all-mpnet-base-v2` Top-$k$ (`sin BeliefStore`):** mismo troceado, mismo presupuesto de tokens recuperados y mismo lector `Qwen3-1.7B`, pero sin versionado bitemporal ni puerta de abstención. Es el **comparador confirmatorio principal**.
   - **(C3) Heurística de Solo Recencia:** gana el fragmento más reciente por palabra clave de entidad sin grafos ni conflictos/retractaciones.
   - **(C4) Historial Barajado / Sesión Errónea:** confirma sensibilidad causal del lector al orden temporal y al estado recuperado.
   - **(C5) Techo de Contexto Oráculo:** evalúa los turnos/hechos dorados directamente en el lector `Qwen3-1.7B` para separar error de extracción/enlace frente a error de síntesis del lector.

---

### 1.5 Artefactos `pcl/`, `scripts/` y comandos CLI exactos

#### Inventario de archivos a crear o modificar en Fase 3
- **Módulos a actualizar (conservando trazabilidad y sin alterar resultados congelados de Fase 2 en `results/phase2/`):**
  - [pcl/belief_store.py](../pcl/belief_store.py): nuevo margen no invertido en `AdaptiveSupport.margin` ($\kappa = 1,0$), corrección de `gate.observe()` en `[0,005, 0,25]`, estados `CONFLICT` / `LOW_SUPPORT` / `unparsed_turn_gap`, cardinalidad aprendida e histéresis con anclaje `s_ground`.
  - [pcl/support_gate.py](../pcl/support_gate.py): calibración mixta en `N = 128` mundos `Cal*`, cálculo $\Delta_{\text{PMI}}$ contextual frente a `"Unknown"`, congelamiento SHA-256 de `<= 3` escalares (`tau_overwrite`, `tau_pmi`, `alpha_target`).
  - [pcl/temporal_search.py](../pcl/temporal_search.py): v3 con haz suave-reversible top-$B = 3$, RRF de 3 canales y soporte a descomposiciones genéricas sin regex `fullmatch` ni `aliases` oráculo.
  - [pcl/oaks_phase2.py](../pcl/oaks_phase2.py): parche pre-registrado `"Equal" -> "same"` en línea `82` condicionado a modo Fase 3 (`--phase3-same`) para preservar reproducibilidad de Fase 2.
- **Módulos nuevos de Fase 3:**
  - `pcl/stream_v3.py`: generador e inyector natural de `stream_v3` (estratos simétricos, `stable` a `t >= 20, 50`, mala atribución con correferencia consistente, huecos `unparsed_turn_gap` y curva secundaria `k = 2` con `rho in {0, 0,5}`).
  - `pcl/natural_extractor.py`: extractor JSON agnóstico sobre `Qwen3-1.7B` BF16 con verificación de `evidence_span` y registro de `extract_fail_rate`.
  - `pcl/entity_linker.py`: resolución híbrida en 2 etapas (léxica/acrónimos + coseno `all-mpnet-base-v2` + alias explícitos) sin diccionario `aliases`.
  - `pcl/oaks_diag_v3.py`: matriz factorial `2×2` (`A1–A4`) sobre `manifest["test"]` (cuarentena exploratoria) y split disjunto `manifest_v3.json`.
  - `pcl/external_eval.py`: evaluador unificado offline para `MemoryAgentBench FactConsolidation` (+ sonda condicional `LongMemEval-S`) y los 5 controles negativos.
  - `scripts/acquire_external_v3.py`, `scripts/verify_phase3.py`, `scripts/lock_phase3.py`, y `tests/test_phase3_temporal.py`.

#### Comandos CLI reproducibles (entorno `..\marine-echo-jepa\.venv\Scripts\python.exe`)

```powershell
# 1. Etapa 3.0A — Pruebas unitarias y bloqueo previo de código (0,00 GPU-hr, offline)
$env:HF_HUB_OFFLINE = "1"
..\marine-echo-jepa\.venv\Scripts\python.exe -m pytest tests/test_phase3_temporal.py -v
..\marine-echo-jepa\.venv\Scripts\python.exe scripts/lock_phase3.py --pre-run --out results/phase3

# 2. Etapa 3.1B — G-TEMP-v3 (k=1 primario + curva k=2 secundaria, <= 0,30 GPU-hr)
..\marine-echo-jepa\.venv\Scripts\python.exe -m pcl.stream_v3 --cal-n 128 --test-n 256 --seeds 7 17 29 --out results/phase3/temp_v3

# 3. Etapa 3.1B — G-EXTRACT-v3 (Extractor Qwen3-1.7B + entity_linker, sin aliases/regex, <= 1,50 GPU-hr)
..\marine-echo-jepa\.venv\Scripts\python.exe -m pcl.natural_extractor --stream results/phase3/temp_v3/natural_worlds.jsonl.gz --out results/phase3/extract_v3

# 4. Etapa 3.1B — G-OAKS-DIAG (Diagnóstico limpio 2x2 factorial + parche "same", <= 0,50 GPU-hr)
..\marine-echo-jepa\.venv\Scripts\python.exe -m pcl.oaks_diag_v3 --manifest runs/external/oaks-b.json --out results/phase3/oaks_diag

# 5. Etapa 3.3A — Adquisición única externa (SOLO tras aprobar G-TEMP-v3 y G-EXTRACT-v3)
$env:HF_HUB_OFFLINE = "0"
..\marine-echo-jepa\.venv\Scripts\python.exe scripts/acquire_external_v3.py --target mab_fact_consolidation --manifest results/phase3/external_manifest.json

# 6. Etapa 3.3A — Evaluación externa G-EXT-v3 + 5 controles (HF_HUB_OFFLINE=1 restaurado, <= 4,00 GPU-hr)
$env:HF_HUB_OFFLINE = "1"
..\marine-echo-jepa\.venv\Scripts\python.exe -m pcl.external_eval --benchmark mab_fact_consolidation --n 256 --seeds 7 17 29 --scalars results/phase3/temp_v3/frozen_scalars.json --out results/phase3/ext_mab

# 7. Etapa 3.3A (Condicional) — Sonda de 10 historiales LongMemEval-S (abortar si > 4,50 GPU-hr)
..\marine-echo-jepa\.venv\Scripts\python.exe -m pcl.external_eval --benchmark longmemeval_s --preflight-n 10 --max-gpu-hr 4.50 --out results/phase3/ext_lme_preflight

# 8. Etapa 3.4 — Auditoría estadística Holm-Bonferroni y sellado SHA-256 final (0,00 GPU-hr)
..\marine-echo-jepa\.venv\Scripts\python.exe scripts/verify_phase3.py --in results/phase3 --out results/phase3/audit.json
..\marine-echo-jepa\.venv\Scripts\python.exe scripts/lock_phase3.py --finalize --audit results/phase3/audit.json
```

---

## 2. Qué resultados esperar

Las evaluaciones confirmatorias de `G-TEMP-v3 + G-EXTRACT-v3` constituyen la familia Holm-Bonferroni **$M = 4$** ($\alpha = 0,05$, $\alpha_1 = 0,0125$, `C_T1..C_T4`), y las de `G-EXT-v3` constituyen la familia **$M = 3$** ($\alpha = 0,05$, $\alpha_1 = 0,0167$, `C_E1..C_E3`), todas calculadas mediante **bootstrap pareado por unidad de `10.000` réplicas** sobre $N \ge 256$ unidades independientes promediadas en `SEEDS = (7, 17, 29)`. Las métricas secundarias (`k = 2` con `rho in {0, 0,5}`, `25 %` estrés y `G-OAKS-DIAG`) se reportan como diagnósticos exploratorios/secundarios.

| Puerta / Contraste | Escenario Optimista | Escenario Base (Objetivo Confirmatorio / Umbral de Puerta) | Escenario Pesimista |
|---|---|---|---|
| **`G-TEMP-v3` Limpio (`0 %` ruido, `k = 1`)** | `100,0 %` en todos los estratos; `FAR = 0,0 %` | **`>= 99,0 %`** en todos los estratos; **`FAR <= 1,0 %`** | `< 99,0 %` o `FAR > 1,0 %` por fallo de cardinalidad |
| **`G-TEMP-v3` Omisión `10 % / 25 %` (`k = 1`, `C_T1`)** | `two_hop` selectivo `>= 95 %` (`cov >= 80 %`); `FAR <= 1,0 % / 3,0 %` | **`two_hop` selectivo `>= 92,0 %`** a cobertura **`>= 78,0 %`** en `stream_v3` (`p_holm < 0,05` vs `BeliefStore` Fase 2); **`FAR <= 2,0 %`** (`10 %`) / **`<= 5,0 %`** (`25 %`) | `two_hop` selectivo `< 92,0 %` o `FAR > 2,0 %` (`10 %`) / `> 5,0 %` (`25 %`) |
| **`G-TEMP-v3` Mala atribución `10 %` c/ corref. (`C_T2`, `C_T3`)** | `unknown FAR <= 2,5 %`; `delayed >= 90 %`; `compare >= 90 %` | **`unknown FAR <= 5,0 %`** (`C_T2`, `p_holm < 0,05` frente a `19,79 %`); **`delayed >= 85,0 %`** y **`compare >= 85,0 %`** (`C_T3`, `p_holm < 0,05`) | `unknown FAR > 5,0 %` o `delayed/compare < 85,0 %` por ambigüedad pronominal |
| **`G-TEMP-v3` `stable` (`t >= 20, 50`) y simétricas** | `>= 99,5 %`; falsa abstención `<= 0,5 %` | **`>= 98,0 %`** exactitud; falsa abstención **`<= 1,0 %`** | `< 98,0 %` o falsa abstención `> 1,0 %` |
| **Secundario `k = 2` (`rho = 0` / `rho = 0,5`)** | `two_hop >= 96 %` (`rho=0`), `>= 91 %` (`rho=0,5`) | Curva de sensibilidad documentada (`98,01 %` techo teórico `rho=0` al `10 %` vs caída monótona con `rho=0,5`) | Correlación alta anula ganancia de `k = 2` (refuerza necesidad de `k = 1`) |
| **`G-EXTRACT-v3` (`Qwen3-1.7B` + `entity_linker`, `C_T4`)** | F1 tripletas `>= 90 %`; enlace `>= 94 %`; `two_hop` selectivo `>= 93 %`; `extract_fail_rate <= 2 %` | F1 tripletas **`>= 85,0 %`**; `entity_linker` **`>= 90,0 %`**; `two_hop` extremo a extremo selectivo **`>= 90,0 %`** (`raw >= 80,0 %` limpio) y **`FAR <= 5,0 %`** al `10 %` (`C_T4`, `p_holm < 0,05`); VRAM **`<= 7,5 GiB`** | F1 `< 85,0 %`, enlace `< 90,0 %` o `extract_fail_rate` alto degradando `two_hop < 80,0 %` |
| **`G-OAKS-DIAG` (`2×2` + parche `"same"`)** | Exploratorio `comparison_fact` `6/32 -> 26/32`; `A2 - A1 >= +15 pp` en split disjunto | Desglose transparente `A1–A4` bajo Trampa A; **`A2` supera a `A1` en `>= +10,0 pp`** sin regexes de plantilla; `lag_zero` en cuarentena | `A2 - A1 < +10,0 pp` por errores de extracción en prosa narrativa de OAKS-B |
| **`G-EXT-v3` Global vs RAG Plano (`C_E1`, `M = 3`)** | `>= +8,0 pp` sobre `BM25+MPNet RAG` (`CI_low > 0`) | **`>= +5,0 pp` global** sobre RAG plano (`CI_low > 0`, `p_holm < 0,05`); VRAM `<= 7,5 GiB` | `< +5,0 pp` global (indica cuello de botella sub-2B en extracción abierta) |
| **`G-EXT-v3` Conflictos / Temporal (`C_E2`, `M = 3`)** | `>= +15,0 pp` en conflictos/actualizaciones/razonamiento temporal | **`>= +10,0 pp`** en estratos actualizados, conflictivos o temporales (`CI_low > 0`, `p_holm < 0,05`) | `< +10,0 pp` (RAG plano empata en actualizaciones abiertas) |
| **`G-EXT-v3` Abstención externa (`C_E3`, `M = 3`)** | `FAR <= 2,5 %` con `<= 1,0 pp` pérdida en respondibles | **`Abstention FAR <= 5,0 %`** (o estrictamente `<` RAG plano con `<= 2,0 pp` pérdida en respondibles, `p_holm < 0,05`) | `FAR > 5,0 %` o pérdida `> 2,0 pp` en respondibles frente a RAG plano |

---

## 3. Qué testear (`tests/test_phase3_temporal.py` y matriz de controles)

### 3.1 Especificación de la batería unitaria `tests/test_phase3_temporal.py`

La aprobación al `100 %` de estos tests en CPU (`0,00 GPU-hr`) es bloqueante dentro de `G-ENG-v3` antes de cualquier ejecución GPU:

1. **`test_k1_primary_invariance`:** Verifica que el evaluador de `G-TEMP-v3` calcula sus métricas confirmatorias exclusivamente sobre episodios `k = 1` y rechaza cualquier intento de sustituir o promediar `k = 1` con las corridas secundarias `k = 2`.
2. **`test_adaptive_support_margin_non_inverted`:** Verifica sobre valores sintéticos crecientes y decrecientes de `N_eff` (`2..128`) y ruido que `AdaptiveSupport.margin` con $\kappa = 1,0$ **disminuye** al aumentar las omisiones o el riesgo de retractación (`s_2` / `N_eff`), reproduciendo el fallo histórico (`size=2 -> 0,8408` > `size=7 -> 0,5014`) como contraejemplo bloqueado.
3. **`test_no_oracle_aliases_or_template_regex_leak`:** Comprueba estáticamente (mediante inspección AST / firmas) que `natural_extractor.py`, `entity_linker.py` y `TemporalSearch` v3 no reciben el diccionario `aliases` de `world(i)` ni invocan patrones `re.fullmatch` específicos de `stream_v2` o de `oaks_phase2.py:43-82`.
4. **`test_long_horizon_stable_t20_t50`:** Evalúa hechos `stable` insertados en `t = 1` tras `19` (`t = 20`) y `49` (`t = 50`) turnos distractores no relacionados, exigiendo cero decaimiento por edad (`Delta v >= 3` eliminada) y retención `100 %` en escenario limpio (`>= 98 %` con ruido).
5. **`test_symmetric_relation_bidirectional`:** Inserta relaciones simétricas (sin reflexividad espuria) y verifica que la consulta funciona en ambos sentidos sin ser filtrada por ningún atajo `subject == value`.
6. **`test_coref_misbinding_no_lexical_shortcut`:** Asegura sobre el estrato de mala atribución con correferencia consistente de `stream_v3` que **`assert not any(claim.subject in claim.text for claim in coref_misbound_claims)`**, garantizando que la defensa por `s_ground` + `tau_overwrite` no depende de nombres explícitos en `claim.text`.
7. **`test_oaks_phase2_same_patch_and_immutability`:** Confirma que `pcl/oaks_phase2.py` con `--phase3-same` emite `"same"` en empates (corrigiendo la línea `82`), mientras el archivo histórico `results/phase2/oaks.json` permanece intacto y verificado por SHA-256.
8. **`test_frozen_three_scalars_sha256_contract`:** Valida que el archivo de configuración de puerta contiene exactamente `<= 3` escalares calibrables (`tau_overwrite`, `tau_pmi`, `alpha_target`, con `kappa == 1.0` constante) y coincide bit a bit con su huella `protocol_sha256` antes de evaluar los `N = 256` mundos de prueba.
9. **`test_calibration_parity_n128_and_aci_update`:** Comprueba que el conjunto `Cal*` posee exactamente `N = 128` mundos disjuntos (`seed + 1000`), contiene todas las condiciones (`replace`, `retracted`, `unknown`, `stable`, `two_hop`, `symmetric`) y que `gate.observe()` mantiene `alpha in [0.005, 0.25]` actualizándose ante errores reales.
10. **`test_stream_v3_gap_separation`:** Verifica la distinción formal entre borrado puro (`stream_v2`) y turno observado no analizado (`unparsed_turn_gap` en `stream_v3`) más `validate_panel()` y empaquetado `pre_run_source.zip`.

### 3.2 Controles negativos y ablaciones obligatorias

- **Controles externos (`G-EXT-v3`):** (1) Evidencia Vacía, (2) RAG Plano `BM25 + all-mpnet-base-v2` sin `BeliefStore`, (3) Solo Recencia, (4) Historial Barajado, (5) Techo Oráculo en `Qwen3-1.7B`, más registro `extract_fail_rate`.
- **Controles internos (`G-TEMP-v3`, `G-EXTRACT-v3`, `G-OAKS-DIAG`):** Comparación directa frente a `BeliefStore` + `SupportGate` de Fase 2 en `stream_v2`; curva secundaria `k = 2` (`rho = 0` y `rho = 0,5`); comparación de `Qwen3-0.6B` frente a `Qwen3-1.7B` como lector en `A1–A2` de OAKS-B; y auditoría explícita de ausencia de memoria latente (Trampa A).

---

## 4. Qué hacer según los resultados obtenidos

Cada resultado activa una única transición pre-registrada **sin ajuste retrospectivo de umbrales**:

| Condición / Resultado observado | Rama / Decisión vinculante | Acción inmediata y conclusión científica permitida |
|---|---|---|
| **`G-TEMP-v3` ∧ `G-EXTRACT-v3` ∧ `G-EXT-v3` APRUEBAN** | **`Branch 3A` (Confirmación Externa Total)** | Consolida la eficacia del **Plano de Control Bitemporal No Latente** (`BeliefStore` + `AdaptiveSupport` corregido + `Qwen3-1.7B` extractor natural + `entity_linker`, `<= 7,5 GiB` VRAM) superando a RAG plano en `>= +5/+10 pp` con `FAR <= 5,0 %`. Se integra en la rama de cartera **`Branch A`** o **`Branch B`** (según resultado de `Q-CAM v2` en Etapa 3.2/3.3B). |
| **`G-TEMP-v3` ∧ `G-EXTRACT-v3` APRUEBAN, pero `G-EXT-v3` falla `+5/+10 pp` o `FAR <= 5,0 %`** | **`Branch 3B` (Límite Externo Sub-2B)** | Comparar inmediatamente con el **Techo Oráculo (`C5`)**: aísla cuantitativamente si la pérdida proviene del recuerdo de extracción en `Qwen3-1.7B`, de correferencia implícita o de síntesis del lector. Alimenta **`Branch C`** de la cartera global sin ajustes post-hoc. |
| **`G-TEMP-v3` FALLA bajo `k = 1` (omisión `stream_v3` o correferencia `misbinding`)** | **`Branch 3C` (Techo Interno `k = 1` / Bloqueo)** | **Prohibido rescatar con `k = 2`.** Aborta `G-EXTRACT-v3` (si procede) y **bloquea al `100 %` la descarga externa (`0,00 GPU-hr` en `Stage 3.3A`)**. Publica cotas inferiores formales sobre revisión de creencias de testigo único sin diccionario `aliases` ni regexes (`Branch D`). |
| **`G-TEMP-v3` APRUEBA, pero `G-EXTRACT-v3` FALLA (`F1 < 85 %`, `link < 90 %` o `two_hop < 80 %`)** | **`Branch 3C` (Cuello de Botella del Extractor)** | **Bloquea la descarga externa de `Stage 3.3A` (`0,00 GPU-hr`).** Descompone la falla entre `extract_fail_rate` del generador JSON `1.7B` y tasa de enlace de `entity_linker`, fijando el umbral empírico donde un extractor sub-2B impide sostener memoria bitemporal (`Branch D`). |
| **Sonda de `10` historiales `LongMemEval-S` proyecta `> 4,50 GPU-hr`** | **Pivote Limpio Automático a `MAB FactConsolidation`** | **Prohibido añadir filtrado de saliencia dependiente de la consulta.** Se difiere `LongMemEval-S` automáticamente (`0,00 GPU-hr` adicionales) y `MemoryAgentBench FactConsolidation` permanece como único benchmark externo confirmatorio de `G-EXT-v3`. |
| **`G-OAKS-DIAG` (`2×2`) falla `A2 - A1 >= +10,0 pp` en split disjunto** | **Diagnóstico Negativo OAKS-B (No Bloqueante)** | **No detiene `Stage 3.3A`.** Se reportan `A1–A4` íntegramente bajo Trampa A (junto al panel `128-Q` en cuarentena con `"same"`), documentando que la prosa narrativa y el retardo `1–11` de OAKS-B limitan incluso a un extractor general sin regexes ad hoc. |
| **Proyección de tiempo en cualquier etapa `> 125 %` de su tope en semilla 1 / `10 %`** | **Aborto Presupuestario Automático (`FM-3.9`)** | Detener ejecución inmediatamente, conservar artefactos en `exploratory/` y preservar el techo global de cartera `<= 16,00 GPU-hr`. |

### Diagrama de flujo decisional (Q1, Q5 y Q7)

```mermaid
flowchart TD
    S30["Etapa 3.0A y 3.0B: G-ENG-v3 + E-P3-1 (0,00-0,85 GPU-hr)"] --> GT{"G-TEMP-v3 k=1 en stream_v2/v3 (<= 0,30 GPU-hr)"}
    GT -- "Falla k=1 (prohibido rescate k=2)" --> B3C["Branch 3C: Bloqueo externo 0,00 hr y cota inferior formal"]
    GT -- "Aprueba k=1" --> GE{"G-EXTRACT-v3 1.7B + entity_linker (<= 1,50 GPU-hr)"}
    GT -- "Paralelo diagnostico" --> GO["G-OAKS-DIAG: 2x2 Trap-A + parche same (<= 0,50 GPU-hr, no bloqueante)"]
    GE -- "Falla F1<85% o link<90%" --> B3C
    GE -- "Aprueba todo" --> ACQ["Unica descarga SHA-256 + HF_HUB_OFFLINE=1"]
    ACQ --> MAB["Primario: MemoryAgentBench FactConsolidation (<= 4,00 GPU-hr)"]
    ACQ --> SONDA{"Sonda 10 hist. LongMemEval-S ciego <= 4,50 GPU-hr?"}
    SONDA -- "Si (<= 4,50 GPU-hr)" --> LME["Evaluacion condicional LongMemEval-S N=100-128"]
    SONDA -- "No (> 4,50 GPU-hr)" --> MABONLY["Diferir LongMemEval-S; solo MAB FactConsolidation"]
    MAB --> GEXT{"G-EXT-v3 vs RAG Plano (+5/+10 pp, FAR<=5%, M=3)"}
    LME --> GEXT
    MABONLY --> GEXT
    GEXT -- "Aprueba C_E1..C_E3" --> B3A["Branch 3A: Confirmacion Externa Total (Plano Control No Latente)"]
    GEXT -- "Falla C_E1..C_E3" --> B3B["Branch 3B: Atribucion con Techo Oraculo (limite sub-2B)"]
    B3A --> AUD["Etapa 3.4: verify_phase3.py + lock_phase3.py (SHA256SUMS)"]
    B3B --> AUD
    B3C --> AUD
```
