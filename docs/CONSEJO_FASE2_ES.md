# Decisión del consejo de investigación — Fase 2

**Base auditada:** commit `c4da412` (`main`) · **Entorno:** 1x NVIDIA GeForce RTX 5070 Ti Laptop GPU (`12.227 MiB` totales / `9.432 MiB` $\approx 9,21$ GiB libres; [RUNTIME.md](RUNTIME.md)) · **Checkpoints locales verificados:** `Qwen3-0.6B` (1.024d), `Qwen3-1.7B` (2.048d), `all-mpnet-base-v2` (768d), `platonic-captioner-photo/text_jepa` (768d) y `paraphrase-multilingual-MiniLM-L12-v2` (384d).

Este documento resume en español las deliberaciones y votos del Consejo de Fase 2 tras completar la auditoría exhaustiva del repositorio, el código `pcl/`, los 198 artefactos verificados por SHA-256 y el estado del arte 2023–2026. [Consejo previo conservado sin cambios](CONSEJO_INVESTIGACION.md) · [Resultados de Fase 1](RESULTADOS_CONSEJO.md) · [Revisión SOTA 2026 (EN)](SOTA_REVIEW_2026.md) · [Acta completa del Consejo Fase 2 (EN)](PHASE2_RESEARCH_COUNCIL.md)

---

## 1. Qué explica el estado del arte 2025–2026 y qué defectos se confirmaron en el código

El análisis conjunto del repositorio y la literatura reciente converge en un diagnóstico nítido: los fallos observados en Fase 1 combinan **límites fundamentales confirmados por la teoría 2025–2026** con **seis defectos concretos y corregibles del código y del conjunto externo**.

### Límites fundamentales que se cierran definitivamente
- **Límite de capacidad de un único vector global (`One Vector, One Fact`, Kennedy & Kennedy 2026; Weller et al. ICLR 2026):** Un único vector agrupado retiene del orden de 1 hecho linealmente recuperable; los valores exactos de alta entropía (claves de 4 dígitos, fechas, cifras) residen en direcciones de baja varianza ($\Delta\cos \sim 10^{-4}$ en `GLOBAL_INVERSION.md`) que cualquier cambio de plantilla borra (`41/64` $\to$ `4/192` en MPNet y `28/64` $\to$ `1/192` en JEPA). Además, concatenar múltiples bloques de tokens blandos proyectados tropieza con el muro de enrutamiento del lector congelado (explicando el `0/32` de `latent` en `simple_facts` de OAKS-B).
- **Inversión de compresión en frases cortas:** En frases atómicas de 35–41 bytes (~9 tokens), un vector BF16 de 768d ocupa **37–43x más memoria** y 8 tokens blandos ahorran menos del **2 %** de los tokens de entrada, haciendo físicamente imposible mejorar la latencia (`1,078x` amortizada y `1,125x` p95 en OAKS-B).
- **Estructura relacional frente a geometría métrica exacta (`You et al. 2026`; `Balestriero & LeCun 2026`):** El alineamiento platónico entre codificadores preserva vecindarios locales y categorías semánticas (de ahí el `240/240` en colores vía texto recuperado con 300 anclas), no coordenadas exactas de cadenas arbitrarias.

### Seis defectos corregibles verificados en el código y los datos
1. **Diagnóstico de vecindarios sin centrar ni blanquear (`pcl/geometry.py:21`):** En `results/p0/center-rms/summary.json`, el **98,3 %** de la energía cuadrática bruta de `text_jepa` está en el vector medio (`0,3896` frente a `0,0512` centrado), y el **91,67 %** de la varianza centrada cae en PC1 (`rango efectivo = 1,80`). El solapamiento `34,36 %` de 10-NN estaba fuertemente distorsionado por esta anisotropía.
2. **Prioridad identidad entre bases incompatibles (`pcl/alignment.py:31`):** `alignment.fit(..., method="ridge")` fija `weight = I` fuera del subespacio de anclas. Con 10 anclas (`rango = 9`), proyectaba 759 dimensiones de JEPA sin rotar sobre el espacio de MPNet como ruido estructurado.
3. **Bloqueo de dimensión igual (`pcl/alignment.py:20`):** Impedía probar el tercer codificador ya en caché local (`MiniLM-L12-v2`, 384d) para estudiar migración real entre dimensiones (`384d ↔ 768d`).
4. **Límite fijo de 64 tokens (`pcl/models.py:57`):** Bloqueaba cualquier prueba en el régimen de pasajes largos ($L \ge 512\text{–}4.096$ tokens), el único donde la compresión latente puede superar al texto en latencia.
5. **Defectos aguas arriba en `runs/external/oaks-b.json` (verificados directamente):** En los 8 flujos de prueba (`OAKSB04`–`OAKSB11`), `data["facts"]` recoge **688** frases frente a **871** cláusulas de eventos detectables en los fragmentos brutos (`data["chunks"]`), y el rastreador determinista de 1 salto apenas pasa de `2.596/3.767` (`68,91 %`) sobre frases curadas a **`2.606/3.767` (`69,18 %`; `292/446 = 65,47 %` en cambios)** sobre fragmentos brutos debido a un retardo variable de 1–11 fragmentos en `chunk_to_answer`.
6. **Deuda de pruebas unitarias:** 33 de los 43 módulos de `pcl/` y los 4 scripts carecen de pruebas unitarias (incluidos `models.py`, la parte neuronal de `reader.py` y todos los módulos de OAKS e inversión).

---

## 2. Resumen de votos del Consejo de Fase 2

El consejo (4 especialistas + revisor adversarial + presidencia) emitió nueve acuerdos vinculantes evitando explícitamente dos trampas: la **Trampa A (bypass simbólico)** —presentar una base de datos temporal/léxica como «memoria latente»— y la **Trampa B (coste hundido)** —seguir persiguiendo claves de 4 dígitos en un único vector global—.

| ID | Decisión estratégica | Veredicto | Voto | Alcance clave |
|---|---|---|---|---|
| **V1** | Puerta previa de ingeniería y pruebas (Etapa 0): parametrizar límite de 64 tokens en `models.py`, registrar `minilm`, crear `protocol.py`/`stats.py` ($N \ge 256$, $\ge 3$ semillas), añadir pruebas unitarias | **APROBADA** | **4–0** | Bloqueante antes de cualquier ejecución GPU |
| **V2** | Diagnóstico geométrico Fase 0: corregir `pcl/geometry.py`, aplicar blanqueo regularizado con truncamiento de rango en FP64 y ablación BF16 en los 3 codificadores locales | **APROBADA** | **4–0** | 15 min; resuelve el sesgo de anisotropía |
| **V3** | **Línea A (buque insignia):** Migración de índices de recuperación entre codificadores sin reindexar (`MPNet-768 ↔ JEPA-768 ↔ MiniLM-384` + control `PCA-384(MPNet)`), con WIP, PARAM+WIP/HGA, LFM destilado inductivo, `mini-vec2vec` acotado y corrección CSLS | **APROBADA** | **4–0** | Etapa 1 (2–4 h GPU, 100 % offline, `{0,5,10,50,300}` anclas) |
| **V4** | **Línea B:** Recuperación directa del lector congelado tras cambio de codificador con blanqueo inverso + norma L2 (sólo campos semánticos/colores, objetivo `11/40 → ≥28/40` y $N \ge 256$) | **APROBADA** | **4–0** | Acompaña a Línea A; excluida para claves exactas |
| **V5** | Sustrato bitemporal honesto (`stream_v2.py` sin muleta `device-`, `PCL-LongStream`, `belief_store.py` con decaimiento suave reversible TEM/StateMem, RRF de 3 canales, planificador de 4 operadores y abstención ACI + $\Delta_{\text{PMI}}$) | **MODIFICADA** | **4–0** | Clasificado estrictamente como **plano de control y referencia textual** (cortafuegos frente a Trampa A) |
| **V6** | Lector latente multivectorial condicionado por consulta (**Q-CAM**: estados contextuales comprimidos a 128d $\to$ $K=16$ tokens blandos, `Qwen3-0.6B` cribado $\to$ `1.7B` finalista con checkpointing de gradientes y entropía cruzada troceada) | **MODIFICADA** | **4–0** | Doble llave previa: curva hardware `G-HW` (`≤0,55x` oráculo en `≤9,21 GiB`) $\to$ prueba OOD de enlaces `G0`; si falla, pivota a caché KV Pre-RoPE (`CacheBlend`) |
| **V7** | Evaluación externa ampliada: descarga única fijada por SHA-256 de **`LongMemEval-S`** (respaldo: `MemoryAgentBench FactConsolidation`) | **MODIFICADA** | **3–1** | Etapas 0–2 permanecen 100 % offline; descarga sólo tras superar Etapas 1 y 2 |
| **V8** | Lectura directa de claves de 4 dígitos desde un único vector global, inversión cerrada por plantilla, proyector E2 sobre OAKS, afirmaciones de latencia en frases cortas y LeJEPA global para enlaces | **RETIRADA** | **4–0** | Cerrada de forma definitiva como ley de frontera negativa de Fase 1 |
| **V9** | Reentrenamiento JEPA / búsqueda de vistas (Línea C), LoRA en el decodificador y modelos >3B | **APLAZADA** | **4–0** | Línea C sólo se reabre si fallan conjuntamente Puerta 1 y Puerta 3B |

---

## 3. Hoja de ruta secuencial (Etapas 0 a 4)

1. **Etapa 0 (Días 1–2, CPU + 0,2 h GPU, offline):** Reparación de deuda técnica (`models.py`, `protocol.py`, `stats.py`, batería de pruebas) y diagnóstico geométrico de blanqueo regularizado + cuantización BF16 sobre `MPNet`, `JEPA` y `MiniLM`.
2. **Etapa 1 (Días 3–6, 2–4 h GPU, offline):** Experimento insignia de **migración sin reindexación** (Línea A en los 6 pares dirigidos + control `PCA-384(MPNet)`, $N \ge 512$, 3 semillas) y prueba de recuperación directa del lector en colores (Línea B).
3. **Etapa 2 (Días 7–11, 3–5 h GPU, offline):** Construcción del sustrato bitemporal (`stream_v2.py`, `PCL-LongStream` de 512–2.048 tokens y `belief_store.py` suave reversible con inyección de ruido de extracción 0/10/25 %), auditoría limpia de OAKS-B y ejecución de las **dos llaves previas de Q-CAM**: curva hardware de punto de equilibrio (`G-HW`, 60 min sin entrenamiento) y prueba dura de enlaces en sintaxis OOD (`G0`, 1 día).
4. **Etapa 3 (Días 12–18, 8–14 h GPU, 1 descarga fijada por SHA-256):** Si superan `G-HW` y `G0`, entrenamiento completo de `Q-CAM` (`G1`) y prueba opcional anti-trivialidad `Q-CAM+Ptr` (`G2`); si fallan, ejecución inmediata del plan de respaldo **KV-Cache Pre-RoPE (`CacheBlend`, Rama 4B)**. Integración y validación externa completa sobre **`LongMemEval-S`** (incluyendo cambio de codificador en vivo sin reindexar).
5. **Etapa 4 (Días 19–21, 2–3 h GPU, offline):** Auditoría independiente de potencia ($N \ge 256$, $\ge 3$ semillas, intervalos bootstrap pareados al 95 %, huellas SHA-256 del decodificador congelado, verificación `results/SHA256SUMS`) y cierre del manuscrito científico.

El diseño garantiza un resultado científico sólido y publicable en cualquiera de las tres ramas posibles: **Rama A** (éxito conjunto en migración platónica, revisión de creencias y compresión multivectorial), **Rama B** (éxito selectivo en migración platónica y plano de control temporal + frontera exacta de compresión latente/KV) o **Rama C** (frontera negativa rigurosa sobre alineamiento post-hoc y compresión latente en LLMs congelados $\le 1,7\text{B}$ en GPU de 12 GB).
