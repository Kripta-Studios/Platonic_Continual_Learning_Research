# Registro de trabajo de la fase 2

Campaña local del 5 y 6 de diciembre de 2026, a partir del commit `933850f`. Se ejecutaron las ramas previstas por el consejo para comprobar si un lector congelado podía recuperar información después de cambiar de codificador, seguir actualizaciones temporales y responder con una representación más compacta de la evidencia. [Plan del consejo](PHASE2_RESEARCH_COUNCIL.md)

| Trabajo | Implementación y comprobación |
|---|---|
| Codificadores y geometría | Se incorporó MiniLM, se amplió la longitud configurable a 512 tokens y se comprobó el efecto del relleno en los tres codificadores. Se midieron el rango efectivo y los vecinos compartidos después del blanqueo. |
| Migración | Se construyó un índice sintético de 10.000 documentos. Se ensayaron seis direcciones de migración, controles PCA y de regresión, y un método sin anclas. Por separado se evaluó la lectura directa de colores con un proyector y un decodificador congelados. |
| Memoria temporal | Se implementaron un almacén con fechas de observación y vigencia, consultas de dos saltos y abstención. Se probaron omisiones y atribuciones erróneas en 256 mundos. Se reprodujeron los recuentos de OAKS-B y se contrastaron las respuestas con la referencia RAG. |
| Lector y hardware | Se midieron 45 configuraciones en una RTX 5070 Ti Laptop. Una divergencia entre CUDA Graphs y la generación estándar reveló un error en la vida útil del tensor de posiciones. Se corrigió y se repitió la rejilla con una comprobación de paridad de 12 tokens. |
| Q-CAM y caché KV | Se entrenó el adaptador Q-CAM durante 200 actualizaciones por semilla. Tras evaluar su capacidad de asociar cada valor a su sujeto, se ejecutó la alternativa de reutilizar bloques KV. La ejecución interrumpida había dejado un archivo vacío. Se repitieron las 768 comparaciones con guardado cada 32. |
| Auditoría | Se recalcularon métricas a partir de las predicciones por consulta, se comprobaron las huellas del decodificador y se archivó el código utilizado. Pasaron 46 pruebas y se verificaron los 198 artefactos históricos y los 30 de esta fase. |

Las órdenes de reproducción están en el informe de ejecución. El manifiesto registra los artefactos publicados y la auditoría conserva también las huellas de los tres adaptadores de entrenamiento locales. [Reproducción](PHASE2_EXECUTION_ES.md#reproducción-local) · [Manifiesto SHA-256](../results/SHA256SUMS) · [Auditoría](../results/phase2/audit.json)
