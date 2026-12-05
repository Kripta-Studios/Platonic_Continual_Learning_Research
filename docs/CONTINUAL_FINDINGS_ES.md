# Qué conserva la memoria tras 10.000 modificaciones

Partimos de 1.000 hechos y ejecutamos diez episodios con un total de 7.500 inserciones, 2.000 sustituciones y 500 retiradas. Al final de cada episodio hicimos 64 preguntas sobre el estado disponible en ese momento. Los pesos de Qwen3-0.6B y de los lectores permanecieron congelados. El cambio de codificador, en las condiciones que lo incluyen, se aplicó a las escrituras posteriores al registro 6.000.

## Recuperación a partir de la pregunta

Cada pregunta contiene el identificador de una unidad ficticia. El recuperador aplica filtros temporales, puntúa coincidencias léxicas y acepta entre sus tres primeros candidatos una coincidencia del identificador. Acertó el registro en las 400 consultas con evidencia y dejó vacías las otras 240. La tabla cuenta respuestas generadas por Qwen, puntuadas por igualdad exacta tras eliminar espacios en los extremos. [Preguntas, registros recuperados y predicciones](../results/frozen_stream/)

| Consultas a lo largo de los diez episodios | Texto recuperado | Vector MPNet |
|---|---:|---:|
| Adquisiciones recientes | 80/80 | 39/80 |
| Valor vigente tras una sustitución | 80/80 | 39/80 |
| Valor anterior a una sustitución | 80/80 | 39/80 |
| Valor anterior a una retirada | 80/80 | 40/80 |
| Hechos protegidos que seguían vigentes | 80/80 | 40/80 |
| Sin evidencia, respuesta literal esperada `unknown` | 0/240 | 0/240 |

El lector MPNet acertó 197/200 colores y 0/200 claves. La aplicación puede devolver una abstención cuando el recuperador no acepta ningún registro. Esa regla, junto con la vía de texto, resuelve los 640 casos del panel. Si se pide a Qwen que genere la abstención a partir de evidencia vacía, el resultado medido baja a 400/640. La prueba cubre consultas de un salto, con el identificador exacto visible y los tiempos de consulta suministrados al índice. [Implementación y resultados por episodio](FROZEN_STREAM.md)

## Qué cambia al variar la forma de escribir

Manteniendo el JEPA publicado, una selección en 300 correspondencias eligió escribir el valor primero. En sujetos reservados, la corrección con 300 anclas permitió al mismo lector recuperar 96/128 colores frente a 47/128 con la redacción canónica. Con diez anclas los aciertos fueron 3 y 6 respectivamente. Los dos formatos dieron 0/128 claves completas. En el flujo largo, la redacción seleccionada con el mapa de diez anclas también dio 0/80 respuestas correctas sobre registros posteriores al cambio de codificador. [Selección de redacción](VIEW_SEARCH.md) · [Auditoría](FOLLOWUP_REVIEW.md)

## Alcance del experimento

Al entrenar cuatro codificadores desde la misma inicialización, la validación seleccionó la vista que nombra cada posición. En cinco mundos reservados, con diez anclas y un banco de 96 descripciones por mundo, Qwen acertó 8/240 claves a partir de la descripción recuperada, frente a 9/240 con la paráfrasis natural. Con 300 anclas llegó a 28/240 frente a 24/240. En la lectura directa, todos los brazos obtuvieron 0/240. Para el mismo sujeto con `0739` y `0793`, el lector directo dio `12345678` en ambos casos. En cambio, la lectura de texto con diez anclas sí mejoró para colores: 50/240 frente a 37/240, diferencia de 5,42 puntos e intervalo pareado del 95 % de 0,83 a 10,42. Los cinco mundos comparten los pesos entrenados. [Comparación completa](TRAINED_VIEW_SEARCH.md)

El artículo distingue la selección de vistas de entrenamiento, el ajuste del mapa y las dos vías de lectura. Adaptamos esa distinción a dos representaciones textuales de un hecho con verdad ejecutable. En la prueba de correspondencias, el vector de entrada ya representa el hecho observado y el banco de descripciones contiene su descripción correcta. En la prueba temporal, el sistema comienza con la pregunta, y el índice debe localizar el hecho vigente o histórico. El primer diseño mide correspondencia entre representaciones. El segundo mide acceso a hechos en memoria. [Platonic Reasoning, secciones 3 y 4](https://arxiv.org/pdf/2611.41696v1) · [Reproducción](REPRODUCE_TRAINED_STREAM.md)

Al repetir las 10.000 modificaciones con el nuevo codificador seleccionado, conservamos los vectores MPNet previos al cambio y escribimos 5.000 vectores nuevos. Las 640 listas de registros recuperados coincidieron con las de la ejecución anterior. En hechos de color escritos después del cambio, el mismo lector acertó 0/40 sin mapa, 5/40 con diez anclas y 11/40 con 300. El control que siguió escribiendo con MPNet obtuvo 39/40. Para claves posteriores al cambio, los tres resultados fueron 0/40, incluidos los 39 casos cuyo valor tampoco aparecía en selección o calibración. El ajuste recuperó parte de la capacidad de leer colores con este lector. [Predicciones y resultados por episodio](../results/trained_replay/)
