# Trabajo Práctico Final — Procesamiento del Lenguaje Natural

## Asistente virtual con arquitectura RAG híbrida y agente autónomo ReAct para **TUIA Hogar**

| Campo | Detalle |
| --- | --- |
| **Materia** | Procesamiento del Lenguaje Natural (TUIA) |
| **Alumno** | Nicolás Calabozo |
| **Docentes** | Juan Pablo Manson, Alan Geary, Nicolás Di Marco |
| **Fecha de entrega** | 18 de diciembre de 2026 |

---

## Índice

1. Introducción
2. Diseño de las bases de datos y mapeo de fuentes
3. Justificación de decisiones de modelos y estrategias
4. Resultados de ejecución: Ejercicio 1 (RAG)
5. Resultados de ejecución: Ejercicio 2 (Agente Autónomo ReAct)
6. Problemas encontrados y soluciones aplicadas
7. Mejoras posibles
8. Conclusiones
9. Bibliografía y declaración sobre uso de herramientas de IA

---

## 1. Introducción

El presente informe documenta el diseño, la implementación y la evaluación de un asistente virtual especializado en **TUIA Hogar**, una cadena de electrodomésticos con 14 sucursales en Argentina. El proyecto aborda un problema habitual en entornos comerciales: responder en lenguaje natural consultas muy diversas que combinan documentación técnica, opiniones subjetivas de compradores, registros transaccionales exactos y vínculos de compatibilidad entre repuestos y sucursales. Como condición obligatoria de la cátedra, todo el sistema —clasificación de intención, generación dinámica de consultas, síntesis de respuestas y razonamiento agéntico— se ejecuta de forma completamente local dentro de Google Colab, sin depender de APIs externas ni claves de servicio, y descarga automáticamente el conjunto de fuentes desde Google Drive para garantizar reproducibilidad en cualquier sesión.

El trabajo se organiza en dos etapas complementarias. En el **Ejercicio 1** construí un sistema de generación aumentada por recuperación (*Retrieval-Augmented Generation*, RAG) apoyado en tres bases de datos especializadas (**LanceDB**, **Pandas** y **RedisGraph**), un clasificador de intención comparado empíricamente entre dos enfoques, un pipeline de recuperación híbrida con reordenamiento cruzado y un módulo conversacional con memoria entre turnos, soporte de idioma y abstención ante falta de evidencia. En el **Ejercicio 2** transformé esa base en un agente autónomo bajo el paradigma **ReAct** (*Reason + Act*) utilizando **LangChain**, encapsulando las fuentes en cuatro herramientas independientes e incorporando **SQLite** local y `matplotlib` para resolver cruces complejos y visualizaciones estadísticas. En la versión final del cuaderno incluí tanto las **cinco pruebas obligatorias** como **cinco pruebas propias complementarias**, analizando fielmente todas las ejecuciones registradas junto con sus aciertos, hallazgos y limitaciones.

---

## 2. Diseño de las bases de datos y mapeo de fuentes

A partir del análisis del dataset de **TUIA Hogar** —compuesto por seis archivos CSV, un archivo JSON de preguntas frecuentes, 50 manuales técnicos en Markdown y 5.000 reseñas en texto plano—, organicé el conocimiento en tres repositorios locales con estructuras y responsabilidades diferenciadas, evitando volcar grandes volúmenes de texto o tablas completas al contexto del modelo de lenguaje.

### 2.1 Base de datos vectorial

La base de datos vectorial se implementó con **LanceDB**, un motor embebido y persistente en disco que no requiere servidor externo y permite aplicar pre-filtrado por metadatos antes de calcular la similitud entre vectores. En ella almacené todo el contenido textual no estructurado susceptible de consulta semántica: los procedimientos de uso, limpieza, mantenimiento, solución de fallas y garantía de los manuales técnicos; las preguntas y respuestas frecuentes oficiales; y las opiniones en texto libre dejadas por los compradores. Cada fragmento se guarda junto con su vector de 768 dimensiones y campos filtrables como tipo de fuente, identificador y nombre del producto, marca, categoría, subcategoría, sección, puntaje, provincia y fecha. Esta organización resulta adecuada porque las preguntas de los usuarios suelen formularse con sinónimos o expresiones coloquiales, donde una coincidencia exacta de palabras fallaría, mientras que el filtrado previo por producto o tipo de fuente impide mezclar instrucciones o reseñas de modelos diferentes.

### 2.2 Base de datos tabular

Para la información cuantitativa y estructurada utilicé **Pandas** en el Ejercicio 1 y repliqué esas mismas tablas en una base **SQLite** local en el Ejercicio 2. Este repositorio reúne el catálogo maestro de productos, el inventario y precio por sucursal, la nómina de vendedores, el historial de ventas entre 2024 y 2026, los tickets de soporte técnico y las devoluciones. Durante la carga normalicé columnas booleanas, derivé campos de año y mes para simplificar filtros temporales, construí el nombre completo del vendedor y renombré la categoría interna de los tickets para evitar colisiones al cruzarla con la categoría macro del producto (*Cocina*, *Cuidado personal* u *Hogar*). Además, generé una tabla derivada de resumen cuantitativo de reseñas (`resenas_resumen`, con 283 productos) que condensa cantidad de opiniones, puntaje promedio y conteo de reseñas positivas y negativas. Al elegir un motor tabular en lugar de embeddings para estos datos, garantizo exactitud aritmética en filtros numéricos, cruces relacionales, agrupaciones y porcentajes. En lugar de pasar las filas completas al modelo de lenguaje, solo se le expone un esquema resumido con nombres de columnas, tipos de datos, rangos mínimos/máximos y valores únicos cuando la cardinalidad es reducida, y el modelo devuelve únicamente los filtros o sentencias SQL necesarios.

### 2.3 Base de datos de grafos

Para modelar relaciones de muchos a muchos y consultas de compatibilidad técnica implementé una base de grafos local con **RedisGraph**, ejecutada directamente en el entorno de Colab mediante un servidor Redis Stack en segundo plano (`127.0.0.1:6379`) consultable con **OpenCypher**. Las relaciones entre productos y repuestos compartidos no existen en los archivos CSV, sino exclusivamente en las secciones *Componentes Principales* y *Compatibilidad y Relaciones* de los manuales Markdown; por ello extraje esos vínculos de manera automatizada y los integré con los atributos del catálogo y el stock por sucursal del inventario. El grafo resultante quedó conformado por **441 nodos** —300 productos, 109 repuestos, 15 marcas, 14 sucursales y 3 categorías— conectados mediante **4.919 relaciones**: 4.088 de disponibilidad en sucursal (`DISPONIBLE_EN`, con stock y precio), 300 de pertenencia a categoría, 300 de marca, 139 de uso de repuesto (`USA_REPUESTO`) y 92 vínculos bidireccionales de repuesto compartido entre modelos (`COMPARTE_REPUESTO`). Esta topología permite resolver recorridos multi-salto —como identificar qué otro aparato usa una pieza rota y en qué sucursales hay stock— con mucha mayor naturalidad que una cadena de uniones tabulares.

### 2.4 Tabla de asignación de archivos del dataset

La siguiente tabla indica en qué repositorio se aloja cada archivo de `fuentes_de_informacion/` y en qué ejercicio se emplea, verificando la cobertura completa del dataset:

| Archivo / Carpeta | Volumen | Base de datos de destino | Ejercicio y uso |
| --- | --- | --- | --- |
| `productos.csv` | 300 filas | Tabular (`Pandas`/`SQLite`), Grafos (`RedisGraph`) y metadatos de Vectorial | **Ej. 1 y 2:** catálogo, precios, garantías, enriquecimiento de chunks y nodos de producto, marca y categoría. |
| `ventas_historicas.csv` | 10.000 filas | Tabular (`Pandas`/`SQLite`) | **Ej. 1 y 2:** facturación, volumen vendido, rankings de vendedores y cruce de devoluciones. |
| `vendedores.csv` | 100 filas | Tabular (`Pandas`/`SQLite`) | **Ej. 1 y 2:** datos de vendedores, sucursal y cálculo de devoluciones proporcionales. |
| `inventario_sucursales.csv` | 4.088 filas | Tabular (`Pandas`/`SQLite`) y Grafos (`RedisGraph`) | **Ej. 1 y 2:** precios y stock por sucursal en tablas y aristas de disponibilidad en el grafo. |
| `tickets_soporte.csv` | 2.000 filas | Tabular (`Pandas`/`SQLite`) | **Ej. 1 y 2:** problemas más reportados, tiempos de resolución y validez de garantía. |
| `devoluciones.csv` | 800 filas | Tabular (`Pandas`/`SQLite`) | **Ej. 1 y 2:** motivos frecuentes, evolución mensual 2026 y tasas de devolución. |
| `faqs.json` | 2.980 registros | Vectorial (`LanceDB` + `BM25`) | **Ej. 1 y 2:** preguntas frecuentes oficiales sobre uso y garantía. |
| `manuales_productos/` | 50 manuales `.md` | Vectorial (`LanceDB` + `BM25`) y Grafos (`RedisGraph`) | **Ej. 1 y 2:** procedimientos y fallas en LanceDB; compatibilidad de repuestos en RedisGraph. |
| `resenas_usuarios/` | 5.000 reseñas `.txt` | Vectorial (`LanceDB` + `BM25`) y tabla derivada `resenas_resumen` (283 filas) | **Ej. 1 y 2:** opiniones en texto libre en LanceDB; promedios y conteos en Pandas/SQLite. |

---

## 3. Justificación de decisiones de modelos y estrategias

La selección de cada componente respondió al equilibrio entre calidad en idioma español, fidelidad en tareas estructuradas y viabilidad dentro del presupuesto de memoria de una GPU Tesla T4 gratuita en Google Colab.

### 3.1 Modelo de lenguaje local (LLM)

Ante la prohibición de APIs externas y los errores de memoria (*CUDA out of memory*) sufridos inicialmente con un modelo más grande, seleccioné **`Qwen/Qwen2.5-3B-Instruct`** como único modelo generador transversal para clasificación *Few-Shot*, traducción a filtros JSON/SQL/OpenCypher, síntesis RAG y razonamiento ReAct. Con sus aproximadamente 3 mil millones de parámetros ofrece un sólido seguimiento de instrucciones en español, pero su peso original se reduce drásticamente al cargarlo mediante **cuantización de 4 bits `NF4`** con doble cuantización y cómputo en `float16` (`bitsandbytes`). De ese modo ocupa únicamente **`1,91 GB` de VRAM** en la Tesla T4, dejando margen amplio para el codificador de embeddings, el reranker y las trazas iterativas del agente. Además, contemplé un respaldo automático a `Qwen/Qwen2.5-1.5B-Instruct` si el entorno dispusiera de menos de 7 GB de VRAM o solo CPU, y configuré la decodificación determinística (sin muestreo aleatorio) para mejorar la reproducibilidad en la generación de consultas estructuradas. Aunque un modelo de 3B cuantizado presenta limitaciones frente a modelos de 7B o superiores en aritmética o lectura de tablas anchas, representa el compromiso más estable y ejecutable en Colab gratuito.

### 3.2 Modelo de embeddings

Para vectorizar documentos y consultas elegí **`intfloat/multilingual-e5-base`**, un *bi-encoder* multilingüe que produce vectores normalizados de **768 dimensiones** y ofrece excelente rendimiento semántico en español. Esta familia requiere prefijar explícitamente cada texto como consulta o documento, diferenciación que respeté en todo el pipeline para aprovechar su entrenamiento contrastivo asimétrico. Frente a variantes *small* (menos expresivas en consultas con términos implícitos) y *large* (significativamente más lentas y pesadas en VRAM), la versión *base* entrega un equilibrio sólido entre precisión semántica, velocidad de indexación y consumo de memoria. Al normalizar los vectores a longitud unitaria, la búsqueda coseno en LanceDB resulta precisa y directa.

### 3.3 Estrategia de división de texto (Text Splitter)

Dado que el corpus mezcla manuales extensos con estructura jerárquica y unidades breves como FAQs y reseñas, un corte mecánico por cantidad de caracteres habría partido procedimientos a la mitad o separado el diagnóstico de la solución. Por ello adopté una división en dos etapas. Primero segmenté los 50 manuales según sus encabezados Markdown (`#`, `##` y `###`) conservando los títulos, de modo que cada procedimiento, componente o falla permaneciera agrupado bajo su sección correspondiente. Luego apliqué un divisor recursivo con tamaño máximo de **900 caracteres** y solapamiento de **150 caracteres**, respetando saltos de párrafo, líneas y finales de oración; ese tamaño alberga con holgura un procedimiento técnico completo sin diluir el tema del embedding ni desbordar el límite de 512 tokens del modelo de reordenamiento. Además, antepuse a cada fragmento una cabecera breve con el tipo de fuente, el nombre e identificador del producto, la marca, la categoría y la sección (o puntaje y provincia en reseñas). En total se indexaron **9.002 fragmentos** en LanceDB.

### 3.4 Búsqueda híbrida y modelo de re-ranking

Una búsqueda exclusivamente vectorial puede pasar por alto coincidencias literales de códigos de producto o repuesto, mientras que una búsqueda exclusivamente léxica pierde paráfrasis y sinónimos. Para combinar ambas fortalezas implementé un pipeline híbrido que consulta en paralelo a **LanceDB** (hasta 25 candidatos semánticos) y a un índice **`BM25Okapi`** en español (hasta 25 candidatos léxicos, filtrando *stopwords* y preservando códigos alfanuméricos con guion), previo filtrado automático cuando la pregunta nombra un modelo específico o alude claramente a manuales o reseñas. Ambas listas se fusionan con **Reciprocal Rank Fusion (RRF)** usando constante $k = 60$, técnica robusta que combina posiciones de ranking sin requerir calibrar escalas incompatibles. Finalmente, los mejores candidatos fusionados (al menos 20) se reordenan con el *cross-encoder* multilingüe **`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`**, que evalúa conjuntamente cada par consulta–fragmento para capturar matices semánticos finos que el *bi-encoder* no distingue por separado. Los puntajes se normalizan a probabilidades en $(0, 1)$ mediante la función sigmoide antes de devolver los 5 fragmentos finales.

### 3.5 Clasificador de intención avanzado

Para decidir dinámicamente a qué base de datos enrutar cada consulta en el Ejercicio 1 comparé dos enfoques sobre conjuntos balanceados e independientes: **180 consultas sintéticas de entrenamiento** (60 por clase) generadas a partir de plantillas con entidades reales del catálogo, y un conjunto *hold-out* de **60 consultas no vistas** (20 por clase), cuya redacción variada y coloquial fue asistida mediante herramientas de IA para evitar fugas léxicas respecto del entrenamiento.

El primer enfoque entrena una **Regresión Logística con validación cruzada** (`scikit-learn`, 5 pliegues) sobre los embeddings de `multilingual-e5-base`, combinando rapidez extrema con buena generalización semántica. El segundo emplea **`Qwen/Qwen2.5-3B-Instruct` con *Few-Shot Prompting***, describiendo los límites de cada fuente y brindando 9 ejemplos ilustrativos (3 por clase). Los resultados evaluados sobre las 60 consultas independientes fueron los siguientes:

| Enfoque | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1 `vectorial` | F1 `tabular` | F1 `grafos` | Latencia (ms/query) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Entrenado (`E5` + Regresión Logística) | 0,9833 | 0,9841 | 0,9833 | 0,9833 | 1,0000 | 0,9744 | 0,9756 | **15,3** |
| LLM *Few-Shot* (`Qwen2.5-3B-Instruct`) | **1,0000** | **1,0000** | **1,0000** | **1,0000** | **1,0000** | **1,0000** | **1,0000** | 497,1 |

![Matrices de confusión comparativas de ambos clasificadores de intención](imagenes_informe/fig01_comparativa_clasificadores.png)

Ambos modelos rindieron muy bien, pero sus perfiles difieren claramente. El clasificador entrenado solo confundió **una consulta tabular como grafos** —error comprensible en preguntas que mencionan stock, sucursal y modelo simultáneamente— y respondió en apenas `15,3 ms` por consulta. El clasificador basado en LLM acertó las 60 pruebas (`100%`), aunque con una latencia aproximadamente 32 veces mayor (`497,1 ms`). Opté por priorizar el **clasificador con LLM *Few-Shot*** por su mayor precisión en consultas compuestas o ambiguas, manteniendo las probabilidades del modelo supervisado como referencia de confianza. Cabe aclarar que, al tratarse de un conjunto de 60 ejemplos, una sola predicción altera 1,67 puntos porcentuales de exactitud, por lo que ese resultado perfecto no garantiza ausencia total de errores ante tráfico real más ruidoso; en un entorno productivo de alta concurrencia convendría usar el modelo supervisado como filtro rápido y delegar al LLM solo los casos de baja confianza.

---

## 4. Resultados de ejecución: Ejercicio 1 (RAG)

En el Ejercicio 1 integré los tres repositorios, el clasificador de intención y la recuperación híbrida dentro de un bucle conversacional que mantiene una memoria de los últimos **5 turnos**, reformula preguntas ambiguas reemplazando pronombres por el producto discutido previamente, detecta el idioma del usuario para responder en la misma lengua y evita inventar respuestas cuando no existe evidencia relevante (sugiriendo reformular la consulta). El flujo general se resume en el siguiente diagrama:

```mermaid
flowchart TD
    U["Consulta del usuario"] --> P["Preparación (idioma, memoria, necesidad de búsqueda)"]
    M["Memoria (últimos 5 turnos)"] --> P
    P -- "Saludo / despedida" --> CH["Respuesta breve directa"]
    P -- "Requiere datos" --> C["Clasificador de intención"]
    C -- "vectorial" --> V["LanceDB + BM25 -> RRF -> CrossEncoder"]
    C -- "tabular" --> T["LLM -> filtros JSON -> Pandas multi-tabla"]
    C -- "grafos" --> G["LLM -> OpenCypher -> RedisGraph"]
    V --> E{"¿Evidencia suficiente?"}
    T --> E
    G --> E
    E -- "No" --> ND["Aviso sin datos + sugerencia de reformular"]
    E -- "Sí" --> LLM["Qwen2.5-3B-Instruct (respuesta en el mismo idioma)"]
    LLM --> R["Respuesta al usuario"]
    CH --> R
    ND --> R
    R --> M
```

Previo a probar la generación completa, validé cada repositorio por separado con resultados consistentes: en `LanceDB` se recuperaron con similitudes entre `0,91` y `0,95` manuales, reseñas y FAQs del producto exacto; en `Pandas` los cuatro cruces multi-tabla (licuadoras en Rosario Centro, problemas de Cocina, vendedor líder de Córdoba Centro en 2026 —`Facundo Morales`, `USD 9.981,66`— y motivo más frecuente en Cocina —*Producto defectuoso*, 96 casos—) devolvieron JSON válidos y cifras exactas; y en `RedisGraph` las cuatro consultas OpenCypher sobre repuestos compartidos y stock de la marca *Andina* funcionaron al primer intento sin errores sintácticos.

### 4.1 Checkpoint de recuperación obligatorio (sin generación)

Antes de acoplar el LLM generador, ejecuté el pipeline completo de forma aislada sobre los cinco prompts obligatorios de la consigna 1.7:

| # | Consulta del checkpoint | Fuente elegida | Consulta / filtro aplicado | Resultados principales post Re-Rank |
| --- | --- | --- | --- | --- |
| 1 | ¿Cómo limpio el canasto de la Freidora de aire Andina Nova 410? | `vectorial` (LLM) | `id_producto = 'P0195'` en `manual` y `faq` | 5 pasajes exactos encabezados por FAQ de limpieza (`1,0000`), limpieza profunda del canasto (`1,0000`) y mantenimiento semanal (`1,0000`). |
| 2 | ¿Qué licuadoras de menos de USD 100 tienen stock en la sucursal Rosario Centro? | `tabular` (LLM) | `productos` ⋈ `inventario_sucursales`, `precio_sucursal < 100`, `stock_sucursal > 0` | 3 registros: `Orbita Vita 930` (`USD 38,82`, stock `41`), `Andina Air 720` (`USD 66,69`, stock `48`) y `Andina Prime 930` (`USD 71,10`, stock `20`). |
| 3 | ¿Qué opinan los usuarios de la Licuadora Andina Eco 570? | `vectorial` (LLM) | `id_producto = 'P0281'` en `resena` | 5 reseñas del modelo (`2/5` y `3/5`) con puntajes de re-ranking entre `0,9861` y `0,9908`, centradas en textura y lavado de la jarra. |
| 4 | Se me rompió la jarra de la Licuadora Orbita Vita 930: ¿qué otros productos usan el mismo repuesto y en qué sucursales hay stock? | `grafos` (LLM) | OpenCypher recorriendo `:USA_REPUESTO` y `:DISPONIBLE_EN` para `jarra` | 13 sucursales con `Procesadora Orbita Vita 830` (`REP-L051-JAR`), desde `Santa Fe Capital` (`57`, `USD 128,84`) hasta `La Plata` (`1`, `USD 126,41`). |
| 5 | ¿Cuáles son los 3 problemas más reportados en los tickets de la categoría Cocina y qué porcentaje estaba en garantía? | `tabular` (LLM) | `tickets_soporte` ⋈ `productos`, `categoria == 'Cocina'`, top 3 | `Olor a quemado` (`140`, `90,71%`), `No calienta` (`81`, `88,89%`) y `Panel no responde` (`76`, `96,05%`). |

En el Checkpoint 1 se aprecia claramente el aporte del reordenamiento: aunque la sección de *Mantenimiento diario* exhibía mayor similitud coseno (`0,9199`) y mayor puntaje BM25 (`24,04`), el *cross-encoder* promovió al primer plano la FAQ específica de limpieza y el procedimiento paso a paso de limpieza profunda del canasto (`0,9165` coseno pero `1,0000` tras re-rank).

### 4.2 Respuestas generadas del checkpoint

Al activar la generación con `Qwen2.5-3B-Instruct` sobre los mismos cinco prompts, la calidad de recuperación se mantuvo íntegra, pero emergieron defectos menores propios de un modelo de 3B. En el primer caso (limpieza del canasto) y en el tercero (opiniones de la *Licuadora Andina Eco 570*), el módulo preparador clasificó erróneamente el idioma como `"otros"`, lo que en el primero introdujo palabras sueltas de influencia portuguesa (*"ou"*, *"um"*, *"procurando"*) aunque los ocho pasos fueron correctos. En el segundo prompt (licuadoras en Rosario Centro), el asistente reprodujo con exactitud los dos primeros modelos (`P0224` y `P0153`) pero **omitió el tercero** (`P0023`) y redactó erróneamente *"de la marca 'Licuadora'"*. En el cuarto prompt (jarra compatible), listó fielmente las primeras nueve sucursales con sus precios y stock, cortándose al llegar al límite de 500 tokens justo en el décimo ítem. Por último, en el quinto prompt (problemas en Cocina), la respuesta reprodujo con precisión exacta las cantidades y porcentajes en garantía.

### 4.3 Pruebas propias conversacionales (Ejercicio 1.9)

Adicionalmente ejecuté cinco pruebas propias para evaluar memoria multi-turno, cambio de idioma, falta de evidencia y consultas de soporte y ventas:

| Prueba propia | Comportamiento observado | Evaluación |
| --- | --- | --- |
| 1. Conversación de 3 turnos (`Hola` → descalcificación de *Pava eléctrica Kuina Urban 970* → *"¿Y qué precio y stock tiene ese mismo modelo en Córdoba Centro?"*) | El saludo no consultó bases; el turno 2 recuperó el manual vectorial; el turno 3 resolvió *"ese mismo modelo"* usando la memoria y pasó a Pandas. | **Correcto:** informó `10` unidades a `USD 44,09` en Córdoba Centro. |
| 2. Consulta en inglés sobre fuga de agua y garantía de *Cafetera Kuina Urban 170* | Detectó `inglés`, tradujo al español para buscar en las fuentes y redactó toda la respuesta en inglés. | **Correcto:** 5 pasos de reparación y garantía oficial de 12 meses fieles al manual. |
| 3. Producto inexistente (*Smart TV OLED 8K de 85 pulgadas*) | Consultó la tabla sin hallar filas y activó el aviso de ausencia de datos sin alucinar stock ni precio. | **Parcial:** etiquetó idioma como `"otros"` y sugirió buscar televisores de 75 pulgadas en vez de aclarar el rubro de electrodomésticos menores. |
| 4. Tickets de la línea *Lumen Smart* y días promedio de resolución | Enrutó bien a Pandas, pero el filtro no recuperó registros y pidió reformular la pregunta. | **Falso negativo:** abstención honesta sin inventar datos, aunque no logró filtrar una línea comercial dentro del nombre del producto. |
| 5. Vendedor con mayores ventas 2026 en Córdoba Centro | Identificó al vendedor correcto (`Facundo Morales`), pero informó **`USD 135.675`** frente a **`USD 9.981,66`** de la prueba unitaria. | **Fallo grave de agregación:** discrepancia de ~13,6× causada por una unión automática redundante con `inventario_sucursales`, corregida luego en el código. |

---

## 5. Resultados de ejecución: Ejercicio 2 (Agente Autónomo ReAct)

Para el segundo ejercicio evolucioné el RAG hacia un agente autónomo **ReAct** construido con **LangChain**, manteniendo localmente `Qwen/Qwen2.5-3B-Instruct` en 4 bits. En lugar de enrutar cada pregunta a una única fuente fija, el agente razona paso a paso (`Thought`), elige una herramienta (`Action` y `Action Input` en español natural), analiza el resultado real (`Observation`) y decide si necesita otra consulta antes de emitir `Final Answer`. Dado que los modelos pequeños suelen alucinar observaciones o desviarse del formato estricto de LangChain, integré un adaptador local que detiene la generación apenas aparece la etiqueta `Observation:`, limpia comillas o enlaces Markdown inventados y redirige una vez hacia la herramienta gráfica cuando el usuario pide una visualización y el modelo intenta omitirla (devolviendo un aviso explícito de error si aun así no se logra graficar, evitando respuestas inventadas).

Las cuatro fuentes quedaron encapsuladas como herramientas independientes (`@tool`): **`doc_search`** realiza búsqueda híbrida y re-ranking sobre manuales, FAQs y reseñas, adjuntando de manera determinista el dato oficial de catálogo (meses de garantía y precio) cuando se pregunta por la garantía de un modelo puntual; **`table_search`** traduce consultas a **SQLite** local —donde repliqué las siete tablas con índices y normalización de texto sin tildes— con respaldo automático en **Pandas**; **`graph_search`** consulta **RedisGraph** mediante OpenCypher separando subpreguntas ajenas al grafo y devolviendo explícitamente los nombres exactos de los modelos compatibles encontrados; y **`analytics_tool`** ejecuta una consulta SQL validada (con el mismo respaldo automático en **Pandas** si SQLite falla o no devuelve filas) y genera gráficos reales con `matplotlib` (línea, barras verticales u horizontales, barras apiladas o torta), guardándolos en disco y devolviendo la tabla numérica exacta para fundamentar la respuesta final. El prompt del sistema establece la fecha actual de referencia en **diciembre de 2026** (por ejemplo, entre marzo de 2025 y diciembre de 2026 transcurren 21 meses), detalla cuándo elegir cada herramienta, prohíbe escribir SQL o Cypher en `Action Input` y fija un límite de 8 iteraciones. Además, la salida de cada ejecución se formatea automáticamente a un ancho máximo de 88 caracteres (eliminando códigos de color ANSI y dividiendo tablas anchas en sub-tablas) para facilitar su lectura y captura sin desplazamiento horizontal.

```mermaid
flowchart TD
    Q["Consulta compleja del usuario"] --> AG["Agente ReAct (Qwen2.5-3B-Instruct 4-bit)"]
    AG --> TH["Thought: planificar siguiente paso"]
    TH --> DEC{"¿Datos suficientes?"}
    DEC -- "Sí (y gráfico listo si aplica)" --> FIN["Final Answer"]
    DEC -- "No" --> ACT["Action + Action Input"]
    ACT -- "doc_search" --> T1["LanceDB + BM25 + ReRank"]
    ACT -- "table_search" --> T2["SQLite local (respaldo Pandas)"]
    ACT -- "graph_search" --> T3["RedisGraph (OpenCypher)"]
    ACT -- "analytics_tool" --> T4["SQLite validado + matplotlib"]
    T1 --> OBS["Observation real"]
    T2 --> OBS
    T3 --> OBS
    T4 --> OBS
    OBS --> TH
```

A continuación presento el análisis de las **5 pruebas obligatorias** y las **5 pruebas propias** ejecutadas en el cuaderno.

### 5.1 Prueba 1 — Comparación de las dos aspiradoras robot más vendidas

Ante *"Comparame las dos aspiradoras robot más vendidas en precio, opiniones de los usuarios y tasa de devolución"*, el agente planificó correctamente consultar `table_search`. Sin embargo, al no lograr un SQL válido, la herramienta cayó al respaldo de Pandas, donde el modelo cruzó `resenas_resumen` con `productos` y `ventas_historicas` y sumó conteos de reseñas después del cruce. El resultado devolvió `P0178` (`337` ventas, promedio `3,56`, **`13.440`** positivas y **`1.792`** negativas) y `P0133` (`98` ventas, promedio `3,65`, **`1.675`** positivas y **`201`** negativas), cifras claramente infladas por un producto cartesiano. Además, el agente repitió la misma llamada, no consultó `doc_search` para traer opiniones textuales, omitió tanto el precio como la tasa real de devolución y terminó confundiendo reseñas negativas con devoluciones en su respuesta final. Esta prueba evidencia que las preguntas con cuatro métricas heterogéneas superan la planificación autónoma en un solo paso de un modelo de 3B.

### 5.2 Prueba 2 — Fuga de agua y garantía de la *Cafetera Kuina Urban 170*

Ante *"Mi Cafetera Kuina Urban 170 pierde agua. ¿Qué puedo hacer? Y si no se arregla, ¿me cubre la garantía si la compré en marzo de 2025?"*, el agente invocó `doc_search` y recuperó la sección exacta *Fuga de líquido* del manual (`P0108`, puntaje `1,000`) junto con el dato de catálogo oficial (`Garantía oficial: 12 meses | Precio: USD 196.16`). La respuesta final enumeró fielmente las cuatro causas posibles y los cinco pasos de solución, incluyendo la advertencia de suspender el uso si la pérdida proviene de la base eléctrica. Respecto de la garantía, indicó correctamente que la cobertura rigió entre marzo de 2025 y marzo de 2026, aunque no cerró de manera explícita el veredicto respecto de diciembre de 2026 (**21 meses transcurridos**, es decir, garantía **vencida**).

### 5.3 Prueba 3 — Repuesto compartido de *Batidora de mano Orbita Vita 610*

Esta prueba exhibió con claridad la ventaja de ReAct sobre el RAG lineal. El agente llamó primero a `graph_search`, generando un OpenCypher válido que identificó dos modelos que comparten `Cuchillas` (`REP-L051-CUC`): **`Licuadora Orbita Vita 930`** (`P0224`) y **`Procesadora Orbita Vita 830`** (`P0226`). Guiado por esa observación, encadenó una segunda acción con `table_search` en SQLite para consultar sus métricas de reseñas: `P0226` presentó promedio **`4,00`** con **`1` reseña**, mientras que `P0224` obtuvo **`3,85`** con **`123` reseñas**. Todas las cifras de la respuesta final fueron exactas, pero la recomendación expuso una debilidad de criterio estadístico: eligió `P0226` únicamente por su promedio nominal superior sin advertir que una sola reseña carece de representatividad frente a 123 opiniones, ni leer los comentarios textuales mediante `doc_search`.

### 5.4 Prueba 4 — Evolución mensual de devoluciones por motivo en 2026

Ante *"Graficá la evolución mensual de las devoluciones por motivo durante 2026"*, el agente llamó inicialmente a `table_search` (que recuperó 58 filas válidas en SQLite e incluyó el aviso obligatorio de que no grafica) y luego corrigió correctamente invocando `analytics_tool`. Esta herramienta generó el gráfico multi-línea de enero a octubre de 2026 y devolvió la tabla resumen exacta (232 devoluciones acumuladas):

![Evolución mensual de las devoluciones por motivo en 2026](imagenes_informe/fig02_agente_prueba4_evolucion_devoluciones_2026.png)

| Mes | Cambio de opinión | Error en el pedido | Falla en garantía | Llegó dañado | No cumple expectativas | Producto defectuoso | TOTAL |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2026-01 | 7 | 2 | 4 | 1 | 11 | 4 | 29 |
| 2026-02 | 3 | 3 | 4 | 2 | 2 | 6 | 20 |
| 2026-03 | 2 | 0 | 2 | 5 | 7 | 12 | 28 |
| 2026-04 | 2 | 2 | 1 | 2 | 0 | 8 | 15 |
| 2026-05 | 6 | 2 | 2 | 3 | 6 | 5 | 24 |
| 2026-06 | 2 | 4 | 1 | 1 | 3 | 3 | 14 |
| 2026-07 | 2 | 1 | 6 | 2 | 4 | 3 | 18 |
| 2026-08 | 1 | 2 | 3 | 2 | 5 | 5 | 18 |
| 2026-09 | 5 | 4 | 5 | 1 | 5 | 7 | 27 |
| 2026-10 | 6 | 5 | 9 | 2 | 6 | 11 | 39 |
| **Acumulado** | **36** | **25** | **37** | **21** | **49** | **64** | **232** |

Aunque tanto el gráfico como la consulta SQL son exactos, la respuesta redactada por el LLM cometió una **alucinación de lectura tabular**: tomó la columna `TOTAL` como si fuera la cifra individual de ciertos motivos. Así, atribuyó 39 devoluciones de octubre a *"No cumple expectativas"* (su valor real fue 6), asignó 27 devoluciones de septiembre tanto a *"Producto defectuoso"* (7) como a *"Falla en garantía"* (5) y omitió que el motivo más frecuente acumulado fue *"Producto defectuoso"* (64 casos) y no *"No cumple expectativas"* (49).

### 5.5 Prueba 5 — Top 10 vendedores con más devoluciones proporcionales

En la consulta *"¿Qué vendedores tienen más devoluciones en proporción a sus ventas? Mostrá los 10 primeros en un gráfico"*, el agente invocó **`analytics_tool` directamente en el primer paso**. Tras reemplazar el patrón previo de subconsultas anidadas por un `JOIN` directo (`vendedores` ⋈ `ventas_historicas` con `LEFT JOIN devoluciones`), SQLite devolvió con exactitud los diez vendedores y sus proporciones:

![Vendedores con más devoluciones en proporción a sus ventas](imagenes_informe/fig03_agente_prueba5_top10_vendedores_devoluciones.png)

| # | Vendedor | Ventas | Devoluciones | % Devoluciones |
| :---: | --- | :---: | :---: | :---: |
| 1 | Gabriela Fernández | 145 | 33 | 22,76% |
| 2 | Marina Silva | 164 | 36 | 21,95% |
| 3 | Lucía Torres | 30 | 5 | 16,67% |
| 4 | Santiago Pereyra | 18 | 3 | 16,67% |
| 5 | Carolina Medina | 59 | 9 | 15,25% |
| 6 | Nicolás Suárez | 109 | 15 | 13,76% |
| 7 | Lucía Castro | 77 | 10 | 12,99% |
| 8 | Joaquín Ríos | 79 | 10 | 12,66% |
| 9 | Tomás Rodríguez | 224 | 28 | 12,50% |
| 10 | Valentina Sosa | 72 | 9 | 12,50% |

Los valores de la respuesta final coincidieron con la tabla, invirtiendo únicamente el orden del empate en `16,67%` entre `Santiago Pereyra` y `Lucía Torres`. Tras corregir la detección del tipo de gráfico y re-ejecutar el cuaderno, la visualización quedó generada correctamente como **barras horizontales** en orden descendente con etiquetas porcentuales exactas y ejes bien orientados (`% Devoluciones` y `Nombre del Vendedor`).

### 5.6 Pruebas propias del agente

Para completar la evaluación del Ejercicio 2 diseñé y ejecuté **cinco pruebas propias** orientadas a cubrir combinaciones distintas de herramientas, los formatos visuales restantes (torta y barras verticales) y la abstención ante consultas fuera de catálogo:

| Prueba propia | Herramienta(s) invocada(s) | Resultado observado | Evaluación |
| --- | --- | --- | --- |
| 1. Limpieza del canasto de *Freidora de aire Andina Nova 410*, precio, garantía y tickets de soporte | `doc_search` (omitió `table_search`) | Recuperó FAQ y manuales (`P0195`, 12 meses, `USD 151,56`), pero dijo erróneamente no sumergir la *canasta* (es la *base eléctrica*), omitió el precio y pidió al usuario consultar `table_search` para los tickets. | **Parcial:** buena recuperación técnica, pero planificación incompleta en un solo paso. |
| 2. Jarra compatible de *Licuadora Orbita Vita 930*, sucursal con más stock y puntaje promedio de reseñas | `doc_search` (omitió `graph_search` y `table_search`) | Al detectar la palabra *"reseñas"*, filtró solo opiniones de `P0224` (`4, 4, 3, 3, 5`). Inventó `R00377` como modelo compatible, informó no tener stock y promedió mal (`3,4/5` en lugar de `3,8/5`). | **Fallo de enrutamiento y aritmética:** no usó el grafo ni la tabla de resumen. |
| 3. Gráfico de torta con la distribución total de devoluciones por motivo | `analytics_tool` (SQLite) | Generó SQL directo sobre `devoluciones` y el gráfico de torta sobre 800 casos con todas las cantidades y porcentajes exactos en la respuesta final. | **Correcto:** visualización y cifras exactas. |
| 4. Gráfico de barras con la facturación total en dólares durante 2026 por sucursal (mayor a menor) | `table_search` → `analytics_tool` (respaldo Pandas) | SQLite insistió en unir `ventas_historicas` con `inventario_sucursales`; el respaldo automático en Pandas recuperó las 14 sucursales exactas y generó el gráfico de barras ordenado. | **Correcto (con respaldo):** cifras y gráfico fieles de `USD 72.970,2` a `USD 29.503,9`. |
| 5. Stock, precio y garantía de *notebooks gamer de 16 GB* en Rosario Centro | `graph_search` → `table_search` (respaldo Pandas) | Consultó categoría `Computación` en RedisGraph (0 filas) y `Notebook gamer` en Pandas (0 filas), negándose a inventar stock, precio o garantía. | **Correcto:** abstención controlada ante ausencia de datos. |

En las dos pruebas gráficas propias, `analytics_tool` produjo visualizaciones claras y consistentes con las tablas recuperadas. En la **Prueba propia 3** el gráfico de torta resume las 800 devoluciones históricas: *Producto defectuoso* lidera con `223` casos (`27,9%`), seguido por *No cumple expectativas* (`180`; `22,5%`), *Falla en garantía* (`122`; `15,2%`), *Cambio de opinión* (`107`; `13,4%`), *Llegó dañado* (`87`; `10,9%`) y *Error en el pedido* (`81`; `10,1%`), cifras que el modelo reprodujo íntegramente sin alucinaciones.

![Distribución total de devoluciones por motivo](imagenes_informe/fig04_agente_propia3_distribucion_devoluciones.png)

En la **Prueba propia 4**, el gráfico de barras verticales ordena la facturación de 2026 de las 14 sucursales desde `Tucumán Centro` (`USD 72.970,2`), `Mar del Plata` (`USD 65.480,7`), `Paraná` (`USD 65.472,0`) y `Santa Fe Capital` (`USD 63.573,3`) hasta `La Plata` (`USD 35.878,3`), `CABA Caballito` (`USD 34.011,6`) y `Córdoba Cerro` (`USD 29.503,9`). Esta ejecución confirmó en la práctica el valor del respaldo automático en Pandas dentro de `analytics_tool` frente a errores persistentes del generador SQL en un modelo de 3B.

![Facturación total en dólares por sucursal en 2026](imagenes_informe/fig05_agente_propia4_facturacion_2026_sucursal.png)

Por contraste, las Pruebas propias 1 y 2 pusieron de relieve un límite recurrente de **ReAct con un modelo compacto**: cuando una pregunta combina tres o cuatro subobjetivos heterogéneos y nombra *"reseñas"* o un manual, el modelo tiende a elegir una sola herramienta, detenerse antes de completar las consultas pendientes y hasta promediar manualmente puntajes con errores (`3,4` en lugar de `3,8`). La Prueba propia 5, en cambio, confirmó que el encadenamiento grafo → tabla sí funciona para abstenerse con transparencia cuando el producto no pertenece al catálogo.

---

## 6. Problemas encontrados y soluciones aplicadas

A lo largo del desarrollo surgieron varios inconvenientes técnicos propios de ejecutar modelos locales y bases de grafos en Google Colab. En primer lugar, los errores de memoria *CUDA out of memory* en las etapas tabulares y del checkpoint obligaron a migrar hacia `Qwen2.5-3B-Instruct` cuantizado en 4 bits, activar la asignación flexible de memoria CUDA y liberar caché explícitamente tras cada etapa, reduciendo la ocupación inicial a `1,91 GB`. En segundo lugar, para evitar depender de descargas manuales efímeras desde Google Drive, implementé la descarga automática del `.zip` con un respaldo HTTP directo y reutilización de archivos ya extraídos.

En la fase del agente aparecieron cuatro fallos especialmente instructivos. El primero ocurrió en la Prueba 5 original, donde el modelo generaba subconsultas anidadas defectuosas (columnas ambiguas y referencia a `id_vendedor` dentro de `devoluciones`) y, al agotarse los reintentos sin gráfico, terminaba inventando nombres ficticios (*"[Vendedor1, ..., Vendedor10]"*). Lo resolví simplificando el esquema de referencia hacia un `JOIN` directo con conteos distintos, agregando validación automática contra claves de unión incompatibles y uniones cartesianas entre ventas e inventario, e incorporando un bloqueo que impide emitir una respuesta simulando un gráfico que no se generó. El segundo fue el inflado silencioso de facturación detectado en la prueba propia 5 del Ejercicio 1 (`USD 135.675` frente a `USD 9.981,66`), originado porque la unión automática con `inventario_sucursales` en Pandas se disparaba aunque `ventas_historicas` ya tuviera la columna `sucursal`; corregí esa condición para que solo agregue el cruce si la columna falta en la tabla base. El tercero fue el trazado erróneo de la Prueba 5 como línea porque la verificación por subcadena `"evoluci"` coincidía dentro de `"devoluciones"`; sustituí esas comparaciones por expresiones regulares con límites de palabra y, al re-ejecutar en Colab, el gráfico quedó correctamente renderizado como barras horizontales. Finalmente, en la Prueba propia 4 el generador SQL insistía en unir `ventas_historicas` con `inventario_sucursales` aun en los reintentos (copiando el SQL roto previo); eliminé la inclusión del SQL defectuoso en el mensaje de corrección, normalicé funciones de fecha de MySQL/`strftime` y añadí un respaldo automático en Pandas dentro de `analytics_tool`, gracias al cual el gráfico de barras de las 14 sucursales se generó con exactitud. De forma complementaria, incorporé un formateador de salida a 88 columnas (sin códigos ANSI y dividiendo tablas muy anchas) para permitir capturas limpias sin desplazamiento horizontal.

---

## 7. Mejoras posibles

Las pruebas demuestran que la infraestructura de recuperación funciona con gran fiabilidad, pero que el cuello de botella principal reside en la capacidad de síntesis, lectura tabular y planificación del modelo de 3B cuantizado. En consecuencia, una primera mejora de alto impacto consistiría en escalar hacia un modelo instructivo más potente (como `Qwen2.5-7B-Instruct` o `14B`) en un entorno con mayor VRAM y aprovechar soporte nativo de *tool calling* y salida JSON garantizada por gramática, eliminando la fragilidad del parseo textual ReAct, la repetición de pasos en la Prueba 1 y las interferencias léxicas entre idiomas.

En segundo lugar, convendría blindar la capa de datos mediante **vistas SQLite pre-validadas de grano único** (por ejemplo, una vista consolidada por producto con ventas, devoluciones y métricas de reseñas, y otra de devoluciones por vendedor), evitando que el LLM deba componer uniones múltiples susceptibles de productos cartesianos o de fallos como el que obligó a recurrir al respaldo de Pandas en la Prueba propia 4. Asimismo, incorporar un **planificador explícito de subconsultas** antes del ciclo ReAct evitaría que preguntas compuestas deriven en una sola herramienta —como ocurrió en la Prueba propia 1 (que omitió contar tickets) y en la Prueba propia 2 (capturada por la palabra *"reseñas"* dentro de la búsqueda documental)—. En el plano cuantitativo y temporal, los cálculos críticos no deberían depender del LLM: resulta preferible computar en Python el estado exacto de vigencia de garantía (*vigente* o *vencida* frente a la fecha actual), los promedios de reseñas (evitando errores aritméticos como `3,4` frente a `3,8` en la Prueba propia 2), un resumen textual pre-calculado con máximos, mínimos y acumulados junto a los gráficos (evitando malas lecturas de columnas como `TOTAL` en la Prueba 4) y un umbral mínimo de muestra al recomendar productos por reseñas (corrigiendo el sesgo de `n=1` en la Prueba 3).

Por último, sustituir la detección de idioma del LLM por una librería liviana dedicada evitaría la etiqueta errónea `"otros"` y el desliz hacia palabras en portugués; ampliar el límite de tokens de salida evitaría truncamientos en listas extensas de sucursales; y expandir el conjunto de evaluación *hold-out* hacia cientos de consultas reales junto con métricas automatizadas de recuperación y fidelidad permitiría medir de manera rigurosa cada iteración futura.

---

## 8. Conclusiones

El trabajo alcanzó los objetivos planteados manteniendo una ejecución 100 % local en Google Colab sin APIs externas. En el **Ejercicio 1**, la especialización entre **LanceDB** (embeddings `multilingual-e5-base`, segmentación jerárquica, búsqueda híbrida con `BM25Okapi` vía RRF y reordenamiento cruzado), **Pandas** (filtros JSON dinámicos multi-tabla) y **RedisGraph** (441 nodos y 4.919 relaciones consultables en OpenCypher) permitió resolver con precisión las cinco consultas del checkpoint y demostrar memoria entre turnos, soporte español/inglés y abstención controlada ante falta de evidencia. La comparativa de clasificadores confirmó un desempeño elevado de ambos enfoques (`F1 Macro` de `0,9833` a `15,3 ms` para el modelo supervisado frente a `1,0000` a `497,1 ms` para el LLM *Few-Shot*), priorizando este último por su versatilidad ante preguntas ambiguas.

En el **Ejercicio 2**, el agente **ReAct** con **LangChain** logró encadenar herramientas sobre distintas bases (como recorrer el grafo de repuestos antes de consultar reseñas en SQLite), abstenerse ante productos inexistentes y generar los cuatro tipos de gráficos estadísticos previstos con `matplotlib` (línea multi-serie, barras horizontales, torta y barras verticales) respetando el límite de memoria de la Tesla T4. Al mismo tiempo, la evaluación transparente de las cinco pruebas obligatorias y las cinco pruebas propias dejó en claro que, al trabajar con un modelo compacto cuantizado en 4 bits, la confiabilidad final depende tanto de la redacción de los *prompts* como de las salvaguardas deterministas de la capa de herramientas (validación de SQL, respaldo en Pandas y cálculo externo de métricas).

---

## 9. Bibliografía y declaración sobre uso de herramientas de IA

### Material teórico de la cátedra

- Cátedra Procesamiento del Lenguaje Natural (TUIA). *Unidad 5 — Almacenamiento y Representación del Conocimiento*. Notion: https://gentle-cress-e61.notion.site/Unidad-5-Almacenamiento-y-Representaci-n-del-Conocimiento-85c48dc1ad0a4c76b176d2a35a505014
- Cátedra Procesamiento del Lenguaje Natural (TUIA). *Unidad 6 — Chatbots y Sistemas de Diálogo*. Notion: https://gentle-cress-e61.notion.site/Unidad-6-Chatbots-y-Sistemas-de-Di-logo-d4afdb67273841c9b36347f35a3f9d48#1b65ffaebfee431e8ccbbfaae3ecb710
- Cátedra Procesamiento del Lenguaje Natural (TUIA). *Unidad 7 — Sistemas Agénticos*. Notion: https://gentle-cress-e61.notion.site/Unidad-7-Sistemas-Ag-nticos-bd94d2497ea246f1b30116c72f4919ee

### Referencias técnicas y publicaciones científicas

- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. SIGIR, pp. 758–759.
- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS, 36.
- Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS, 33.
- Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.
- Wang, L., et al. (2024). *Multilingual E5 Text Embeddings: A Technical Report* (`intfloat/multilingual-e5-base`). arXiv:2402.05672.
- Yao, S., et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR.
- Qwen Team (2024). *Qwen2.5 Technical Report* (`Qwen/Qwen2.5-3B-Instruct`). arXiv:2412.15115.
- Documentación oficial: LanceDB (https://lancedb.github.io/lancedb/), RedisGraph / Redis Stack (https://redis.io/docs/latest/stack/), LangChain (https://python.langchain.com/), Sentence-Transformers (https://www.sbert.net/), bitsandbytes (https://huggingface.co/docs/bitsandbytes/), SQLite (https://www.sqlite.org/docs.html) y scikit-learn (https://scikit-learn.org/).

### Declaración sobre el uso de herramientas de inteligencia artificial

Durante el desarrollo de este trabajo utilicé herramientas de inteligencia artificial para la **corrección gramatical y de redacción** del informe y del cuaderno, así como **asistencia en el código** (implementación, depuración de fallos y generación de las consultas sintéticas independientes usadas para evaluar el clasificador de intención en la sección 3.5). Las decisiones técnicas, las ejecuciones en Google Colab y el análisis de los resultados fueron revisados y validados por mí de manera individual, y el sistema entregado no utiliza APIs externas de LLM en tiempo de ejecución.
