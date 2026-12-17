# Asistente virtual y agente autónomo para **TUIA Hogar**

Trabajo Práctico Final de **Procesamiento del Lenguaje Natural (TUIA)** — 2.º cuatrimestre 2026 (modalidad individual).

- **Alumno:** Nicolás Calabozo
- **Docentes:** Juan Pablo Manson, Alan Geary, Nicolás Di Marco
- **Fecha de entrega:** 18/12/2026

El proyecto implementa en Google Colab —**100 % local y sin APIs externas de LLM**— un asistente virtual para la cadena de electrodomésticos **TUIA Hogar** (14 sucursales en Argentina), dividido en dos etapas:

1. **Ejercicio 1 — Sistema RAG multi-fuente:** arquitectura de recuperación híbrida sobre tres repositorios locales diferenciados (**LanceDB**, **Pandas** y **RedisGraph**), clasificador de intención comparativo, checkpoint de recuperación aislado y bucle conversacional con memoria, detección de idioma y control de evidencia mínima.
2. **Ejercicio 2 — Agente autónomo ReAct:** evolución hacia un agente **LangChain** bajo el paradigma *Reason + Act* con cuatro herramientas (`doc_search`, `table_search`, `graph_search` y `analytics_tool`), respaldado por **SQLite** local y generación de gráficos con `matplotlib`.

---

## Estructura del repositorio

```text
NLP-Trabajo_Final/
├── TP_Final_NLP_2026_TUIA_Hogar.ipynb       # Cuaderno principal (80 celdas) para Google Colab
├── INFORME_TP_Final_NLP_2026_TUIA_Hogar.2.md # Informe técnico del trabajo
├── imagenes_informe/                        # Gráficos extraídos del cuaderno para el informe
│   ├── fig01_comparativa_clasificadores.png
│   ├── fig02_agente_prueba4_evolucion_devoluciones_2026.png
│   ├── fig03_agente_prueba5_top10_vendedores_devoluciones.png
│   ├── fig04_agente_propia3_distribucion_devoluciones.png
│   └── fig05_agente_propia4_facturacion_2026_sucursal.png
├── .gitignore
└── README.md
```

Los datos descargados y los índices locales (`workspace_tuia_hogar/`, `.zip`, `.tar.gz`, `.rdb`, `.sock`) están excluidos en `.gitignore` y se descargan o regeneran automáticamente al ejecutar el cuaderno.

---

## Arquitectura y modelos locales

| Componente | Tecnología / Modelo | Rol en el proyecto |
| --- | --- | --- |
| **LLM local** | `Qwen/Qwen2.5-3B-Instruct` cuantizado en 4 bits (`NF4`) con `bitsandbytes` (`1,91 GB` VRAM en Tesla T4) | Clasificación *Few-Shot*, generación de filtros JSON, consultas SQL/OpenCypher, generación RAG y razonamiento ReAct. Degrada automáticamente a `Qwen/Qwen2.5-1.5B-Instruct` si hay menos de `7,0 GB` de VRAM o en CPU. |
| **Embeddings** | `intfloat/multilingual-e5-base` (`768` dim) | Codificación asimétrica (`"query: "` / `"passage: "`) normalizada para similitud coseno y entrenamiento de `LogisticRegressionCV`. |
| **Base vectorial** | `LanceDB` (`9.002` fragmentos) | Manuales `.md`, `faqs.json` y reseñas `.txt`, divididos con `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` (`chunk_size=900`, `chunk_overlap=150`). |
| **Recuperación híbrida y re-rank** | `BM25Okapi` + RRF (`k=60`) + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Fusión de búsqueda densa y léxica con reordenamiento cruzado (`max_length=512`). |
| **Base tabular** | `Pandas` (Ej. 1) + `SQLite` local `tuia_hogar_tabular.sqlite` (Ej. 2) | Los 6 CSV del catálogo/operación más `resenas_resumen` (`283` productos). Soporta cruces multi-tabla, agregaciones y generación de gráficos. |
| **Base de grafos** | `RedisGraph` (`redis-stack-server-6.2.6-v9` local en `127.0.0.1:6379`) | Grafo `tuia_hogar` con `441` nodos (`:Producto`, `:Repuesto`, `:Marca`, `:Sucursal`, `:Categoria`) y `4.919` relaciones (`:DISPONIBLE_EN`, `:PERTENECE_A`, `:DE_MARCA`, `:USA_REPUESTO`, `:COMPARTE_REPUESTO`). |
| **Agente autónomo** | `LangChain` (`create_react_agent`, `AgentExecutor`) + `matplotlib` | Adaptador `QwenLocalReActLLM` con criterios de parada, normalización sintáctica, 4 herramientas `@tool` (con respaldo automático en `Pandas` para `table_search` y `analytics_tool`) y salida ajustada a `88` columnas para capturas limpias. |

---

## Fuentes de datos

El cuaderno descarga y descomprime automáticamente `fuentes_de_informacion.zip` (`4,03 MB`) desde [Google Drive](https://drive.google.com/drive/folders/1soFfsJcYbv3AWSKoesOJuEFBFGr6NiZy?usp=sharing), con respaldo HTTP directo ante eventuales límites de cuota de `gdown`. Incluye:

- **CSV tabulares (`Pandas` / `SQLite`):** `productos.csv` (300 filas), `ventas_historicas.csv` (10.000), `vendedores.csv` (100), `inventario_sucursales.csv` (4.088), `tickets_soporte.csv` (2.000) y `devoluciones.csv` (800).
- **Documentos (`LanceDB` + `BM25`):** `faqs.json` (2.980 registros), `manuales_productos/` (50 manuales Markdown) y `resenas_usuarios/` (5.000 archivos `.txt`, resumidos también en `resenas_resumen`).
- **Relaciones (`RedisGraph`):** extraídas de las secciones *Componentes Principales* y *Compatibilidad y Relaciones* de `manuales_productos/`, junto con `productos.csv` e `inventario_sucursales.csv`.

---

## Cómo ejecutar en Google Colab

1. Subir o abrir `TP_Final_NLP_2026_TUIA_Hogar.ipynb` en **Google Colab**.
2. Activar un entorno con GPU (**Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4**).
3. Ejecutar las celdas en orden (**Entorno de ejecución → Ejecutar todas**). El notebook:
   - instala las dependencias Python (`gdown`, `lancedb`, `pyarrow`, `sentence-transformers`, `langchain*`, `redis`, `pandas`, `tabulate`, `transformers`, `accelerate`, `bitsandbytes`, `rank-bm25`, `scikit-learn`, `matplotlib`),
   - descarga y descomprime el dataset en `/content/workspace_tuia_hogar/datos/fuentes_de_informacion` (opcionalmente se puede activar `PERSISTIR_EN_GOOGLE_DRIVE = True` en la celda de configuración para conservar datos e índices entre sesiones),
   - descarga los modelos locales y levanta `redis-stack-server` en segundo plano,
   - construye e indexa `LanceDB`, `REPO_TABULAR`, `RedisGraph` y `tuia_hogar_tabular.sqlite`, y ejecuta la evaluación del clasificador, el checkpoint de recuperación, la simulación conversacional, las 5 pruebas obligatorias y las 5 pruebas propias del agente ReAct.

---

## Resultados principales

En la evaluación *hold-out* de **60 consultas no vistas** (`20` por clase: `vectorial`, `tabular`, `grafos`) del Ejercicio 1.5:

| Enfoque | Accuracy | F1-Score (Macro) | Latencia (ms/query) |
| --- | :---: | :---: | :---: |
| Clasificador entrenado (`multilingual-e5-base` + `LogisticRegressionCV`) | `0,9833` | `0,9833` | `15,3` |
| Clasificador LLM *Few-Shot* (`Qwen/Qwen2.5-3B-Instruct`) | `1,0000` | `1,0000` | `497,1` |

En el **Checkpoint de recuperación (1.7)**, las 5 consultas obligatorias enrutaron a la fuente correcta (`rerank_score` entre `0,9861` y `1,0000` en las consultas vectoriales, filtros JSON exactos en Pandas y consulta OpenCypher válida en RedisGraph). En el **Ejercicio 2**, el cuaderno incluye las **5 pruebas obligatorias** (sección 2.4) y **5 pruebas propias** (sección 2.5) ejecutadas completamente en Colab, con los cuatro tipos de gráficos generados correctamente: evolución multi-línea (Prueba 4, `fig02`), barras horizontales (Prueba 5, `fig03`), torta (Prueba propia 3, `fig04`) y barras verticales (Prueba propia 4, `fig05`, resuelta mediante el respaldo automático en Pandas). El análisis detallado de trazas, aciertos, errores detectados y mejoras propuestas se encuentra en [`INFORME_TP_Final_NLP_2026_TUIA_Hogar.2.md`](INFORME_TP_Final_NLP_2026_TUIA_Hogar.2.md).

---

## Bibliografía de la cátedra

- [Unidad 5 — Almacenamiento y Representación del Conocimiento](https://gentle-cress-e61.notion.site/Unidad-5-Almacenamiento-y-Representaci-n-del-Conocimiento-85c48dc1ad0a4c76b176d2a35a505014)
- [Unidad 6 — Chatbots y Sistemas de Diálogo](https://gentle-cress-e61.notion.site/Unidad-6-Chatbots-y-Sistemas-de-Di-logo-d4afdb67273841c9b36347f35a3f9d48#1b65ffaebfee431e8ccbbfaae3ecb710)
- [Unidad 7 — Sistemas Agénticos](https://gentle-cress-e61.notion.site/Unidad-7-Sistemas-Ag-nticos-bd94d2497ea246f1b30116c72f4919ee)

---

## Aclaración sobre uso de herramientas de IA

Utilicé herramientas de inteligencia artificial como apoyo para la corrección gramatical de los textos y como asistencia en el desarrollo y depuración del código (además de la generación del conjunto independiente de consultas sintéticas de evaluación *hold-out* del clasificador de intención en la sección 1.5). La ejecución del asistente y del agente en sí es 100 % local y no utiliza APIs externas.
