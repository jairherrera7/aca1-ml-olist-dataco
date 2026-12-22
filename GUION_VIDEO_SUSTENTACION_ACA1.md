# Guion Ejecutivo de Sustentación en Video (3:00 a 4:45 min) — ACA N° 1

* **Asignatura:** Aprendizaje Automático — Especialización en Inteligencia Artificial (CUN)
* **Docente:** Ing. Hamilton Rivera Flor
* **Grupo 4:** Jair Herrera · Sandra Mesa · Michael Milques · Juan Vargas · Harold Hernandez
* **Peso en Rúbrica:** **15%** (*Claridad conceptual, excelente dominio técnico del proyecto y estricto cumplimiento del tiempo de 3 a 5 minutos; publicado en YouTube*).

---

## Estructura Cronometrada Minuto a Minuto (Duración objetivo: 4 min 15 seg)

### Bloque 1 — Problema Empresarial e Integración Multi-Fuente (0:00 – 0:55)
* **En pantalla:** Póster Infográfico PDF (Secciones 1 y 3) o encabezado de la App en Streamlit.
* **Guion sugerido:**
  > *"Buen día profesor Hamilton, somos el Grupo 4 de la Especialización en Inteligencia Artificial. En este proyecto abordamos uno de los problemas más costosos entre las áreas comercial y logística: el incumplimiento de acuerdos de nivel de servicio o entregas tardías.*
  >
  > *Integramos 11 tablas relacionales provenientes de dos fuentes reales de Kaggle: las 9 tablas de **Brazilian E-Commerce Olist** y las tablas transaccionales ERP y de logs web de **DataCo Smart Supply Chain**, consolidando **159,367 órdenes únicas activas**. Al cruzar las entregas con más de 104 mil reseñas en Olist comprobamos cuantitativamente por qué este problema es crítico: cuando un pedido llega tarde, la calificación promedio del cliente cae de **4.29 a 2.57 sobre 5**, y las quejas logísticas detectadas con NLP suben del **17.3% al 30.6%**."*

---

### Bloque 2 — Preprocesamiento Sin Fuga e Ingeniería de Características (0:55 – 1:45)
* **En pantalla:** Notebook `ACA1_Aprendizaje_Automatico_Olist_DataCo.ipynb` (Secciones 3 y 5).
* **Guion sugerido:**
  > *"Para garantizar rigor metodológico y cero fuga de información, eliminamos todas las variables post-entrega —como los días reales de envío o el estado final— y agregamos DataCo a nivel de orden única. Construimos 30 variables canónicas que tras codificación generan 56 características, destacando la distancia geodésica Haversine calculada sobre más de un millón de coordenadas postales, la velocidad logística exigida en kilómetros por día, la tokenización TF-IDF con SVD sobre 470 mil logs web y tasas históricas suavizadas por Empirical Bayes calculadas estrictamente Out-Of-Fold dentro del 80% de entrenamiento (127,493 órdenes), manteniendo intactas las 31,874 órdenes de prueba."*

---

### Bloque 3 — Comparación Cuantitativa de los 3 Modelos: Clásicos vs. Deep Learning (1:45 – 2:45)
* **En pantalla:** Pestaña 2 de Streamlit (`📊 Evaluación Comparativa & Métricas Rigurosas`) mostrando la tabla de métricas, curvas ROC/PR y convergencia de PyTorch.
* **Guion sugerido:**
  > *"Entrenamos y comparamos tres paradigmas distintos:*
  > 1. *Como baseline clásico lineal, una **Regresión Logística Regularizada** ($C=0.25$), que obtuvo un **ROC-AUC de 0.8734** y F1 de **0.6740**.*
  > 2. *Como modelo clásico avanzado de ensamble, **LightGBM** optimizado por validación cruzada, que alcanzó el mejor poder discriminativo global con **ROC-AUC de 0.8910**, **PR-AUC de 0.7949**, **F1 de 0.6919** y menor Brier Score (**0.1088**).*
  > 3. *Y en Deep Learning, diseñamos en **PyTorch** una **Red Neuronal Profunda Residual (`TabularResNetMLP`)** de 189 mil parámetros con conexiones skip-connection, BatchNorm, activaciones SiLU, AdamW, OneCycleLR y Early Stopping en la época 21, logrando **ROC-AUC de 0.8868** y el **mayor Accuracy global con 79.43%**.*
  >
  > *Además, auditamos ambos dominios por separado y confirmamos que tanto LightGBM como la Red Neuronal superan entre 3 y 4.7 puntos de ROC-AUC al modelo lineal dentro de Olist (0.7902) y dentro de DataCo (0.7745)."*

---

### Bloque 4 — Demostración en Vivo de la Aplicación en Streamlit y Cierre (2:45 – 4:15)
* **En pantalla:** Pestaña 1 (`🎯 Simulador Interactivo en Tiempo Real`) y Pestaña 3 (`Scoring por Lote CSV`) de `app.py`.
* **Acciones en vivo + Guion sugerido:**
  > *"Pasemos a la demostración en vivo de nuestra aplicación en Streamlit:*
  > * *(Clic en el botón de caso real 'DataCo ERP — First Class Crítico Internacional')*: Vemos cómo los tres velocímetros evalúan la orden en tiempo real y coinciden en alerta crítica de retraso (>88%) debido a prometer una entrega express sobre larga distancia.*
  > * *(Mover el slider 'Días SLA Prometidos al Cliente' y señalar la gráfica 'Análisis What-If en Vivo')*: Observemos la curva prescriptiva What-If: el sistema calcula instantáneamente con los 3 modelos cuántos días SLA debemos prometer en checkout para bajar la probabilidad de incumplimiento a zona verde, o activar prioridad logística y comunicación preventiva CRM.*
  > * *(Cambiar brevemente a Pestaña 3)*: Finalmente, la plataforma también permite calificar lotes completos en CSV con los tres modelos y descargar las alertas listas para operación.*
  >
  > *Con esto transformamos más de 159 mil registros multi-fuente en decisiones preventivas accionables. Todos los enlaces al repositorio, aplicación y datos quedan disponibles en nuestro póster infográfico. ¡Muchas gracias!"*

---

## Lista Rápida de Publicación Final (Checklist antes de subir el PDF a Cdigital)
1. **Subir repositorio a GitHub** (incluyendo `ACA1_Aprendizaje_Automatico_Olist_DataCo.ipynb`, `app.py`, `requirements.txt`, `src/`, `models/` y `data/processed/unified_sla_sample.csv`).
2. **Desplegar gratis en Streamlit Community Cloud** (https://share.streamlit.io) conectando el repositorio y seleccionando `app.py`.
3. **Subir el video (3 a 5 min) a YouTube** en visibilidad *Público* o *No listado*.
4. **Actualizar las 3 URLs reales en `poster_links.json`** y regenerar el PDF con un solo comando:
   ```powershell
   .\.venv\Scripts\python.exe scripts\build_poster_pdf.py
   ```
5. **Subir únicamente `Poster_ACA1_Aprendizaje_Automatico_Grupo4.pdf` a Cdigital** (verificando que los 3 enlaces y códigos QR abran correctamente).
