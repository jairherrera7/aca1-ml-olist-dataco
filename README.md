# Proyecto Integrador ACA N° 1 — Aprendizaje Automático & Redes Neuronales (CUN)

**Predicción Anticipada de Riesgo de Incumplimiento Logístico (SLA) Integrando E-Commerce CRM (Olist) y Cadena de Suministro ERP (DataCo)**

* **Institución:** Corporación Unificada Nacional de Educación Superior (CUN) — Especialización en Inteligencia Artificial
* **Asignatura:** Aprendizaje Automático | **Docente:** Ing. Hamilton Rivera Flor
* **Integrantes (Grupo 4):** Jair Herrera · Sandra Mesa · Michael Milques · Juan Vargas · Harold Hernandez

---

## 1. Fuentes Oficiales de Datos (Kaggle)
El proyecto integra exclusivamente las dos fuentes oficiales seleccionadas:
1. **Brazilian E-Commerce Public Dataset by Olist** (9 tablas relacionales: órdenes, ítems, pagos, productos, traducción de categorías, clientes, vendedores, 1M de coordenadas postales y 104.7K reseñas CRM):  
   https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. **DataCo Smart Supply Chain for Big Data Analysis** (operaciones ERP globales + 469.9K logs tokenizados de acceso web):  
   https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis

Consolidación total libre de fuga de información: **159,367 órdenes únicas activas** (`127,493` Entrenamiento / `31,874` Prueba retenida) y **56 características codificadas** (incluyendo distancia geodésica Haversine, velocidad exigida `km/día`, tokenización NLP `TF-IDF + TruncatedSVD` y priors Bayesianos *Out-Of-Fold*).

---

## 2. Resumen Cuantitativo de los 3 Modelos en Conjunto de Prueba (`N = 31,874`)

| Modelo | Paradigma | Test ROC-AUC | Test PR-AUC | F1-Score ($\tau^*$) | Accuracy ($\tau^*$) | Brier Score $\downarrow$ | AUC Olist | AUC DataCo |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Regresión Logística ($C=0.25$)** | Clásico Lineal | `0.8734` | `0.7670` | `0.6740` | `77.92%` | `0.1180` | `0.7434` | `0.7387` |
| **2. LightGBM Gradient Boosting** | Clásico Ensamble | **`0.8910`** | **`0.7949`** | **`0.6919`** | `79.30%` | **`0.1088`** | **`0.7902`** | **`0.7745`** |
| **3. PyTorch `TabularResNetMLP`** | Deep Learning Residual | `0.8868` | `0.7886` | `0.6883` | **`79.43%`** | `0.1103` | `0.7730` | `0.7696` |

---

## 3. Estructura de Entregables en el Repositorio

* `ACA1_Aprendizaje_Automatico_Olist_DataCo.ipynb` — **Entregable 1:** Notebook de Jupyter modular, documentado y **100% ejecutado** con todas las tablas, métricas y gráficos embebidos.
* `app.py` y `requirements.txt` — **Entregable 2:** Aplicación interactiva en **Streamlit** con simulador multimodal en tiempo real (3 modelos simultáneos), análisis prescriptivo *What-If* de días SLA, dashboard de evaluación y calificación por lotes CSV.
* `Poster_ACA1_Aprendizaje_Automatico_Grupo4.pdf` — **Entregable 3:** Póster Infográfico Académico en formato A1 listo para subir a **Cdigital** (configurable desde `poster_links.json` + `scripts/build_poster_pdf.py`).
* `GUION_VIDEO_SUSTENTACION_ACA1.md` — **Entregable 4 (Insumo):** Guion ejecutivo cronometrado minuto a minuto (3 a 5 min) para la grabación y publicación del video en YouTube.
* `src/` (`data_integration.py`, `neural_net.py`) y `models/` — Código fuente modular del pipeline sin fuga y pesos serializados de los 3 modelos entrenados.

---

## 4. Ejecución Rápida en Local

```powershell
# 1. Lanzar la aplicación interactiva en Streamlit
.\.venv\Scripts\streamlit.exe run app.py

# 2. (Opcional) Regenerar el Póster PDF tras actualizar las URLs públicas en poster_links.json
.\.venv\Scripts\python.exe scripts\build_poster_pdf.py
```
