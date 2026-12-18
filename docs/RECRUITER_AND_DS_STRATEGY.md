# Estrategia de Alto Impacto para Reclutadores y Científicos de Datos

> **Proyecto:** ML Design Patterns — Production Credit Risk & 3-Way Loan Triage  
> **Autor:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
> **Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) · [GitHub](https://github.com/GuillenConcepcion) · [guillenconcepcion@gmail.com](mailto:guillenconcepcion@gmail.com)

---

## 1. Para Reclutadores y Hiring Managers (Escaneo en 30 Segundos)

### 1.1 Elevator Pitch
> *"Implementé en código productivo **19 Machine Learning Design Patterns** (Lakshmanan, Robinson & Munn, O'Reilly) aplicados a un motor real de riesgo crediticio y aprobación de préstamos. Comparado contra una heurística bancaria tradicional (`\$652.8k` P&L en holdout), el ensamble calibrado (Platt scaling) con **Neutral Class / 3-Way Expected-Value Triage** vence a la heurística en `ROC-AUC` (`0.8214` vs. `0.7993`) y `PR-AUC` (`0.5208` vs. `0.5141`), eleva el beneficio neto del portafolio a **`\$1,002.4k` (+53.5%, +\$349.6k)**, elimina el training-serving skew con pipelines encapsulados, genera XAI local ligada al modelo, audita equidad (**Fairness Lens** — Regla del 80%) y dispara alertas automáticas de reentrenamiento por **PSI Drift** (`PSI = 0.350`), todo servido en FastAPI (`/health`, `/ready`, `lifespan`) + Batch CLI + Containerfile no-root + CI con cobertura `> 90%`."*

### 1.2 Bullets STAR Listos para CV y LinkedIn
- **Impacto Financiero & Problem Framing (`P5, P7, P8, P9, P10, P28`):** Diseñé un motor de *Credit Risk* con Stacking regularizado, calibración Platt en validación y **Triaje en 3 Vías por Valor Esperado (*Approve / Neutral Manual Review / Decline*)** que superó al *Heuristic Benchmark* en `ROC-AUC` (`0.8214`), `PR-AUC` (`0.5208`) y **+53.5% de P&L neto (`+\$349,579` en 720 solicitudes holdout)**, generando **+\$212,793 (+26.9%)** atribuibles exclusivamente al patrón *Neutral Class*.
- **Ingeniería sin Skew y Reproducibilidad (`P1, P3, P21, P22, P23, P27`):** Implementé *Hashed Features* (`crc32`), *Feature Crosses*, *Repeatable Entity Splitting* (cero fuga por cliente), *Bridged Schema* (compatibilidad v1→v2 para registros sin *Open Banking*) y `run_manifest.json` con checksums **SHA-256**.
- **Serving Resiliente & Responsible AI (`P16, P17, P18, P20, P29, P30`):** Desplegué microservicio **FastAPI + Pydantic V2** (`lifespan`, `/ready` con SHA-256, `/v1/score` y `/v1/score-batch` con *Keyed Predictions* y XAI local $\Delta\text{PD}$ ligada al modelo), CLI offline `score-batch`, **Containerfile no-root**, auditoría **Fairness Lens** y monitor **PSI/KS** de *Continued Model Evaluation*.

### 1.3 Guion de Publicación Técnica para LinkedIn

> **Gancho:**  
> Entrenar un modelo con `ROC-AUC = 0.82` en un notebook es solo el 20% del trabajo. El 80% real está en los **patrones de diseño ML** que evitan que el modelo falle en producción. 👇
>
> **Cuerpo:**  
> Acabo de construir un proyecto práctico end-to-end implementando **19 Machine Learning Design Patterns** (Lakshmanan, Robinson & Munn) sobre un caso real de **Riesgo Crediticio y Triaje de Préstamos**:
> - 🧩 **Data & Reproducibilidad:** `Hashed Features` (cold-start safe), `Feature Crosses`, `Transform` (cero training-serving skew), `Repeatable Splitting` por hash de cliente y `Bridged Schema` (v1→v2).
> - 📈 **Modelado & Negocio:** `Heuristic Benchmark` (`\$653k` P&L) → `Rebalanced Stacking Ensemble` (`\$790k`, `+21.0%`) → `Reframing + Neutral Class 3-Way Triage` (`\$1,002k`, **`+53.5%` P&L**).
> - 🛡️ **Responsible AI & MLOps:** `Explainable Predictions` (XAI local $\Delta\text{PD}$ real del modelo), `Fairness Lens` (Regla del 80%), `Continued Model Evaluation` (PSI `0.350` disparando reentrenamiento), `Stateless + Keyed FastAPI`, CLI `score-batch`, `Containerfile` no-root y `run_manifest.json` SHA-256.
>
> #MLOps #MachineLearning #DesignPatterns #DataScience #CreditRisk #ResponsibleAI #FastAPI #Python

---

## 2. Para Científicos de Datos y Staff ML Engineers (Auditoría en 5 Minutos)

| Minuto | Qué Inspeccionar | Qué Evidencia |
| :---: | :--- | :--- |
| **Min 1** | [`README.md`](../README.md) + Cockpit HTML | Mapeo claro de los 19 patrones y resultados financieros holdout verificados. |
| **Min 2** | [`notebooks/00_business_case_eda_patrones_y_simulacion.ipynb`](../notebooks/00_business_case_eda_patrones_y_simulacion.ipynb) | Auditoría completa del dataset (`shape`, `info()`, `describe()`, boxplots) + storytelling de los patrones. |
| **Min 3** | [`src/credit_patterns/data.py`](../src/credit_patterns/data.py) & [`features.py`](../src/credit_patterns/features.py) | `P1 Hashed Feature`, `P3 Feature Cross`, `P21 Transform`, `P22 Repeatable Split`, `P23 Bridged Schema`. |
| **Min 4** | [`src/credit_patterns/modeling.py`](../src/credit_patterns/modeling.py) & [`governance.py`](../src/credit_patterns/governance.py) | `P28 Benchmark`, `P10 Rebalancing + Calibración`, `P5/P8/P9 Triaje`, `P29 XAI`, `P30 Fairness`, `P18 Drift`. |
| **Min 5** | [`src/credit_patterns/api.py`](../src/credit_patterns/api.py) + [`Containerfile`](../Containerfile) + [`ci.yml`](../.github/workflows/ci.yml) | `P16 Stateless`, `P20 Keyed Predictions`, runtime no-root y `pytest-cov >= 80%`. |

### 2.1 6 Preguntas Difíciles de Entrevista Técnica (y Respuestas Nivel Senior/Staff)

1. **¿Por qué recalibras con Platt scaling (`sigmoid`) sobre validación después de aplicar `class_weight="balanced"` (Pattern 10)?**  
   *Respuesta:* `class_weight="balanced"` mejora el ranking de la clase minoritaria, pero desplaza las probabilidades predichas hacia arriba. Como el Pattern 5 (*Reframing*) calcula valor esperado `V = (1-PD)·NIM·EAD - PD·LGD·EAD` en dólares reales, necesitamos probabilidades **bien calibradas** respecto al *prior* real. Usar `sigmoid` sobre `val_df` con `FrozenEstimator` evita además los empates escalonados de la regresión isotónica que degradan el `PR-AUC`.
2. **¿Cómo evita `Pattern 22 (Repeatable Splitting)` el *data leakage* que `train_test_split` no previene?**  
   *Respuesta:* Un split aleatorio por fila puede poner dos solicitudes del mismo cliente (`applicant_id`) una en train y otra en test, y además cambia si se reordenan o agregan filas. Hashear `applicant_id` con `zlib.crc32 % 100` garantiza aislamiento de entidad e invariancia total ante nuevos datos.
3. **¿Por qué el patrón `Neutral Class (P9)` generó `+\$212.8k` extra sobre el mismo modelo binario?**  
   *Respuesta:* En la zona gris (`PD >= 12%`), el costo de un falso positivo (aprobar un default: `65% × EAD`) es enorme frente al costo fijo de revisión humana (`\$45`). Combinar *Straight-Through Processing* (`54.2%`) con derivación por valor esperado (`26.8%`) captura margen de buenos clientes mientras el analista bloquea el `45%` de los defaults dudosos.
4. **¿Qué problema real resuelve `Pattern 23 (Bridged Schema)` en empresas con sistemas legacy?**  
   *Respuesta:* Cuando entra una nueva fuente (*Open Banking cashflow*) que no existe en el historial antiguo, entrenar solo con datos nuevos desperdicia años de historia. El puente agrega un indicador explícito `schema_v2_available` + proxy determinista para entrenar y servir ambos esquemas sin romper contratos.
5. **¿Cómo garantizas cero *training-serving skew* (`Pattern 21`)?**  
   *Respuesta:* `CreditPatternFeatureBuilder` (bridged schema, hashes, crosses) y `ColumnTransformer` (imputación y escalado) están empaquetados dentro del mismo `sklearn.pipeline.Pipeline` serializado en `credit_champion_pipeline.joblib`, ejecutando exactamente el mismo código en CLI y en FastAPI.
6. **¿Por qué monitorear PSI en `predicted_pd` además de las features (`Pattern 18`)?**  
   *Respuesta:* En crédito existe *delayed feedback* (tarda meses saber si un préstamo entra en mora). El PSI sobre *inputs* y sobre `predicted_pd` (`0.3496 >= 0.25`) detecta un shock macroeconómico desde el **Día 1** y dispara el gatillo de reentrenamiento antes de acumular pérdidas.
