<p align="center">
  <img src="images/project_banner.png" alt="ML Design Patterns — Credit Risk &amp; 3-Way Loan Triage Banner" width="100%" />
</p>

# ML Design Patterns — Production Credit Risk & 3-Way Loan Triage

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/Managed_with-uv-10b981?style=for-the-badge)](pyproject.toml)
[![ML Design Patterns](https://img.shields.io/badge/ML_Design_Patterns-19_Implemented-0ea5e9?style=for-the-badge)](docs/RECRUITER_AND_DS_STRATEGY.md)
[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-GitHub_Pages-8b5cf6?style=for-the-badge&logo=githubpages&logoColor=white)](https://guillenconcepcion.github.io/ml-design-patterns-credit-risk/)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All_Rights_Reserved-f59e0b?style=for-the-badge)](LICENSE)

> **De los Patrones de Diseño ML a Producción Real** — Proyecto integral de autoaprendizaje y portafolio que implementa **19 Machine Learning Design Patterns** (*Lakshmanan, Robinson & Munn, O'Reilly 2020*) sobre un motor de **Riesgo Crediticio y Triaje de Préstamos en 3 Vías**, con FastAPI (`/health`, `/ready`, `/v1/score`, `/v1/score-batch`), XAI local ligada al modelo, Fairness Lens, Drift PSI, trazabilidad SHA-256 y CI automatizado.
>
> **¿Eres Reclutador / Hiring Manager o Data Scientist?**  
> 👉 Revisa la [**Estrategia de Alto Impacto (30s / 5 min + 6 Q&A Técnicos)**](docs/RECRUITER_AND_DS_STRATEGY.md) · [**Arquitectura, Roadmap, C4 y Modelo Matemático**](docs/ARCHITECTURE_AND_ROADMAP.md) · [**Architecture Canvas (Live)**](https://guillenconcepcion.github.io/ml-design-patterns-credit-risk/canvas.html) · Abre el [**Notebook Raíz (`00_`)**](notebooks/00_business_case_eda_patrones_y_simulacion.ipynb) · Explora el [**Cockpit HTML (Live)**](https://guillenconcepcion.github.io/ml-design-patterns-credit-risk/).

---

## 1. Motivación

La mayoría de los proyectos de Machine Learning que fracasan no lo hacen por falta de un algoritmo sofisticado, sino por **brechas de ingeniería y diseño entre el notebook y producción**: *data leakage* en los splits, *training-serving skew*, probabilidades mal calibradas para decisiones en dólares, falta de observabilidad ante *drift* o ausencia de explicabilidad y equidad.

Este proyecto nace como una **implementación práctica y auditable de referencia** para responder una sola pregunta: *¿cómo se ve un motor real de riesgo crediticio cuando se aplican de forma rigurosa los **19 Machine Learning Design Patterns** (Lakshmanan, Robinson & Munn, O'Reilly 2020) de punta a punta?*

- **Cerrar la brecha notebook → producción:** convertir patrones teóricos en código ejecutable, testeado y contenedorizado.
- **Priorizar el valor de negocio sobre la métrica aislada:** demostrar que el *framing* de la decisión (*Neutral Class 3-Way Triage*) puede generar tanto o más impacto en P&L que cambiar de modelo.
- **Estándar de ingeniería auditable:** integrar desde el diseño trazabilidad SHA-256, XAI local real, *Fairness Lens*, monitoreo *PSI Drift* y serving resiliente.

---

## 2. Objetivo de Negocio & Marco de Inteligencia Digital (IVADO)

- **Problema de negocio:** Un banco/fintech con política heurística binaria sobre-rechaza clientes rentables o financia defaults de alto costo (**`LGD = 65%`**) frente a un margen neto por préstamo sano (**`NIM = 14%`**). El objetivo es **maximizar el P&L neto del portafolio** controlando la mora financiada, la equidad por segmento y el riesgo de degradación en producción.
- **Unit economics (`src/credit_patterns/config.py · CreditEconomics`):** margen neto `14%` · `LGD = 65%` · costo de revisión manual `USD 45` por solicitud en zona gris · reducción de mora por analista `45%` · umbrales de triaje `Approve < 0.12`, `Neutral Review [0.12, 0.28]`, `Decline > 0.28`.
- **Criterios de éxito (KPIs):** superar al *Heuristic Benchmark (`P28`)* en `ROC-AUC`, `PR-AUC` y **P&L neto (USD)**; reducir la tasa de mora financiada; cumplir la **Regla del 80%** en *Fairness Lens*; activar alertas automáticas ante **PSI ≥ 0.25**; y mantener cobertura de pruebas `≥ 80%`.
- **Continuo IVADO — *Full Digital Intelligence*:**
  - **Understand (Descriptiva / BI):** auditoría e integridad del dataset (`n = 5,000`, `default = 15.82%`), EDA, boxplots y segmentación por buró, región y grupo etario.
  - **Predict (Predictiva / ML):** *Stacking Ensemble* regularizado (`P7`) con `class_weight="balanced"` y recalibración Platt (`P10`) para estimar `PD` calibrada sin *training-serving skew* (`P21`).
  - **Decide (Prescriptiva / Decision Science):** *Reframing* a valor esperado (`P5`) y *Neutral Class 3-Way Triage* (`P8/P9`) que traduce cada `PD` en acción óptima (**`+$349,579.41 / +53.5%` P&L** vs. heurística).
- **Capacidades IA y Tecnologías Habilitadoras (*IVADO Fig. 2-2*):** `Classification` (PD calibrada), `Detection` (Drift PSI y disparidad *Fairness*), `Optimization` (triaje en 3 vías por valor esperado) y `Automation` (serving FastAPI + CLI + CI) sobre **Python 3.12 / uv**, **FastAPI**, **Docker/Podman** (no-root) y **GitHub Actions**.

---

## 3. Arquitectura de los 19 Patrones Implementados

```mermaid
flowchart LR
    D["Data & Reproducibility\nP22 Entity Hash Split · P23 Bridged Schema\nP1 Hashed Feature · P3 Feature Cross · P21 Transform"] --> M["Problem & Modeling\nP28 Heuristic Benchmark · P10 Rebalancing+Calib\nP7 Stacking Ensemble · P5/P8/P9 3-Way Triage"]
    M --> G["Responsible AI & Governance\nP29 Explainable Predictions · P30 Fairness Lens\nP18 Drift PSI Gate · P27 SHA-256 Manifest"]
    G --> S["Resilient Serving\nP16 Stateless FastAPI · P20 Keyed Predictions\nP17 Batch CLI · P25 Workflow · Containerfile No-Root"]
```

---

## 4. Resultados Verificados (Holdout Determinista `n = 720`, Pattern 22)

| Política Evaluada | Approve % | Neutral Review % | Decline % | ROC-AUC | PR-AUC | P&L Portafolio (USD) | Incremental vs. Heurística |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Heuristic Benchmark (P28 · Binary)** | 45.1% | 0.0% | 54.9% | 0.7993 | 0.5141 | \$652,839.21 | \$0.00 |
| **2. Stacking Ensemble (P7/P10 · Binary)** | 67.9% | 0.0% | 32.1% | 0.8214 | 0.5208 | \$789,626.03 | **+\$136,786.82 (+21.0%)** |
| **3. Stacking + 3-Way Triage (P5/P8/P9 Neutral)** | **54.2%** | **26.8%** | **19.0%** | **0.8214** | **0.5208** | **\$1,002,418.62** | **+\$349,579.41 (+53.5%)** |

> **Hallazgos clave:**
> * **Superación integral del Benchmark (`P28`):** el Stacking regularizado con calibración Platt en validación supera a la heurística tanto en **`ROC-AUC` (`0.8214` vs. `0.7993`)** como en **`PR-AUC` (`0.5208` vs. `0.5141`)** y **P&L**.
> * **Patrón Neutral Class (`P9`) + Reframing por Valor Esperado (`P5`):** combinar *Straight-Through Processing* (`54.2%`) con derivación a revisión manual por valor esperado (`26.8%`) genera **`+\$212,792.59` (+26.9%)** adicionales sobre el mismo modelo binario y reduce la tasa de mora financiada de `7.36%` a **`6.23%`**.
> * **Continued Model Evaluation (`P18`):** ante un lote con shock macroeconómico simulado, el monitor detecta **`PSI = 0.3496`** (`>= 0.25`) en `predicted_pd` y activa automáticamente `retrain_triggered = true`.

### Matriz de Selección de Algoritmos (*Trade-offs*)

| Familia / Modelo | Rol | Ventaja Principal | Limitación / Trade-off |
| :--- | :--- | :--- | :--- |
| **Heuristic Benchmark (`P28`)** | Baseline obligatorio | 100% interpretable y latencia `≈ 0 ms` | No captura interacciones no lineales (`ROC-AUC 0.7993`) |
| **Logistic Regression (balanceada)** | Meta-learner / base lineal | Rápida, estable y bien regularizada | Frontera lineal insuficiente en cruces DTI × empleo |
| **HistGradientBoosting + Random Forest** | Bases no lineales | Alta precisión tabular y robustez ante outliers | Requieren recalibración Platt (`P10`) tras `class_weight="balanced"` |
| **Stacking Ensemble + Platt (`P7/P10`)** | **Champion** | Mejor equilibrio **`ROC-AUC` / `PR-AUC` / calibración Brier** para valor esperado | Mayor tiempo de entrenamiento que un modelo lineal único |
| **Deep Learning tabular (MLP)** | Evaluado como criterio | Flexible en datos no estructurados | Descartado por no superar a GBDT/Stacking en tabular `n = 5,000` y mayor opacidad |

<p align="center">
  <img src="reports/media/project_demo_preview.gif" alt="Demo animada ML Design Patterns Credit Risk" width="88%" />
</p>

* **Grabación HD MP4 (LinkedIn / Web `yuv420p + faststart`):** [`reports/media/credit_patterns_showcase.mp4`](reports/media/credit_patterns_showcase.mp4) (`uv run python -m credit_patterns.media`)

---

## 5. Estructura del Proyecto

```text
ml-design-patterns-credit-risk/
├── pyproject.toml                  # Dependencias reproducibles con uv + hatchling
├── Containerfile                   # Multi-stage Podman/Docker (runtime no-root)
├── .containerignore                # Exclusión de notebooks y cachés en builds OCI
├── .github/workflows/ci.yml        # CI automático (ruff + pytest-cov >= 80%)
├── data/processed/                 # Dataset, policy_benchmark, fairness, drift, run_manifest.json (SHA-256)
├── docs/
│   ├── index.html                  # Cockpit HTML interactivo autocontenido
│   ├── canvas.html                 # Architecture Canvas interactivo (pan/zoom/drag, AST)
│   ├── architecture.canvas         # JSON Canvas Spec 1.0 (Obsidian / Git diffable)
│   ├── ARCHITECTURE_AND_ROADMAP.md # Roadmap, C4, Proceso, Secuencia y Modelo Matemático
│   └── RECRUITER_AND_DS_STRATEGY.md
├── images/
│   └── guillen_logo.png
├── models/
│   └── credit_champion_pipeline.joblib
├── notebooks/
│   └── 00_business_case_eda_patrones_y_simulacion.ipynb
├── src/credit_patterns/
│   ├── config.py                   # Unit economics & catálogo de patrones
│   ├── data.py                     # P22 Repeatable Split, P23 Bridged Schema & Data Contract
│   ├── features.py                 # P1 Hashed Feature, P3 Feature Cross & P21 Transform
│   ├── modeling.py                 # P28 Benchmark, P10 Rebalancing, P7 Stacking, P5/P8/P9 Triage
│   ├── governance.py               # P29 XAI, P30 Fairness Lens, P18 PSI Drift, P27 SHA-256 Manifest
│   ├── api.py                      # P16 Stateless Serving & P20 Keyed Predictions (FastAPI)
│   ├── dashboard.py                # Cockpit HTML autocontenido
│   ├── math_stats_report.py        # Modelo matemático, calibración, KS, H-L y Monte Carlo
│   └── cli.py                      # P17 Batch Serving & P25 Workflow Pipeline
└── tests/
    └── test_credit_patterns.py     # Suite unitaria integral con cobertura >= 80%
```

---

## 6. Reproducibilidad y Despliegue

```powershell
# 1. Instalar entorno reproducible
uv sync

# 2. Ejecutar pipeline completo (P1..P30 -> modelo -> auditorías -> manifest SHA-256 -> Cockpit HTML)
uv run python -m credit_patterns.cli train

# 2b. Ejecutar Batch Serving offline (Pattern 17) sobre un CSV de solicitudes
uv run python -m credit_patterns.cli score-batch --input data/processed/credit_applications.csv --output data/processed/batch_decisions.csv

# 2c. Generar reporte matemático-estadístico y gráficos (Frontera EV, ROC/PR/Calibración, Monte Carlo)
uv run python -m credit_patterns.math_stats_report

# 3. Validar linter, formato y pruebas con cobertura
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -v --cov=credit_patterns --cov-fail-under=80

# 4. Levantar API REST FastAPI (/health, /ready, /dashboard, /v1/score, /v1/score-batch)
uv run uvicorn credit_patterns.api:app --host 0.0.0.0 --port 8000
```

---

## 7. Autor

<table>
  <tr>
    <td width="115" align="center" valign="middle">
      <img src="images/guillen_logo.png" alt="Guillén Concepción" width="96" />
    </td>
    <td valign="middle">
      <strong>Guillén Concepción</strong> — <em>Senior Data Scientist &amp; MLOps Engineer</em><br/>
      Experto en diseño, desarrollo y despliegue de soluciones integrales de Inteligencia Artificial. Pragmático y centrado en el valor de negocio, abarcando desde la fase de investigación (CRISP-DM) hasta sistemas de producción escalables, resilientes y auditables utilizando arquitecturas Cloud-Native y prácticas MLOps.<br/><br/>
      <strong>LinkedIn:</strong> <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">linkedin.com/in/guillen-concepcion-25266b127</a> ·
      <strong>GitHub:</strong> <a href="https://github.com/GuillenConcepcion">github.com/GuillenConcepcion</a> ·
      <strong>Email:</strong> <a href="mailto:guillenconcepcion@gmail.com">guillenconcepcion@gmail.com</a>
    </td>
  </tr>
</table>
