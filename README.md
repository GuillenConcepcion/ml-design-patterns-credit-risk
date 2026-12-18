<p align="center">
  <img src="images/project_banner.png" alt="ML Design Patterns — Credit Risk &amp; 3-Way Loan Triage Banner" width="100%" />
</p>

# ML Design Patterns — Production Credit Risk & 3-Way Loan Triage

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/Managed_with-uv-10b981?style=for-the-badge)](pyproject.toml)
[![ML Design Patterns](https://img.shields.io/badge/ML_Design_Patterns-19_Implemented-0ea5e9?style=for-the-badge)](docs/RECRUITER_AND_DS_STRATEGY.md)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All_Rights_Reserved-f59e0b?style=for-the-badge)](LICENSE)

> **De los Patrones de Diseño ML a Producción Real** — Proyecto integral de autoaprendizaje y portafolio que implementa **19 Machine Learning Design Patterns** (*Lakshmanan, Robinson & Munn, O'Reilly 2020*) sobre un motor de **Riesgo Crediticio y Triaje de Préstamos en 3 Vías**, con FastAPI (`/health`, `/ready`, `/v1/score`, `/v1/score-batch`), XAI local ligada al modelo, Fairness Lens, Drift PSI, trazabilidad SHA-256 y CI automatizado.
>
> **¿Eres Reclutador / Hiring Manager o Data Scientist?**  
> 👉 Revisa la [**Estrategia de Alto Impacto (30s / 5 min + 6 Q&A Técnicos)**](docs/RECRUITER_AND_DS_STRATEGY.md) · Abre el [**Notebook Raíz (`00_`)**](notebooks/00_business_case_eda_patrones_y_simulacion.ipynb) · Explora el [**Cockpit HTML**](docs/index.html).

---

## 1. Arquitectura de los 19 Patrones Implementados

```mermaid
flowchart LR
    D["Data & Reproducibility\nP22 Entity Hash Split · P23 Bridged Schema\nP1 Hashed Feature · P3 Feature Cross · P21 Transform"] --> M["Problem & Modeling\nP28 Heuristic Benchmark · P10 Rebalancing+Calib\nP7 Stacking Ensemble · P5/P8/P9 3-Way Triage"]
    M --> G["Responsible AI & Governance\nP29 Explainable Predictions · P30 Fairness Lens\nP18 Drift PSI Gate · P27 SHA-256 Manifest"]
    G --> S["Resilient Serving\nP16 Stateless FastAPI · P20 Keyed Predictions\nP17 Batch CLI · P25 Workflow · Containerfile No-Root"]
```

---

## 2. Resultados Verificados (Holdout Determinista `n = 720`, Pattern 22)

| Política Evaluada | Approve % | Neutral Review % | Decline % | ROC-AUC | PR-AUC | P&L Portafolio (USD) | Incremental vs. Heurística |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Heuristic Benchmark (P28 · Binary)** | 45.1% | 0.0% | 54.9% | 0.7993 | 0.5141 | \$652,839.21 | \$0.00 |
| **2. Stacking Ensemble (P7/P10 · Binary)** | 67.9% | 0.0% | 32.1% | 0.8214 | 0.5208 | \$789,626.03 | **+\$136,786.82 (+21.0%)** |
| **3. Stacking + 3-Way Triage (P5/P8/P9 Neutral)** | **54.2%** | **26.8%** | **19.0%** | **0.8214** | **0.5208** | **\$1,002,418.62** | **+\$349,579.41 (+53.5%)** |

> **Hallazgos clave:**
> * **Superación integral del Benchmark (`P28`):** el Stacking regularizado con calibración Platt en validación supera a la heurística tanto en **`ROC-AUC` (`0.8214` vs. `0.7993`)** como en **`PR-AUC` (`0.5208` vs. `0.5141`)** y **P&L**.
> * **Patrón Neutral Class (`P9`) + Reframing por Valor Esperado (`P5`):** combinar *Straight-Through Processing* (`54.2%`) con derivación a revisión manual por valor esperado (`26.8%`) genera **`+\$212,792.59` (+26.9%)** adicionales sobre el mismo modelo binario y reduce la tasa de mora financiada de `7.36%` a **`6.23%`**.
> * **Continued Model Evaluation (`P18`):** ante un lote con shock macroeconómico simulado, el monitor detecta **`PSI = 0.3496`** (`>= 0.25`) en `predicted_pd` y activa automáticamente `retrain_triggered = true`.

<p align="center">
  <img src="reports/media/project_demo_preview.gif" alt="Demo animada ML Design Patterns Credit Risk" width="88%" />
</p>

* **Grabación HD MP4 (LinkedIn / Web `yuv420p + faststart`):** [`reports/media/credit_patterns_showcase.mp4`](reports/media/credit_patterns_showcase.mp4) (`uv run python -m credit_patterns.media`)

---

## 3. Estructura del Proyecto

```text
ml-design-patterns-credit-risk/
├── pyproject.toml                  # Dependencias reproducibles con uv + hatchling
├── Containerfile                   # Multi-stage Podman/Docker (runtime no-root)
├── .containerignore                # Exclusión de notebooks y cachés en builds OCI
├── .github/workflows/ci.yml        # CI automático (ruff + pytest-cov >= 80%)
├── data/processed/                 # Dataset, policy_benchmark, fairness, drift, run_manifest.json (SHA-256)
├── docs/
│   ├── index.html                  # Cockpit HTML interactivo autocontenido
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
│   └── cli.py                      # P17 Batch Serving & P25 Workflow Pipeline
└── tests/
    └── test_credit_patterns.py     # Suite unitaria integral con cobertura >= 80%
```

---

## 4. Reproducibilidad y Despliegue

```powershell
# 1. Instalar entorno reproducible
uv sync

# 2. Ejecutar pipeline completo (P1..P30 -> modelo -> auditorías -> manifest SHA-256 -> Cockpit HTML)
uv run python -m credit_patterns.cli train

# 2b. Ejecutar Batch Serving offline (Pattern 17) sobre un CSV de solicitudes
uv run python -m credit_patterns.cli score-batch --input data/processed/credit_applications.csv --output data/processed/batch_decisions.csv

# 3. Validar linter, formato y pruebas con cobertura
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -v --cov=credit_patterns --cov-fail-under=80

# 4. Levantar API REST FastAPI (/health, /ready, /dashboard, /v1/score, /v1/score-batch)
uv run uvicorn credit_patterns.api:app --host 0.0.0.0 --port 8000
```

---

## 5. Autor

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
