# Arquitectura, Roadmap, Diagramas y Modelo Matemático-Estadístico

> **Proyecto:** ML Design Patterns — Production Credit Risk & 3-Way Loan Triage  
> **Autor:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
> **Artefacto de métricas verificadas:** [`data/processed/math_stats_summary.json`](../data/processed/math_stats_summary.json) · **Generador reproducible:** `uv run python -m credit_patterns.math_stats_report`

---

## 1. Roadmap del Proyecto

```mermaid
flowchart LR
    F1["Fase 1 · MVP & Patrones\n(COMPLETADA)\nP1..P30 · Notebook 00_\nAPI FastAPI · Cockpit HTML"] --> F2["Fase 2 · Hardening Producción\n(COMPLETADA)\nDataContractBounds · SHA-256 /ready\nXAI Batch Vectorizada · X-Request-ID\nDrift 8 señales · 98.4% cov"]
    F2 --> F3["Fase 3 · Modelo Matemático y Doc\n(COMPLETADA)\nFrontera EV · Hosmer-Lemeshow\nKS/ECE · Monte Carlo 2k sims\nC4 · Proceso · Secuencia"]
    F3 --> F4["Fase 4 · Escala Enterprise\n(COMPLETADA)\nModel Registry · Prometheus /metrics\nShadow Deploy · Feature Store TTL\nAuto-Retrain Gate PSI >= 0.25"]
```

| Fase | Estado | Entregables Clave | Criterio de Salida |
| :--- | :---: | :--- | :--- |
| **Fase 1 · MVP & 19 Patrones** | ✅ Completada | Pipeline `P1..P30`, `Stacking + Platt`, triaje en 3 vías, FastAPI, CLI `score-batch`, `Containerfile` no-root, `ci.yml` | Holdout P&L `+$349.6k (+53.5%)` vs. heurística |
| **Fase 2 · Hardening de Producción** | ✅ Completada | `DataContractBounds` único, verificación SHA-256 en `/ready`, `X-Request-ID`, XAI batch vectorizada, drift extendido (8 señales), `uv` pineado | `ruff` limpio + `pytest-cov 98.42%` |
| **Fase 3 · Rigor Matemático y Arquitectura** | ✅ Completada | Solución cerrada $p^*, p_{\text{decline}}$, ECE/KS/Hosmer-Lemeshow, Monte Carlo (`n = 2,000`), diagramas C4, Proceso y Secuencia | Artefacto `math_stats_summary.json` + 3 figuras PNG |
| **Fase 4 · Escala Enterprise** | ✅ Completada | `registry.py` (promotion gate + rollback), `feature_store.py` (LRU/TTL), `/metrics` Prometheus + `monitoring/alerts.yml`, *shadow mode* en `api.py`, CLI `auto-retrain` | Tests unitarios Phase 4 + `pytest-cov >= 80%` |

---

## 2. Justificación de los Diagramas Seleccionados

No todo proyecto necesita todos los diagramas UML posibles; cada vista se incluye únicamente cuando resuelve una pregunta concreta de arquitectura, negocio o auditoría:

| Diagrama | ¿Aplica? | Por qué se construye en este proyecto |
| :--- | :---: | :--- |
| **C4 (Contexto N1 + Contenedores N2)** | **Sí (clave)** | Muestra de un vistazo las fronteras del sistema, usuarios (analista de riesgo, sistemas core bancarios, MLOps) y artefactos desplegados (`FastAPI`, `CLI`, `.joblib`, `run_manifest.json`). Es el estándar para *onboarding* técnico y revisiones de arquitectura. |
| **Diagrama de Proceso (E2E)** | **Sí (clave)** | En riesgo crediticio hay un flujo híbrido **ML + Regla de Negocio + Revisión Humana (`Neutral Class`) + Gobernanza (`Drift/Fairness`)**. Este diagrama evidencia dónde actúa cada patrón `P1..P30` y evita cajas negras. |
| **Diagrama de Secuencia (`POST /v1/score`)** | **Sí (clave)** | Valida el contrato en tiempo real: *lifespan preload*, validación Pydantic V2, verificación **SHA-256**, `predict_proba`, cálculo de valor esperado, XAI local, `X-Request-ID` y logging JSON estructurado. |
| **C4 Nivel 3–4 (Componentes / Clases UML)** | *No priorizado* | El paquete tiene 9 módulos cohesivos y pequeños (`~570` líneas cubiertas). Diagramar cada clase añadiría mantenimiento sin aportar claridad extra frente al código fuente tipado. |

---

## 3. Diagrama C4

### 3.1 Nivel 1 — System Context

```mermaid
flowchart LR
    Core["Core Bancario / App Solicitudes\n(Sistema Cliente)"] -->|"HTTPS JSON\n/v1/score · /v1/score-batch"| Sys["Credit Risk & 3-Way Triage System\n(19 ML Design Patterns)"]
    Analyst["Analista de Riesgo\n(Revisión Neutral Class)"] -->|"Consulta decisiones y XAI\n/dashboard"| Sys
    MLOps["Ingeniero MLOps / DS\n(Gobernanza y Auditoría)"] -->|"CLI train / score-batch\nDrift PSI · Fairness · SHA-256"| Sys
    Sys -->|"Decisión keyed +\nEV + top_risk_drivers"| Core
    Sys -->|"Alertas retrain_triggered\ny run_manifest.json"| MLOps
```

### 3.2 Nivel 2 — Containers

```mermaid
flowchart TD
    subgraph Client["Consumidores"]
        C1["Core Bancario / REST Clients"]
        C2["Navegador (Analista / Reclutador)"]
        C3["CI / Scheduler Batch"]
    end

    subgraph Runtime["Contenedor OCI (Containerfile no-root · Python 3.13 + uv)"]
        API["FastAPI Service (api.py)\n/health · /ready · /dashboard\n/v1/score · /v1/score-batch"]
        CLI["Batch & Workflow CLI (cli.py)\ntrain · score-batch"]
        DASH["Cockpit HTML (docs/index.html\n& reports/dashboard/)"]
    end

    subgraph Store["Almacenamiento de Artefactos"]
        MOD["credit_champion_pipeline.joblib\n(P21 Transform + P7 Stacking + P10 Platt)"]
        DATA["data/processed/\nCSV + drift + fairness + math_stats_summary.json"]
        MAN["run_manifest.json\n(Checksums SHA-256 · P27)"]
    end

    C1 -->|"REST / JSON"| API
    C2 -->|"GET /dashboard"| API
    C3 -->|"Subcomando CLI"| CLI
    API -->|"Carga + verifica SHA-256"| MOD
    API -->|"Lee versión y hash"| MAN
    API -->|"Sirve HTML"| DASH
    CLI -->|"Serializa modelo"| MOD
    CLI -->|"Exporta métricas y auditorías"| DATA
    CLI -->|"Firma artefactos"| MAN
```

---

## 4. Diagrama de Proceso (End-to-End ML + Negocio + Gobernanza)

```mermaid
flowchart TD
    A["Ingesta de Solicitudes\n(v1 legacy sin Open Banking + v2)"] --> B["Validación DataContractBounds\n(config.py · única fuente de verdad)"]
    B --> C["P22 Repeatable Entity Split\ncrc32(applicant_id) % 100\n70% Train / 15% Val / 15% Test"]
    C --> D["P23 Bridged Schema + P1 Hashed Features\n+ P3 Feature Cross + P21 Transform"]
    D --> E["P28 Heuristic Benchmark\nBaseline transparente"]
    D --> F["P7 Stacking (LR + HGB + RF)\n+ P10 Balanced + Calibración Platt en Val"]
    F --> G["P5 Reframing (PD → Valor Esperado)\n+ P8/P9 Triaje en 3 Vías"]
    G --> H1["APPROVE\n(STP si PD < 12% y V_app > 0)"]
    G --> H2["NEUTRAL_REVIEW\n(Analista humano si V_neu > max(0, V_app))"]
    G --> H3["DECLINE\n(V <= 0)"]
    F --> I["Gobernanza y Responsible AI\nP29 XAI · P30 Fairness (80% Rule)\nP18 Drift PSI/KS (8 señales)"]
    I --> J["P27 run_manifest.json (SHA-256)\n+ Cockpit HTML + Reporte Matemático"]
```

---

## 5. Diagrama de Secuencia (`POST /v1/score` y `/v1/score-batch`)

```mermaid
sequenceDiagram
    autonumber
    participant Client as Core Bancario
    participant MW as Middleware HTTP (api.py)
    participant Val as Pydantic V2 (LoanApplicationRequest)
    participant Store as Model Cache & Manifest
    participant Pipe as Champion Pipeline (.joblib)
    participant Tri as Triage Engine (modeling.py)
    participant XAI as Batch XAI (governance.py)

    Client->>MW: POST /v1/score-batch (+ optional X-Request-ID)
    MW->>MW: Genera o propaga request_id & inicia timer
    MW->>Val: Valida esquema contra DEFAULT_BOUNDS
    alt Payload inválido
        Val-->>Client: 422 Unprocessable Entity
    else Payload válido
        Val->>Store: _get_model()
        Store->>Store: Verifica SHA-256 vs run_manifest.json (cacheado en lifespan)
        alt Modelo ausente o hash inválido
            Store-->>Client: 503 Service Unavailable
        else Modelo verificado
            Store->>Pipe: predict_proba(df) [P21 + P23 + P1 + P3 + P7 + P10]
            Pipe-->>Tri: pd_probs calibradas
            Tri-->>XAI: decision, expected_loss_usd, expected_net_profit_usd
            XAI->>Pipe: 1 llamada vectorizada leave-one-out (N × 6 filas)
            Pipe-->>XAI: ΔPD por feature
            XAI-->>MW: KeyedLoanDecisionResponse[] (P20)
            MW-->>Client: 200 OK (+ X-Request-ID, X-Process-Time-Ms) + JSON log
        end
    end
```

---

## 6. Modelo Matemático y Estadístico

### 6.1 Formulación de Valor Esperado y Umbrales Cerrados (`P5 / P8 / P9`)

Sea $p = P(Y = 1 \mid x)$ la probabilidad de default calibrada, $\text{EAD}$ el monto del préstamo, $m = 0.14$ el margen neto (`NIM`), $L = 0.65$ la pérdida dado default (`LGD`), $c = \$45$ el costo de revisión manual y $r = 0.45$ la reducción de mora lograda por el analista:

$$V_{\text{approve}}(p) = (1 - p)\,m\,\text{EAD} - p\,L\,\text{EAD}$$

$$V_{\text{neutral}}(p) = (1 - p)\,m\,\text{EAD} - p\,(1 - r)\,L\,\text{EAD} - c, \qquad V_{\text{decline}}(p) = 0$$

Resolviendo analíticamente las fronteras de indiferencia para la **mediana del holdout ($\text{EAD} = \$17,768.69$):**

- **Breakeven binario** ($V_{\text{approve}}(p) = 0$): $p_{\text{bin}} = \frac{m}{m + L} = \frac{0.14}{0.79} = \mathbf{17.72\%}$.
- **Frontera Approve ↔ Neutral** ($V_{\text{neutral}} = V_{\text{approve}}$): $p_{\text{neu}}^* = \frac{c}{r \cdot L \cdot \text{EAD}} = \mathbf{0.87\%}$ (acotada por política operativa *Straight-Through Processing* a **`12.00%`**).
- **Frontera Neutral ↔ Decline** ($V_{\text{neutral}} = 0$): $p_{\text{dec}}^* = \frac{m\,\text{EAD} - c}{(m + (1-r)L)\,\text{EAD}} = \mathbf{27.63\%}$ (respalda matemáticamente la regla `0.28` de `CreditEconomics`).

![Frontera Analítica de Valor Esperado](../reports/figures/math_01_expected_value_triage_frontier.png)

### 6.2 Validación Estadística, Calibración y Bondad de Ajuste (Holdout `n = 720`, `default = 15.83%`)

| Métrica Estadística | Heuristic Benchmark (`P28`) | Champion Stacking + Platt (`P7/P10`) | Lectura Técnica |
| :--- | :---: | :---: | :--- |
| **ROC-AUC** (IC 95% bootstrap) | `0.7993` | **`0.8214`** `[0.7801, 0.8585]` | Mayor discriminación global |
| **PR-AUC** | `0.5141` | **`0.5208`** | Superior bajo desbalance (`15.83%`) |
| **KS Statistic** | `0.4448` | **`0.4726`** | Mayor separación Good vs. Bad |
| **Brier Score** ↓ | `0.1109` | **`0.1044`** | Menor error cuadrático probabilístico |
| **Log-Loss** ↓ | `0.3675` | **`0.3409`** | Mejor calidad de verosimilitud |
| **ECE (Expected Calibration Error)** ↓ | `0.0750` (7.50%) | **`0.0223` (2.23%)** | **3.4× mejor calibración** para USD |
| **Hosmer-Lemeshow** (`dof = 8`) | — | `χ² = 13.6088`, **`p = 0.0925`** | No se rechaza ajuste calibrado (`p > 0.05`) |

![Validación Estadística: Calibración, ROC y Precision-Recall](../reports/figures/math_02_calibration_roc_pr_ks.png)

### 6.3 Simulación Monte Carlo de P&L (`2,000` escenarios)

Se propaga incertidumbre realista sobre los supuestos financieros: $LGD \sim \mathcal{N}(0.65, 0.06)$ acotada a $[0.40, 0.90]$ y $r \sim \mathcal{N}(0.45, 0.06)$ acotada a $[0.20, 0.70]$:

| Política | P&L Medio (USD) | P5 / VaR 95% (USD) | P95 (USD) | Prob. superar Heurística |
| :--- | :---: | :---: | :---: | :---: |
| **Heurística (`P28 · Binaria`)** | `\$653,827.81` | — | — | Baseline |
| **Champion (`P7/P10 · Binario`)** | `\$792,011.50` | — | — | — |
| **Champion + 3-Way Triage (`P5/P8/P9`)** | **`\$1,005,341.20`** | **`\$918,053.13`** | **`\$1,088,873.64`** | **`100.0%` (`+USD 351,513.39` media)** |

![Simulación Monte Carlo de P&L](../reports/figures/math_03_monte_carlo_pnl_sensitivity.png)

> **Interpretación ejecutiva:** incluso en el percentil 5 adverso (`\$918.1k`), la política de triaje en 3 vías supera holgadamente la media esperada de la heurística (`\$653.8k`) y del modelo binario (`\$792.0k`), confirmando dominancia estocástica en los `2,000` escenarios simulados.
