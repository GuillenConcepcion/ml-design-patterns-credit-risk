"""Mathematical & statistical model formulation, diagnostics, and figures.

Generates publication-grade figures under `reports/figures/` and a JSON summary
under `data/processed/math_stats_summary.json` using the trained champion pipeline
and deterministic Pattern 22 holdout split.

Usage:
    uv run python -m credit_patterns.math_stats_report
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .config import (
    DATA_PROCESSED_DIR,
    DEFAULT_ECONOMICS,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_FIGURES_DIR,
    CreditEconomics,
)
from .data import repeatable_entity_split
from .modeling import apply_three_way_triage, heuristic_benchmark_pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_analytical_thresholds(ead: float, econ: CreditEconomics = DEFAULT_ECONOMICS) -> dict:
    """Solve closed-form expected-value indifference points for 3-Way Loan Triage.

    Let:
        m = net_interest_margin_rate (NIM)
        L = loss_given_default (LGD)
        r = manual_review_default_reduction
        c = manual_review_cost_usd

    Expected net profit functions:
        V_approve(p) = (1 - p) * m * EAD - p * L * EAD
        V_neutral(p) = (1 - p) * m * EAD - p * (1 - r) * L * EAD - c
        V_decline(p) = 0

    Closed-form boundaries:
        p_bin     : V_approve(p) = 0           => m / (m + L)
        p_neutral : V_neutral(p) = V_approve(p)=> c / (r * L * EAD)
        p_decline : V_neutral(p) = 0           => (m * EAD - c) / ((m + (1 - r) * L) * EAD)
    """
    m = econ.net_interest_margin_rate
    lgd = econ.loss_given_default
    r = econ.manual_review_default_reduction
    c = econ.manual_review_cost_usd

    p_bin = m / (m + lgd)
    p_neutral = c / (r * lgd * ead)
    p_decline = (m * ead - c) / ((m + (1.0 - r) * lgd) * ead)
    return {
        "ead_usd": round(float(ead), 2),
        "p_binary_breakeven": round(float(p_bin), 4),
        "p_approve_to_neutral": round(float(max(p_neutral, econ.triage_approve_max_pd)), 4),
        "p_approve_to_neutral_unconstrained": round(float(p_neutral), 4),
        "p_neutral_to_decline": round(float(p_decline), 4),
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (weighted mean absolute gap across probability bins)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in itertools.pairwise(edges):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean() - y_prob[mask].mean()))
    return float(ece)


def compute_hosmer_lemeshow(
    y_true: np.ndarray, y_prob: np.ndarray, n_groups: int = 10
) -> dict[str, float]:
    """Hosmer-Lemeshow goodness-of-fit chi-squared test for calibrated probabilities."""
    df = pd.DataFrame({"y": y_true, "p": np.clip(y_prob, 1e-6, 1 - 1e-6)})
    df["bin"] = pd.qcut(df["p"], q=n_groups, duplicates="drop")
    grouped = df.groupby("bin", observed=False)
    hl_stat = 0.0
    g_count = 0
    for _, sub in grouped:
        n_g = len(sub)
        if n_g == 0:
            continue
        obs_1 = float(sub["y"].sum())
        obs_0 = float(n_g - obs_1)
        exp_1 = float(sub["p"].sum())
        exp_0 = float(n_g - exp_1)
        hl_stat += ((obs_1 - exp_1) ** 2) / max(exp_1, 1e-9)
        hl_stat += ((obs_0 - exp_0) ** 2) / max(exp_0, 1e-9)
        g_count += 1
    dof = max(g_count - 2, 1)
    p_value = float(1.0 - stats.chi2.cdf(hl_stat, df=dof))
    return {"hl_chi2": round(float(hl_stat), 4), "dof": int(dof), "p_value": round(p_value, 4)}


def compute_ks_stat(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov separation statistic (industry standard in credit risk)."""
    ks_val, _ = stats.ks_2samp(y_prob[y_true == 1], y_prob[y_true == 0])
    return float(ks_val)


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Non-parametric bootstrap 95% CI for ROC-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        scores.append(roc_auc_score(yb, y_prob[idx]))
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return round(float(lo), 4), round(float(hi), 4)


def run_monte_carlo_pnl(
    test_df: pd.DataFrame,
    champ_pd: np.ndarray,
    heur_pd: np.ndarray,
    n_sims: int = 2000,
    seed: int = RANDOM_STATE,
    econ: CreditEconomics = DEFAULT_ECONOMICS,
) -> dict[str, np.ndarray | dict[str, float]]:
    """Simulate portfolio P&L uncertainty over LGD and manual-review risk reduction."""
    rng = np.random.default_rng(seed)
    y_true = test_df["default"].to_numpy(dtype=int)
    ead = test_df["loan_amount_usd"].to_numpy(dtype=float)

    t_heur = apply_three_way_triage(test_df, heur_pd, econ=econ, use_neutral_class=False)
    t_champ_bin = apply_three_way_triage(test_df, champ_pd, econ=econ, use_neutral_class=False)
    t_champ_3w = apply_three_way_triage(test_df, champ_pd, econ=econ, use_neutral_class=True)

    heur_app = t_heur["decision"].to_numpy() == "APPROVE"
    bin_app = t_champ_bin["decision"].to_numpy() == "APPROVE"
    w3_app = t_champ_3w["decision"].to_numpy() == "APPROVE"
    w3_neu = t_champ_3w["decision"].to_numpy() == "NEUTRAL_REVIEW"

    is_def = y_true == 1
    nim = econ.net_interest_margin_rate
    cost = econ.manual_review_cost_usd

    # Uncertainty around LGD (mean 0.65, std ~0.06) and analyst default reduction (mean 0.45, std ~0.06)
    lgd_draws = np.clip(rng.normal(econ.loss_given_default, 0.06, size=n_sims), 0.40, 0.90)
    red_draws = np.clip(
        rng.normal(econ.manual_review_default_reduction, 0.06, size=n_sims), 0.20, 0.70
    )

    def _sim_binary(app_mask: np.ndarray) -> np.ndarray:
        good_sum = float(ead[app_mask & (~is_def)].sum())
        bad_sum = float(ead[app_mask & is_def].sum())
        return nim * good_sum - lgd_draws * bad_sum

    heur_pnl = _sim_binary(heur_app)
    bin_pnl = _sim_binary(bin_app)

    good_3w = float(ead[(w3_app | w3_neu) & (~is_def)].sum())
    bad_app = float(ead[w3_app & is_def].sum())
    bad_neu = float(ead[w3_neu & is_def].sum())
    total_review_cost = cost * float(w3_neu.sum())
    w3_pnl = nim * good_3w - lgd_draws * (bad_app + (1.0 - red_draws) * bad_neu) - total_review_cost

    stats_summary = {
        "n_simulations": int(n_sims),
        "heuristic_mean_usd": round(float(heur_pnl.mean()), 2),
        "binary_mean_usd": round(float(bin_pnl.mean()), 2),
        "three_way_mean_usd": round(float(w3_pnl.mean()), 2),
        "three_way_p05_usd": round(float(np.quantile(w3_pnl, 0.05)), 2),
        "three_way_p95_usd": round(float(np.quantile(w3_pnl, 0.95)), 2),
        "prob_3way_beats_heuristic": round(float((w3_pnl > heur_pnl).mean()), 4),
        "prob_3way_beats_binary": round(float((w3_pnl > bin_pnl).mean()), 4),
        "mean_delta_3way_vs_heuristic_usd": round(float((w3_pnl - heur_pnl).mean()), 2),
    }
    return {
        "heuristic": heur_pnl,
        "binary": bin_pnl,
        "three_way": w3_pnl,
        "summary": stats_summary,
    }


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "axes.titlecolor": "#f8fafc",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "text.color": "#e2e8f0",
            "grid.color": "#1e293b",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "legend.facecolor": "#0f172a",
            "legend.edgecolor": "#334155",
            "font.size": 10,
        }
    )


def plot_triage_frontier(
    out_path: Path, median_ead: float, econ: CreditEconomics = DEFAULT_ECONOMICS
) -> dict:
    """Figure 1: Analytical Expected-Value Triage Frontier (Pattern 5/8/9)."""
    thresholds = compute_analytical_thresholds(median_ead, econ=econ)
    p = np.linspace(0.0, 0.45, 500)
    m, lgd, r, c = (
        econ.net_interest_margin_rate,
        econ.loss_given_default,
        econ.manual_review_default_reduction,
        econ.manual_review_cost_usd,
    )
    v_app = (1.0 - p) * m * median_ead - p * lgd * median_ead
    v_neu = (1.0 - p) * m * median_ead - p * (1.0 - r) * lgd * median_ead - c
    v_dec = np.zeros_like(p)

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=160)
    ax.plot(p * 100, v_app, color="#38bdf8", lw=2.5, label="V_approve(PD)")
    ax.plot(p * 100, v_neu, color="#f59e0b", lw=2.5, label="V_neutral_review(PD)")
    ax.plot(p * 100, v_dec, color="#94a3b8", lw=1.6, ls="--", label="V_decline(PD) = 0")

    p_stp = econ.triage_approve_max_pd * 100
    p_d = thresholds["p_neutral_to_decline"] * 100
    ax.axvspan(0, p_stp, color="#10b981", alpha=0.14, label=f"APPROVE (STP < {p_stp:.0f}%)")
    ax.axvspan(
        p_stp, p_d, color="#f59e0b", alpha=0.12, label=f"NEUTRAL REVIEW ({p_stp:.0f}%–{p_d:.1f}%)"
    )
    ax.axvspan(p_d, 45, color="#ef4444", alpha=0.12, label=f"DECLINE (> {p_d:.1f}%)")

    ax.axvline(thresholds["p_binary_breakeven"] * 100, color="#38bdf8", ls=":", lw=1.6)
    ax.text(
        thresholds["p_binary_breakeven"] * 100 + 0.4,
        ax.get_ylim()[1] * 0.72,
        f"Breakeven binario\np* = {thresholds['p_binary_breakeven'] * 100:.1f}%",
        color="#7dd3fc",
        fontsize=9,
    )

    ax.axvline(p_d, color="#ef4444", ls=":", lw=1.6)
    ax.set_title(
        f"Frontera Analítica de Valor Esperado — Triaje en 3 Vías (EAD mediana = USD {median_ead:,.0f})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Probabilidad de Default Calibrada — PD (%)")
    ax.set_ylabel("Valor Esperado Neto por Préstamo (USD)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return thresholds


def plot_calibration_roc_pr_ks(
    out_path: Path,
    y_true: np.ndarray,
    champ_pd: np.ndarray,
    heur_pd: np.ndarray,
) -> dict:
    """Figure 2: Reliability curve, ROC, Precision-Recall & KS separation."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), dpi=160)

    # 1. Calibration Reliability Curve
    prob_true_c, prob_pred_c = calibration_curve(y_true, champ_pd, n_bins=8, strategy="quantile")
    prob_true_h, prob_pred_h = calibration_curve(y_true, heur_pd, n_bins=8, strategy="quantile")
    ax = axes[0]
    ax.plot([0, 0.65], [0, 0.65], ls="--", color="#64748b", label="Calibración perfecta")
    ax.plot(prob_pred_c, prob_true_c, "o-", color="#10b981", lw=2.2, label="Champion (Platt)")
    ax.plot(prob_pred_h, prob_true_h, "s-", color="#f59e0b", lw=1.8, label="Heurística (P28)")
    ax.set_title("Calibración (Reliability Curve)", fontweight="bold")
    ax.set_xlabel("PD predicha media")
    ax.set_ylabel("Frecuencia observada de default")
    ax.grid(True)
    ax.legend(fontsize=8.3)

    # 2. ROC Curve
    fpr_c, tpr_c, _ = roc_curve(y_true, champ_pd)
    fpr_h, tpr_h, _ = roc_curve(y_true, heur_pd)
    auc_c = roc_auc_score(y_true, champ_pd)
    auc_h = roc_auc_score(y_true, heur_pd)
    ax = axes[1]
    ax.plot(fpr_c, tpr_c, color="#38bdf8", lw=2.3, label=f"Champion (AUC={auc_c:.4f})")
    ax.plot(fpr_h, tpr_h, color="#f59e0b", lw=1.9, label=f"Heurística (AUC={auc_h:.4f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#64748b", label="Azar (0.50)")
    ax.set_title("Curva ROC (Discriminación)", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.3)

    # 3. Precision-Recall Curve
    prec_c, rec_c, _ = precision_recall_curve(y_true, champ_pd)
    prec_h, rec_h, _ = precision_recall_curve(y_true, heur_pd)
    pr_c = average_precision_score(y_true, champ_pd)
    pr_h = average_precision_score(y_true, heur_pd)
    base_rate = float(y_true.mean())
    ax = axes[2]
    ax.plot(rec_c, prec_c, color="#a78bfa", lw=2.3, label=f"Champion (PR-AUC={pr_c:.4f})")
    ax.plot(rec_h, prec_h, color="#f59e0b", lw=1.9, label=f"Heurística (PR-AUC={pr_h:.4f})")
    ax.axhline(base_rate, ls="--", color="#64748b", label=f"Prevalencia ({base_rate:.1%})")
    ax.set_title("Curva Precision-Recall (Desbalance)", fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        "Validación Estadística — Holdout Determinista (Pattern 22)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    ci_lo, ci_hi = bootstrap_auc_ci(y_true, champ_pd)
    return {
        "champion": {
            "roc_auc": round(float(auc_c), 4),
            "roc_auc_95ci": [ci_lo, ci_hi],
            "pr_auc": round(float(pr_c), 4),
            "brier_score": round(float(brier_score_loss(y_true, champ_pd)), 4),
            "log_loss": round(float(log_loss(y_true, np.clip(champ_pd, 1e-6, 1 - 1e-6))), 4),
            "ece": round(compute_ece(y_true, champ_pd), 4),
            "ks_stat": round(compute_ks_stat(y_true, champ_pd), 4),
            "hosmer_lemeshow": compute_hosmer_lemeshow(y_true, champ_pd),
        },
        "heuristic": {
            "roc_auc": round(float(auc_h), 4),
            "pr_auc": round(float(pr_h), 4),
            "brier_score": round(float(brier_score_loss(y_true, heur_pd)), 4),
            "log_loss": round(float(log_loss(y_true, np.clip(heur_pd, 1e-6, 1 - 1e-6))), 4),
            "ece": round(compute_ece(y_true, heur_pd), 4),
            "ks_stat": round(compute_ks_stat(y_true, heur_pd), 4),
        },
    }


def plot_monte_carlo_pnl(out_path: Path, mc: dict) -> None:
    """Figure 3: Monte Carlo P&L distribution under LGD & analyst-efficacy uncertainty."""
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    bins = 45
    ax.hist(
        mc["heuristic"] / 1e3,
        bins=bins,
        alpha=0.50,
        color="#64748b",
        label="Heurística (P28 Binaria)",
    )
    ax.hist(
        mc["binary"] / 1e3,
        bins=bins,
        alpha=0.55,
        color="#38bdf8",
        label="Champion Binario (P7/P10)",
    )
    ax.hist(
        mc["three_way"] / 1e3,
        bins=bins,
        alpha=0.65,
        color="#10b981",
        label="Champion + 3-Way Triage (P5/P8/P9)",
    )

    s = mc["summary"]
    ax.axvline(
        s["three_way_p05_usd"] / 1e3,
        color="#ef4444",
        ls="--",
        lw=1.7,
        label=f"P5 (VaR 95%): ${s['three_way_p05_usd'] / 1e3:,.1f}k",
    )
    ax.axvline(
        s["three_way_mean_usd"] / 1e3,
        color="#34d399",
        ls="-",
        lw=2.0,
        label=f"Media 3-Way: ${s['three_way_mean_usd'] / 1e3:,.1f}k",
    )

    ax.set_title(
        f"Simulación Monte Carlo de P&L ({s['n_simulations']} escenarios: incertidumbre LGD y revisión manual)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("P&L Realizado del Portafolio Holdout (Miles de USD)")
    ax.set_ylabel("Frecuencia")
    ax.grid(True)
    ax.legend(fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_math_stats_report(
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> dict:
    """Compute statistical diagnostics, run Monte Carlo simulation, and export figures."""
    _apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_dir / "credit_applications.csv")
    _, _, test_df = repeatable_entity_split(df, entity_col="applicant_id")
    model = joblib.load(models_dir / "credit_champion_pipeline.joblib")

    y_true = test_df["default"].to_numpy(dtype=int)
    champ_pd = model.predict_proba(test_df)[:, 1]
    heur_pd = heuristic_benchmark_pd(test_df)
    median_ead = float(test_df["loan_amount_usd"].median())

    thresholds = plot_triage_frontier(
        figures_dir / "math_01_expected_value_triage_frontier.png",
        median_ead=median_ead,
    )
    stats_metrics = plot_calibration_roc_pr_ks(
        figures_dir / "math_02_calibration_roc_pr_ks.png",
        y_true=y_true,
        champ_pd=champ_pd,
        heur_pd=heur_pd,
    )
    mc = run_monte_carlo_pnl(test_df, champ_pd, heur_pd)
    plot_monte_carlo_pnl(figures_dir / "math_03_monte_carlo_pnl_sensitivity.png", mc)

    summary = {
        "holdout_n": len(test_df),
        "holdout_default_rate": round(float(y_true.mean()), 4),
        "analytical_thresholds_median_ead": thresholds,
        "statistical_metrics": stats_metrics,
        "monte_carlo_pnl": mc["summary"],
        "figures": [
            "reports/figures/math_01_expected_value_triage_frontier.png",
            "reports/figures/math_02_calibration_roc_pr_ks.png",
            "reports/figures/math_03_monte_carlo_pnl_sensitivity.png",
        ],
    }
    out_json = processed_dir / "math_stats_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(generate_math_stats_report(), indent=2))
