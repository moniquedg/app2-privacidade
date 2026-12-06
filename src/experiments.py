import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

from src.naive_bayes import CategoricalNaiveBayes, DPNaiveBayes


def run_experiments(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_cols: list,
    categories_per_feature: dict,
    epsilons: list = None,
    n_runs: int = 30,
    results_dir: str = "results",
):
    """
    Avalia o Baseline e o DPNaiveBayes variando epsilon com n_runs repetições.
    Salva tabela resumo e gráficos de trade-off privacidade-utilidade.
    """
    os.makedirs(results_dir, exist_ok=True)

    if epsilons is None:
        epsilons = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]

    # 1. avaliação do Baseline (determinístico)
    baseline = CategoricalNaiveBayes(categories_per_feature, feature_cols, alpha=1.0)
    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)

    base_acc = accuracy_score(y_test, y_pred_base)
    base_f1 = f1_score(y_test, y_pred_base)

    print(f"\n[BASELINE] Acurácia: {base_acc:.4f} | F1-Score: {base_f1:.4f}")
    print("-" * 65)

    # 2. avaliação do Modelo Privado (estocástico: n_runs repetições por epsilon)
    records = []
    for eps in epsilons:
        accs = []
        f1s = []

        for run in range(n_runs):
            dp_model = DPNaiveBayes(
                categories_per_feature=categories_per_feature,
                feature_cols=feature_cols,
                epsilon=eps,
                alpha=1.0,
                random_state=1000 * run + int(eps * 100),
            )
            dp_model.fit(X_train, y_train)
            y_pred_dp = dp_model.predict(X_test)

            accs.append(accuracy_score(y_test, y_pred_dp))
            f1s.append(f1_score(y_test, y_pred_dp))

        acc_mean, acc_std = np.mean(accs), np.std(accs)
        f1_mean, f1_std = np.mean(f1s), np.std(f1s)

        records.append(
            {
                "epsilon": eps,
                "acc_mean": acc_mean,
                "acc_std": acc_std,
                "f1_mean": f1_mean,
                "f1_std": f1_std,
                "baseline_acc": base_acc,
                "baseline_f1": base_f1,
            }
        )

        print(
            f"eps = {eps:<5} | Acurácia: {acc_mean:.4f} ± {acc_std:.4f} | "
            f"F1-Score: {f1_mean:.4f} ± {f1_std:.4f}"
        )

    results_df = pd.DataFrame(records)
    csv_out = os.path.join(results_dir, "metrics_summary.csv")
    results_df.to_csv(csv_out, index=False)
    print(f"\nTabela de resultados salva em: {csv_out}")

    # 3. geração dos gráficos comparativos
    _plot_tradeoff(results_df, results_dir)

    return results_df


def _plot_tradeoff(df: pd.DataFrame, results_dir: str):
    """Plota curvas de Acurácia e F1-Score vs. Epsilon com barras de erro."""
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # gráfico 1: acurácia
    axes[0].errorbar(
        df["epsilon"],
        df["acc_mean"],
        yerr=df["acc_std"],
        fmt="-o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=1.5,
        capsize=4,
        label="DP-Naive Bayes (Média ± DP)",
    )
    axes[0].axhline(
        y=df["baseline_acc"].iloc[0],
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Baseline ({df['baseline_acc'].iloc[0]:.4f})",
    )
    axes[0].set_xscale("log")
    axes[0].set_xticks(df["epsilon"])
    axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[0].set_xlabel("Orçamento de Privacidade (ε) [escala log]")
    axes[0].set_ylabel("Acurácia no Teste")
    axes[0].set_title("Trade-off Privacidade vs. Acurácia")
    axes[0].legend(loc="lower right")

    # gráfico 2: F1-Score
    axes[1].errorbar(
        df["epsilon"],
        df["f1_mean"],
        yerr=df["f1_std"],
        fmt="-s",
        color="#2ca02c",
        ecolor="#2ca02c",
        elinewidth=1.5,
        capsize=4,
        label="DP-Naive Bayes (Média ± DP)",
    )
    axes[1].axhline(
        y=df["baseline_f1"].iloc[0],
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Baseline ({df['baseline_f1'].iloc[0]:.4f})",
    )
    axes[1].set_xscale("log")
    axes[1].set_xticks(df["epsilon"])
    axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[1].set_xlabel("Orçamento de Privacidade (ε) [escala log]")
    axes[1].set_ylabel("F1-Score no Teste")
    axes[1].set_title("Trade-off Privacidade vs. F1-Score")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    fig_path = os.path.join(results_dir, "privacy_utility_tradeoff.png")
    plt.savefig(fig_path)
    plt.close(fig)
    print(f"Gráfico salvo em: {fig_path}")