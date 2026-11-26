import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def generate_all_visualizations(
    X_test_scaled: np.ndarray,
    models_predictions: dict[str, np.ndarray],
    metrics_table: list[dict],
    best_profiles: dict,
    k_range_results: list[dict],
    output_dir: str = "static/plots",
) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_test_scaled)
    var_ratio = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()
    cmap = plt.get_cmap("tab10")

    for idx, (model_key, info) in enumerate(models_predictions.items()):
        ax = axes[idx]
        lbls = info["test_labels"]
        for cid in sorted(np.unique(lbls)):
            mask = lbls == cid
            color = "#6b7280" if cid == -1 else cmap(int(cid) % 10)
            label_name = "Шум (-1)" if cid == -1 else f"Кластер {cid}"
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], s=26, alpha=0.8, color=color, label=label_name)
        ax.set_title(f"{info['name']}\n({info['category']})", fontsize=10, fontweight="bold")
        ax.set_xlabel(f"PC1 ({var_ratio[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({var_ratio[1]:.1f}%)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.5, loc="best")

    plt.tight_layout()
    pca_path = os.path.join(output_dir, "pca_clusters_6models.png")
    plt.savefig(pca_path, dpi=150)
    plt.close()

    names = [row["name"] for row in metrics_table]
    sil_vals = [row["test_metrics"]["silhouette"] for row in metrics_table]
    db_vals = [min(row["test_metrics"]["davies_bouldin"], 5.0) for row in metrics_table]
    ch_vals = [row["test_metrics"]["calinski_harabasz"] for row in metrics_table]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    y_pos = np.arange(len(names))

    axes[0].barh(y_pos, sil_vals, color="#2563eb")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_title("Silhouette Score (вище = краще)")
    axes[0].grid(True, axis="x", linestyle=":", alpha=0.5)

    axes[1].barh(y_pos, db_vals, color="#f59e0b")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(names))
    axes[1].invert_yaxis()
    axes[1].set_title("Davies-Bouldin Index (нижче = краще)")
    axes[1].grid(True, axis="x", linestyle=":", alpha=0.5)

    axes[2].barh(y_pos, ch_vals, color="#10b981")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([""] * len(names))
    axes[2].invert_yaxis()
    axes[2].set_title("Calinski-Harabasz Index (вище = краще)")
    axes[2].grid(True, axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    metrics_path = os.path.join(output_dir, "metrics_comparison.png")
    plt.savefig(metrics_path, dpi=150)
    plt.close()

    valid_cids = [cid for cid in sorted(best_profiles.keys()) if cid >= 0]
    if valid_cids:
        prof_df = pd.DataFrame({f"Кластер {cid}": best_profiles[cid]["means"] for cid in valid_cids}).T
        norm_df = (prof_df - prof_df.min()) / (prof_df.max() - prof_df.min() + 1e-9)

        fig, ax = plt.subplots(figsize=(12, 4.5))
        im = ax.imshow(norm_df.values, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(np.arange(len(norm_df.columns)))
        ax.set_xticklabels(norm_df.columns, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(norm_df.index)))
        ax.set_yticklabels(norm_df.index, fontsize=9.5)
        ax.set_title("Профілі фінансової активності сегментів (нормалізовані середні)", fontweight="bold")
        plt.colorbar(im, ax=ax, label="Відносний рівень [0..1]")
        plt.tight_layout()
        profiles_path = os.path.join(output_dir, "cluster_profiles_heatmap.png")
        plt.savefig(profiles_path, dpi=150)
        plt.close()
    else:
        profiles_path = metrics_path

    ks = [r["k"] for r in k_range_results]
    sils = [r["silhouette"] for r in k_range_results]
    inertias = [r["inertia"] for r in k_range_results]

    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(ks, inertias, "o-", color="#2563eb", linewidth=2, label="Inertia (WCSS)")
    ax1.set_xlabel("Кількість кластерів k")
    ax1.set_ylabel("Inertia (WCSS)", color="#2563eb")
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(ks, sils, "s--", color="#dc2626", linewidth=2, label="Silhouette Score")
    ax2.set_ylabel("Silhouette Score", color="#dc2626")
    plt.title("Вибір оптимальної кількості кластерів (Метод ліктя та Silhouette)")
    plt.tight_layout()
    k_range_path = os.path.join(output_dir, "k_selection_analysis.png")
    plt.savefig(k_range_path, dpi=150)
    plt.close()

    return {
        "pca_plot": "/static/plots/pca_clusters_6models.png",
        "metrics_plot": "/static/plots/metrics_comparison.png",
        "profiles_plot": "/static/plots/cluster_profiles_heatmap.png",
        "k_range_plot": "/static/plots/k_selection_analysis.png",
    }