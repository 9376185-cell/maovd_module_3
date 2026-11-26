import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.cluster import KMeans


def evaluate_clustering_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    """
    Обчислює Silhouette Score, Davies-Bouldin Index та Calinski-Harabasz Index.
    Для DBSCAN виключає шумові точки (-1) при розрахунку геометричних індексів.
    """
    noise_count = int(np.sum(labels == -1))
    valid_mask = labels >= 0
    X_valid = X[valid_mask]
    labels_valid = labels[valid_mask]

    unique_clusters = np.unique(labels_valid)
    n_found = int(len(unique_clusters))

    if n_found < 2 or len(X_valid) <= n_found:
        return {
            "n_clusters_found": n_found,
            "noise_points": noise_count,
            "silhouette": -1.0,
            "davies_bouldin": 99.0,
            "calinski_harabasz": 0.0,
        }

    sil = float(silhouette_score(X_valid, labels_valid))
    db = float(davies_bouldin_score(X_valid, labels_valid))
    ch = float(calinski_harabasz_score(X_valid, labels_valid))

    return {
        "n_clusters_found": n_found,
        "noise_points": noise_count,
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
    }


def analyze_k_range_elbow_silhouette(X: np.ndarray, k_min: int = 2, k_max: int = 8, random_state: int = 42) -> list[dict]:
    """Досліджує оптимальну кількість кластерів у діапазоні k = 2..8."""
    results = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        lbls = km.fit_predict(X)
        m = evaluate_clustering_metrics(X, lbls)
        results.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": m["silhouette"],
                "davies_bouldin": m["davies_bouldin"],
                "calinski_harabasz": m["calinski_harabasz"],
            }
        )
    return results


def build_cluster_profiles(X_raw_df: pd.DataFrame, labels: np.ndarray) -> dict:
    """
    Автоматично визначає бізнес-назву та опис кожного кластера
    на основі фактичних середніх характеристик сегмента (без задання наперед).
    """
    df = X_raw_df.copy()
    df["CLUSTER"] = labels

    global_means = X_raw_df.mean()
    profiles = {}

    for cid in sorted(df["CLUSTER"].unique()):
        sub = df[df["CLUSTER"] == cid]
        count = int(len(sub))
        share = round(100.0 * count / len(df), 1)

        if cid == -1:
            profiles[int(cid)] = {
                "cluster_id": -1,
                "title": "Аномальні / шумові клієнти (Outliers)",
                "count": count,
                "share": share,
                "description": "Клієнти з нетиповою фінансовою активністю, виявлені алгоритмом DBSCAN.",
                "means": sub.drop(columns=["CLUSTER"]).mean().round(2).to_dict(),
            }
            continue

        c_mean = sub.drop(columns=["CLUSTER"]).mean()

        high_balance = c_mean["BALANCE"] > global_means["BALANCE"] * 1.25
        high_cash = c_mean["CASH_ADVANCE"] > global_means["CASH_ADVANCE"] * 1.35
        high_freq = c_mean["PURCHASES_FREQUENCY"] > 0.65
        high_purchases = c_mean["PURCHASES"] > global_means["PURCHASES"] * 1.35

        if high_purchases and high_freq and not high_cash:
            title = "Преміальні активні покупці"
            desc = "Високий обсяг і частота покупок, великий кредитний ліміт та висока частка повного погашення."
        elif high_balance and high_cash:
            title = "Клієнти з високим залишком заборгованості та зняттям готівки"
            desc = "Значний баланс заборгованості, часте використання кредитних коштів у готівковій формі."
        elif high_freq:
            title = "Активні регулярні користувачі"
            desc = "Висока частота безготівкових покупок у розстрочку та одноразових оплат при помірному балансі."
        else:
            title = "Клієнти з низькою або нерегулярною активністю"
            desc = "Невеликий залишок на рахунку, низька частота операцій і мінімальні обсяги платежів."

        profiles[int(cid)] = {
            "cluster_id": int(cid),
            "title": title,
            "count": count,
            "share": share,
            "description": desc,
            "means": c_mean.round(2).to_dict(),
        }

    return profiles