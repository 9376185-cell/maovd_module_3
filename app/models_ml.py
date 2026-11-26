import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestCentroid
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def set_torch_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


class BaseClusterWrapper:
    """Уніфікована обгортка для кластеризації та призначення кластера новим клієнтам."""

    def __init__(self, name: str, category: str, n_clusters: int, params: dict, description: str):
        self.name = name
        self.category = category
        self.n_clusters = n_clusters
        self.params = params
        self.description = description
        self.centroid_assigner = NearestCentroid()

    def _fit_assigner(self, X: np.ndarray, labels: np.ndarray):
        valid_mask = labels >= 0
        if np.sum(valid_mask) > 0 and len(np.unique(labels[valid_mask])) >= 2:
            self.centroid_assigner.fit(X[valid_mask], labels[valid_mask])
        else:
            self.centroid_assigner.fit(X, np.zeros(len(X), dtype=int))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.centroid_assigner.predict(X)


class KMeansClusterModel(BaseClusterWrapper):
    def __init__(self, n_clusters: int = 4, random_state: int = 42):
        super().__init__(
            name="K-Means",
            category="Традиційна",
            n_clusters=n_clusters,
            params={"n_clusters": n_clusters, "init": "k-means++", "random_state": random_state},
            description="Центроїдна кластеризація з мінімізацією внутрішньокластерної дисперсії.",
        )
        self.model = KMeans(n_clusters=n_clusters, init="k-means++", n_init=15, random_state=random_state)

    def fit(self, X: np.ndarray) -> np.ndarray:
        labels = self.model.fit_predict(X)
        self._fit_assigner(X, labels)
        return labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class DBSCANClusterModel(BaseClusterWrapper):
    def __init__(self, eps: float = 2.1, min_samples: int = 8):
        super().__init__(
            name="DBSCAN",
            category="Традиційна",
            n_clusters=4,
            params={"eps": eps, "min_samples": min_samples},
            description="Щільнісна кластеризація; автоматично виділяє ядра кластерів та шумові викиди (-1).",
        )
        self.model = DBSCAN(eps=eps, min_samples=min_samples)

    def fit(self, X: np.ndarray) -> np.ndarray:
        labels = self.model.fit_predict(X)
        unique_valid = [c for c in np.unique(labels) if c >= 0]
        self.n_clusters = max(1, len(unique_valid))
        self._fit_assigner(X, labels)
        return labels


class ConsensusClusterModel(BaseClusterWrapper):
    def __init__(self, n_clusters: int = 4, dbscan_eps: float = 2.1, random_state: int = 42):
        super().__init__(
            name="Consensus Clustering (K-Means+DBSCAN+GMM)",
            category="Ансамблева",
            n_clusters=n_clusters,
            params={"n_clusters": n_clusters, "dbscan_eps": dbscan_eps, "random_state": random_state},
            description="Побудова матриці спільної належності (Co-association Matrix) за 3 базовими алгоритмами.",
        )
        self.dbscan_eps = dbscan_eps
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        km_labels = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state).fit_predict(X)
        gmm_labels = GaussianMixture(n_components=self.n_clusters, random_state=self.random_state).fit_predict(X)
        db_labels = DBSCAN(eps=self.dbscan_eps, min_samples=8).fit_predict(X)

        co_assoc = np.zeros((N, N), dtype=float)
        for lbls in [km_labels, gmm_labels]:
            co_assoc += (lbls[:, None] == lbls[None, :]).astype(float)

        valid_db = (db_labels[:, None] == db_labels[None, :]) & (db_labels[:, None] >= 0)
        co_assoc += valid_db.astype(float)
        co_assoc /= 3.0

        dist_matrix = 1.0 - co_assoc
        agg = AgglomerativeClustering(n_clusters=self.n_clusters, metric="precomputed", linkage="average")
        labels = agg.fit_predict(dist_matrix)
        self._fit_assigner(X, labels)
        return labels


class BootstrapAggregatedClusterModel(BaseClusterWrapper):
    def __init__(self, n_clusters: int = 4, n_estimators: int = 12, sample_ratio: float = 0.8, random_state: int = 42):
        super().__init__(
            name="Bootstrap Aggregated Clustering",
            category="Ансамблева",
            n_clusters=n_clusters,
            params={"n_clusters": n_clusters, "n_estimators": n_estimators, "sample_ratio": sample_ratio},
            description="Багаторазова кластеризація на bootstrap-підвибірках із голосуванням за попарну належність.",
        )
        self.n_estimators = n_estimators
        self.sample_ratio = sample_ratio
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        N = X.shape[0]
        co_counts = np.zeros((N, N), dtype=float)
        pair_sampled = np.zeros((N, N), dtype=float)
        sub_size = int(N * self.sample_ratio)

        for b in range(self.n_estimators):
            idx = rng.choice(N, size=sub_size, replace=False)
            km = KMeans(n_clusters=self.n_clusters, n_init=5, random_state=self.random_state + b)
            sub_labels = km.fit_predict(X[idx])

            same = (sub_labels[:, None] == sub_labels[None, :]).astype(float)
            co_counts[np.ix_(idx, idx)] += same
            pair_sampled[np.ix_(idx, idx)] += 1.0

        co_prob = np.divide(co_counts, np.maximum(pair_sampled, 1.0))
        np.fill_diagonal(co_prob, 1.0)
        dist_matrix = 1.0 - co_prob

        agg = AgglomerativeClustering(n_clusters=self.n_clusters, metric="precomputed", linkage="average")
        labels = agg.fit_predict(dist_matrix)
        self._fit_assigner(X, labels)
        return labels


class TabularAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


class AutoencoderKMeansModel(BaseClusterWrapper):
    def __init__(self, n_clusters: int = 4, latent_dim: int = 4, epochs: int = 35, random_state: int = 42):
        super().__init__(
            name="Autoencoder + K-Means",
            category="Нейромережева",
            n_clusters=n_clusters,
            params={"n_clusters": n_clusters, "latent_dim": latent_dim, "epochs": epochs, "optimizer": "Adam"},
            description="Стиснення ознак глибоким автоенкодером (MSE + Adam) із кластеризацією латентного простору.",
        )
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.random_state = random_state
        self.ae = None
        self.kmeans = KMeans(n_clusters=n_clusters, n_init=15, random_state=random_state)

    def _encode(self, X: np.ndarray) -> np.ndarray:
        self.ae.eval()
        with torch.no_grad():
            tensor_x = torch.tensor(X, dtype=torch.float32)
            _, z = self.ae(tensor_x)
        return z.numpy()

    def fit(self, X: np.ndarray) -> np.ndarray:
        set_torch_seed(self.random_state)
        self.ae = TabularAutoencoder(input_dim=X.shape[1], latent_dim=self.latent_dim)
        optimizer = torch.optim.Adam(self.ae.parameters(), lr=0.008)
        criterion = nn.MSELoss()

        loader = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32)), batch_size=64, shuffle=True)
        self.ae.train()
        for _ in range(self.epochs):
            for (batch_x,) in loader:
                optimizer.zero_grad()
                x_hat, _ = self.ae(batch_x)
                loss = criterion(x_hat, batch_x)
                loss.backward()
                optimizer.step()

        Z = self._encode(X)
        labels = self.kmeans.fit_predict(Z)
        self._fit_assigner(X, labels)
        return labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = self._encode(X)
        return self.kmeans.predict(Z)


class DeepEmbeddedClusteringModel(BaseClusterWrapper):
    def __init__(self, n_clusters: int = 4, latent_dim: int = 4, epochs: int = 30, random_state: int = 42):
        super().__init__(
            name="Deep Embedded Clustering (DEC)",
            category="Нейромережева",
            n_clusters=n_clusters,
            params={"n_clusters": n_clusters, "latent_dim": latent_dim, "epochs": epochs, "loss": "KL-Divergence + MSE"},
            description="Спільна оптимізація латентного простору автоенкодера та центрів кластерів за KL-дивергенцією.",
        )
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.random_state = random_state
        self.ae = None
        self.cluster_centers = None

    @staticmethod
    def _soft_assignment(z: torch.Tensor, centers: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        dist_sq = torch.sum((z.unsqueeze(1) - centers.unsqueeze(0)) ** 2, dim=2)
        q = 1.0 / (1.0 + dist_sq / alpha)
        q = q ** ((alpha + 1.0) / 2.0)
        q = q / torch.sum(q, dim=1, keepdim=True)
        return q

    @staticmethod
    def _target_distribution(q: torch.Tensor) -> torch.Tensor:
        weight = (q ** 2) / torch.sum(q, dim=0, keepdim=True)
        return weight / torch.sum(weight, dim=1, keepdim=True)

    def fit(self, X: np.ndarray) -> np.ndarray:
        set_torch_seed(self.random_state)
        self.ae = TabularAutoencoder(input_dim=X.shape[1], latent_dim=self.latent_dim)
        optimizer = torch.optim.Adam(self.ae.parameters(), lr=0.008)
        mse = nn.MSELoss()

        X_tensor = torch.tensor(X, dtype=torch.float32)
        loader = DataLoader(TensorDataset(X_tensor), batch_size=64, shuffle=True)

        self.ae.train()
        for _ in range(max(15, self.epochs // 2)):
            for (batch_x,) in loader:
                optimizer.zero_grad()
                x_hat, _ = self.ae(batch_x)
                loss = mse(x_hat, batch_x)
                loss.backward()
                optimizer.step()

        self.ae.eval()
        with torch.no_grad():
            _, z_init = self.ae(X_tensor)
        km = KMeans(n_clusters=self.n_clusters, n_init=15, random_state=self.random_state).fit(z_init.numpy())
        self.cluster_centers = nn.Parameter(torch.tensor(km.cluster_centers_, dtype=torch.float32))

        dec_optimizer = torch.optim.Adam(list(self.ae.parameters()) + [self.cluster_centers], lr=0.004)
        kl_loss = nn.KLDivLoss(reduction="batchmean")

        for _ in range(max(15, self.epochs // 2)):
            self.ae.eval()
            with torch.no_grad():
                _, z_all = self.ae(X_tensor)
                q_all = self._soft_assignment(z_all, self.cluster_centers)
                p_all = self._target_distribution(q_all)

            self.ae.train()
            dec_optimizer.zero_grad()
            x_hat, z_curr = self.ae(X_tensor)
            q_curr = self._soft_assignment(z_curr, self.cluster_centers)
            loss = kl_loss(torch.log(q_curr + 1e-10), p_all) + 0.2 * mse(x_hat, X_tensor)
            loss.backward()
            dec_optimizer.step()

        labels = self.predict(X)
        self._fit_assigner(X, labels)
        return labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.ae.eval()
        with torch.no_grad():
            _, z = self.ae(torch.tensor(X, dtype=torch.float32))
            q = self._soft_assignment(z, self.cluster_centers)
        return torch.argmax(q, dim=1).numpy()


def build_all_six_models(n_clusters: int = 4, dbscan_eps: float = 2.1, latent_dim: int = 4, epochs: int = 30, random_state: int = 42):
    return {
        "kmeans": KMeansClusterModel(n_clusters=n_clusters, random_state=random_state),
        "dbscan": DBSCANClusterModel(eps=dbscan_eps, min_samples=8),
        "consensus": ConsensusClusterModel(n_clusters=n_clusters, dbscan_eps=dbscan_eps, random_state=random_state),
        "bootstrap": BootstrapAggregatedClusterModel(n_clusters=n_clusters, n_estimators=12, random_state=random_state),
        "ae_kmeans": AutoencoderKMeansModel(n_clusters=n_clusters, latent_dim=latent_dim, epochs=epochs, random_state=random_state),
        "dec": DeepEmbeddedClusteringModel(n_clusters=n_clusters, latent_dim=latent_dim, epochs=epochs, random_state=random_state),
    }