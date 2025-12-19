import numpy as np


def inertie(X, centroids, labels):

    X = np.asarray(X, dtype=float)
    centroids = np.asarray(centroids, dtype=float)
    
    dists = np.linalg.norm(X - centroids[labels], axis=1)

    return float(np.sum(dists * dists))


class KMeans:
    """
    k-means simple :
    - init aléatoire des centroïdes parmi les points
    - alternance affectation / mise à jour
    - arrêt sur inertie < eps ou itérations max
    """

    def __init__(self, k, max_iter=100, eps=1e-4, seed=0):

        self.k = int(k)
        self.max_iter = int(max_iter)
        self.eps = float(eps)
        self.seed = int(seed)
        self.centroids_ = None
        self.labels_ = None

    def _init_centroids(self, X):

        rng = np.random.default_rng(self.seed)

        if self.k > len(X):
            raise ValueError("KMeans: k ne peut pas être > au nombre de points")

        idx = rng.choice(len(X), size=self.k, replace=False)

        return X[idx]

    def fit(self, X):

        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("KMeans.fit: X doit être une matrice (n, d)")

        if len(X) == 0:
            raise ValueError("KMeans.fit: X est vide")

        if self.k <= 0:
            raise ValueError("KMeans: k doit être >= 1")

        if self.max_iter <= 0:
            raise ValueError("KMeans: max_iter doit être >= 1")

        centroids = self._init_centroids(X)

        for _ in range(self.max_iter):
            # affectation
            dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

            # mise à jour
            new_centroids = []

            for j in range(self.k):

                pts = X[labels == j]

                if len(pts) == 0:
                    new_centroids.append(centroids[j])

                else:
                    new_centroids.append(pts.mean(axis=0))

            new_centroids = np.asarray(new_centroids)

            if np.linalg.norm(new_centroids - centroids) < self.eps:

                centroids = new_centroids
                break

            centroids = new_centroids

        self.centroids_ = centroids
        self.labels_ = labels

        return self

    def predict(self, X):

        if self.centroids_ is None:
            raise ValueError("KMeans non entraîné faire fit() avant predict()")

        X = np.asarray(X, dtype=float)
        dists = np.linalg.norm(X[:, None, :] - self.centroids_[None, :, :], axis=2)

        return np.argmin(dists, axis=1)


