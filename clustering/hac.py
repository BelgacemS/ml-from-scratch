import numpy as np


def _distance_linkage(cluster_a, cluster_b, X, linkage):

    XA = X[cluster_a]
    XB = X[cluster_b]

    if linkage == "single":
        return float(np.min(np.linalg.norm(XA[:, None, :] - XB[None, :, :], axis=2)))

    if linkage == "complete":
        return float(np.max(np.linalg.norm(XA[:, None, :] - XB[None, :, :], axis=2)))

    if linkage == "average":
        return float(np.mean(np.linalg.norm(XA[:, None, :] - XB[None, :, :], axis=2)))

    if linkage == "centroid":
        ca = XA.mean(axis=0)
        cb = XB.mean(axis=0)

        return float(np.linalg.norm(ca - cb))

    raise ValueError("linkage doit être single/complete/average/centroid")


class HAC:
    """
    Clustering hiérarchique ascendant
    Produit une liste de fusions : tuples (i, j, dist, taille)
    """

    def __init__(self, linkage="single"):

        self.linkage = linkage
        self.merges_ = None  # liste des fusions

    def fit(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("HAC.fit : X doit être une matrice (n, d)")

        n = len(X)

        if n == 0:

            self.merges_ = []
            return self

        clusters = {i: [i] for i in range(n)}
        merges = []

        next_id = n

        while len(clusters) > 1:

            keys = list(clusters.keys())
            best_pair = None
            best_dist = float("inf")

            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):

                    ci, cj = keys[i], keys[j]
                    dist = _distance_linkage(clusters[ci], clusters[cj], X, self.linkage)

                    if dist < best_dist:
                        best_dist = dist
                        best_pair = (ci, cj)

            a, b = best_pair
            taille = len(clusters[a]) + len(clusters[b])
            merges.append((a, b, best_dist, taille))

            # fusion
            clusters[next_id] = clusters[a] + clusters[b]
            del clusters[a]
            del clusters[b]
            next_id += 1

        self.merges_ = merges
        
        return self


