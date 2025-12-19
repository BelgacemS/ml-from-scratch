import numpy as np
import matplotlib.pyplot as plt


# --- Metrics ---


def accuracy(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("accuracy: y_true et y_pred doivent avoir la même forme")

    if y_true.size == 0:
        return 0.0

    return float(np.mean(y_true == y_pred))


def precision_recall_f1(y_true, y_pred):

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    precision = tp / (tp + fp + 1e-12)
    rappel = tp / (tp + fn + 1e-12)

    f1 = 2 * precision * rappel / (precision + rappel + 1e-12)

    return float(precision), float(rappel), float(f1)


# --- Entropy / discretization / sampling ---


def entropie(y):

    y = np.asarray(y)

    if y.size == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()

    return float(-np.sum(p * np.log2(p + 1e-12)))


def classe_majoritaire(y):

    y = np.asarray(y)

    if y.size == 0:
        return None

    valeurs, comptes = np.unique(y, return_counts=True)

    return valeurs[np.argmax(comptes)]


def _meilleur_seuil_num(x_col, y):

    uniq = np.unique(x_col)

    if uniq.size <= 1:

        return None, float("inf")

    seuils = (uniq[:-1] + uniq[1:]) / 2.0
    best_H = float("inf")
    best_t = None
    n = len(y)

    for t in seuils:

        mask = x_col <= t
        y_inf, y_sup = y[mask], y[~mask]

        if len(y_inf) == 0 or len(y_sup) == 0:
            continue

        H = (len(y_inf) / n) * entropie(y_inf) + (len(y_sup) / n) * entropie(y_sup)

        if H < best_H:

            best_H = H
            best_t = t

    return best_t, best_H


def discretise(X, y, i):

    X = np.asarray(X)
    y = np.asarray(y)
    t, H = _meilleur_seuil_num(X[:, i], y)

    return (t, H), None


def partitionne(X, y, i, seuil):

    X = np.asarray(X)
    y = np.asarray(y)

    mask = X[:, i] <= seuil

    return (X[mask], y[mask]), (X[~mask], y[~mask])


def echantillonLS(data, n, avec_remise=True, seed=0):

    X, y = data
    X = np.asarray(X)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)

    if avec_remise:
        idx = rng.integers(0, len(y), size=n)
    else:
        idx = rng.choice(len(y), size=min(n, len(y)), replace=False)

    return X[idx], y[idx]


# --- Data generation ---


def genere_points_uniform(n, dim=2, low=0.0, high=1.0, seed=0):
    """Génère des points uniformes: renvoie X (pas de labels)"""

    rng = np.random.default_rng(seed)
    X = rng.uniform(low, high, size=(n, dim))

    return X


def genere_points_gaussien(n, dim=2, mean=0.0, std=1.0, seed=0):
    """Génère des points gaussiens: renvoie X (pas de labels)"""

    rng = np.random.default_rng(seed)
    X = rng.normal(loc=mean, scale=std, size=(n, dim))

    return X


def genere_dataset_xor(n, var=0.2, seed=0):
    """
    Dataset XOR (2D), non linéairement séparable

    - n   : nombre total de points
    - var : variance (diagonale) des gaussiennes

    Retourne (X, y) avec y dans {0,1}
    """
    rng = np.random.default_rng(seed)
    cov = np.array([[var, 0.0], [0.0, var]], dtype=float)

    # Répartition sur 4 nuages (quadrants)
    n4 = n // 4
    reste = n - 4 * n4
    tailles = [n4, n4, n4, n4]
    for i in range(reste):
        tailles[i] += 1

    # y=0 sur (-1,-1) et (1,1), y=1 sur (-1,1) et (1,-1)
    mean00 = np.array([-1.0, -1.0])
    mean11 = np.array([1.0, 1.0])
    mean01 = np.array([-1.0, 1.0])
    mean10 = np.array([1.0, -1.0])

    X0 = np.vstack(
        [
            rng.multivariate_normal(mean00, cov, size=tailles[0]),
            rng.multivariate_normal(mean11, cov, size=tailles[1]),
        ]
    )
    X1 = np.vstack(
        [
            rng.multivariate_normal(mean01, cov, size=tailles[2]),
            rng.multivariate_normal(mean10, cov, size=tailles[3]),
        ]
    )

    X = np.vstack([X0, X1])
    y = np.array([0] * len(X0) + [1] * len(X1), dtype=int)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def genere_dataset_xor_par_nuage(n_par_nuage, var=0.2, seed=0):
    """
    Variante XOR: n_par_nuage points par nuage (au total 4*n_par_nuage points).

    Retourne (X, y) avec y dans {0,1}.
    """
    return _genere_dataset_xor_par_nuage_impl(n_par_nuage=n_par_nuage, var=var, seed=seed)


def _genere_dataset_xor_par_nuage_impl(n_par_nuage, var=0.2, seed=0):
    """Implémentation interne: 4*n_par_nuage points au total."""
    rng = np.random.default_rng(seed)
    cov = np.array([[var, 0.0], [0.0, var]], dtype=float)

    # diagonales différentes
    mean00 = np.array([-1.0, -1.0])
    mean11 = np.array([1.0, 1.0])
    mean01 = np.array([-1.0, 1.0])
    mean10 = np.array([1.0, -1.0])

    X0 = np.vstack(
        [
            rng.multivariate_normal(mean00, cov, size=n_par_nuage),
            rng.multivariate_normal(mean11, cov, size=n_par_nuage),
        ]
    )
    X1 = np.vstack(
        [
            rng.multivariate_normal(mean01, cov, size=n_par_nuage),
            rng.multivariate_normal(mean10, cov, size=n_par_nuage),
        ]
    )

    X = np.vstack([X0, X1])
    y = np.array([0] * (2 * n_par_nuage) + [1] * (2 * n_par_nuage), dtype=int)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def min_max_scale(X, feature_range=(0.0, 1.0)):

    X = np.asarray(X, dtype=float)

    min_val, max_val = feature_range
    xmin = X.min(axis=0)
    xmax = X.max(axis=0)

    denom = np.where(xmax - xmin == 0, 1.0, xmax - xmin)
    Xn = (X - xmin) / denom

    return Xn * (max_val - min_val) + min_val


# --- Simple split ---


def train_test_split(X, y, test_size=0.2, seed=42, shuffle=True):

    X = np.asarray(X)
    y = np.asarray(y)

    n = len(y)
    if n < 2:
        raise ValueError("train_test_split: il faut au moins 2 exemples")

    if not (0.0 < float(test_size) < 1.0):
        raise ValueError("train_test_split: test_size doit être dans (0,1)")

    if len(X) != n:
        raise ValueError("train_test_split: X et y doivent avoir la même longueur")

    indices = np.arange(n)

    if shuffle:

        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    n_test = int(round(n * test_size))
    n_test = max(1, min(n - 1, n_test))
    idx_test = indices[:n_test]
    idx_train = indices[n_test:]
    
    return X[idx_train], X[idx_test], y[idx_train], y[idx_test]


# --- Datasets ---


def genere_dataset_uniform_binaire(n_par_classe, dim, binf=-1.0, bsup=1.0, seed=0):
    """
    Dataset binaire uniforme

    - n_par_classe : nombre d'exemples par classe
    - dim          : dimension
    - valeurs dans [binf, bsup]

    Retourne (X, y) avec y dans {0,1}
    """

    return genere_dataset_uniform(d=dim, nc=n_par_classe, binf=binf, bsup=bsup, seed=seed)


def genere_dataset_gaussian_binaire(
    n_par_classe,
    centre_positif,
    sigma_positif,
    centre_negatif,
    sigma_negatif,
    seed=0,
):
    """
    Dataset binaire gaussien

    - n_par_classe  : nombre d'exemples par classe
    - classe 0      : N(centre_negatif, sigma_negatif)
    - classe 1      : N(centre_positif, sigma_positif)

    Retourne (X, y) avec y dans {0,1}
    """
    return genere_dataset_gaussian(
        positive_center=centre_positif,
        positive_sigma=sigma_positif,
        negative_center=centre_negatif,
        negative_sigma=sigma_negatif,
        nc=n_par_classe,
        seed=seed,
    )


def genere_dataset_xor_total(n_total, var=0.2, seed=0):
    """XOR avec n_total points au total (labels {0,1})"""
    return genere_dataset_xor(n=n_total, var=var, seed=seed)


def genere_dataset_xor_binaire(n_par_nuage, var=0.2, seed=0):
    """XOR avec n_par_nuage points par nuage (4*n points au total)"""
    return genere_dataset_xor_par_nuage(n_par_nuage=n_par_nuage, var=var, seed=seed)


def genere_dataset_uniform(d, nc, binf=-1.0, bsup=1.0, seed=0):
    """
    Génère un dataset uniforme et des labels binaires

    - d  : dimension
    - nc : nombre d'exemples par classe
    - valeurs dans [binf, bsup]

    Retourne (X, y) avec y dans {0,1}
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(binf, bsup, size=(2 * nc, d))
    y = np.array([0] * nc + [1] * nc, dtype=int)
    return X, y


def genere_dataset_gaussian(
    positive_center,
    positive_sigma,
    negative_center,
    negative_sigma,
    nc,
    seed=0,
):
    """
    Génère un dataset gaussien binaire

    Retourne (X, y) avec :
    - classe 0 : N(negative_center, negative_sigma)
    - classe 1 : N(positive_center, positive_sigma)
    - y dans {0,1}
    """

    rng = np.random.default_rng(seed)
    X0 = rng.multivariate_normal(negative_center, negative_sigma, size=nc)
    X1 = rng.multivariate_normal(positive_center, positive_sigma, size=nc)
    X = np.vstack([X0, X1])
    y = np.array([0] * nc + [1] * nc, dtype=int)

    return X, y

# --- Visualisation (matplotlib) ---


def plot2DSet(X, y, nom_dataset="Dataset", avec_grid=False):
    """
    Affiche un dataset 2D
    - rouge : classe 0
    - bleu  : classe 1
    """


    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int).reshape(-1)

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("plot2DSet : X doit être une matrice de forme (n, 2)")

    if len(y) != len(X):
        raise ValueError("plot2DSet : X et y doivent avoir la même longueur")

    # supporte {-1,+1} aussi, au cas où
    if set(np.unique(y)).issubset({-1, 1}):
        y = (y == 1).astype(int)

    X0 = X[y == 0]
    X1 = X[y == 1]

    plt.scatter(X0[:, 0], X0[:, 1], marker="x", color="red", label="Classe 0")
    plt.scatter(X1[:, 0], X1[:, 1], marker="o", color="blue", label="Classe 1")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(nom_dataset)
    plt.legend()
    plt.grid(bool(avec_grid))
    plt.show()


def plot_frontiere(X, y, classifier, step=30):
    """
    Affiche une frontière de décision (2D) associée à un classifieur

    Remarque: 'step' contrôle la résolution (plus grand => plus précis)
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int).reshape(-1)

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("plot_frontiere: X doit être une matrice de forme (n, 2)")

    mmax = X.max(axis=0)
    mmin = X.min(axis=0)

    x1grid, x2grid = np.meshgrid(
        np.linspace(mmin[0], mmax[0], int(step)),
        np.linspace(mmin[1], mmax[1], int(step)),
    )
    grid = np.hstack((x1grid.reshape(-1, 1), x2grid.reshape(-1, 1)))


    try:
        res = classifier.predict(grid)
        res = np.asarray(res).reshape(-1)

    except Exception:

        preds = []

        for i in range(len(grid)):

            try:
                pi = classifier.predict(grid[i : i + 1])
                pi = np.asarray(pi).reshape(-1)[0]
            except Exception:

                pi = classifier.predict(grid[i])
            preds.append(pi)

        res = np.asarray(preds).reshape(-1)

    if set(np.unique(res)).issubset({-1, 1}):
        res = (res == 1).astype(int)

    res = res.reshape(x1grid.shape)
    plt.contourf(x1grid, x2grid, res, colors=["darksalmon", "skyblue"], levels=[-0.5, 0.5, 1.5])

