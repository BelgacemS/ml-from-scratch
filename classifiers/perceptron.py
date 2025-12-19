# classifiers/perceptron.py
import numpy as np
from utils import accuracy
from classifiers.core import Classifier


class Perceptron(Classifier):
    """Perceptron de Rosenblatt (binaire) y dans {0,1} ou {-1,+1}"""

    def __init__(
        self,
        taux_apprentissage=1.0,
        iterations_max=50,
        avec_biais=True,
        eps=0.0,
        melanger=True,
        seed=42,
    ):
        self.taux_apprentissage = float(taux_apprentissage)
        self.iterations_max = int(iterations_max)
        self.avec_biais = bool(avec_biais)
        self.melanger = bool(melanger)
        self.eps = float(eps)
        self.seed = int(seed)

        self.poids_ = None
        self.biais_ = 0.0

        self.rng_ = np.random.default_rng(self.seed)

    def _vers_plus_moins_un(self, y):
        """Convertit y de {0,1} vers {-1,+1} si besoin"""

        y = np.asarray(y).astype(int)
        valeurs = set(np.unique(y).tolist())

        if valeurs.issubset({0, 1}):
            return np.where(y == 1, 1, -1)

        if valeurs.issubset({-1, 1}):
            return y

        raise ValueError("y doit être dans {0,1} ou {-1,+1}")

    def train(self, X, y):

        X = np.asarray(X, dtype=float)
        y_pm = self._vers_plus_moins_un(y)

        nb_exemples, nb_features = X.shape

        # Initialisation
        self.poids_ = np.zeros(nb_features, dtype=float)
        self.biais_ = 0.0

        for _ in range(self.iterations_max):
            # shuffle des indices si demandé

            indices = np.arange(nb_exemples)
            if self.melanger:
                self.rng_.shuffle(indices)

            nb_erreurs = 0
            total_update_sq = 0.0

            for i in indices:

                x_i = X[i]
                y_i = y_pm[i]

                score = float(np.dot(self.poids_, x_i) + (self.biais_ if self.avec_biais else 0.0))
                prediction_pm = 1 if score >= 0 else -1

                # Mise à jour si erreur
                if prediction_pm != y_i:

                    delta = self.taux_apprentissage * y_i
                    dw = delta * x_i
                    self.poids_ += dw

                    if self.avec_biais:
                        self.biais_ += delta

                    nb_erreurs += 1
                    total_update_sq += float(np.dot(dw, dw) + (delta * delta if self.avec_biais else 0.0))

            # Arrêts
            if nb_erreurs == 0:
                break
            
            if self.eps > 0.0 and np.sqrt(total_update_sq) < self.eps:
                break

        return self

    def decision_function(self, X):
        """Retourne le score (w.x + b) sans seuil"""

        if self.poids_ is None:
            raise ValueError("Perceptron non entraîné faire train() avant decision_function()")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        return X @ self.poids_ + (self.biais_ if self.avec_biais else 0.0)

    def predict(self, X):

        if self.poids_ is None:
            raise ValueError("Perceptron non entraîné faire train() avant predict()")

        scores = self.decision_function(X)

        return (scores >= 0).astype(int).reshape(-1)

    def score(self, X, y):

        return accuracy(y, self.predict(X))


class ClassifierPerceptronBiais(Perceptron):
    """Version perceptron avec biais """

    def __init__(self, **kwargs):
        super().__init__(avec_biais=True, **kwargs)


class ClassifierLineaireRandom(Classifier):
    """
    Classifieur linéaire aléatoire (tirage uniforme puis normalisation)
    Prédit 1 si w.x >= 0 sinon 0
    """

    def __init__(self, input_dimension, seed=0):
        self.dimension = int(input_dimension)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        w = rng.uniform(-1, 1, self.dimension)
        norm = np.linalg.norm(w)
        
        self.w = w / norm if norm > 0 else w

    def train(self, desc_set, label_set):
        # Pas d'apprentissage pour ce classifieur
        return self

    def score_lineaire(self, X):

        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return X @ self.w

    def predict(self, X):

        scores = self.score_lineaire(X)
        
        return (scores >= 0).astype(int).reshape(-1)
