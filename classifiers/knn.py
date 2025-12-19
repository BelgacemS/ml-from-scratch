# classifiers/knn.py
import numpy as np
from utils import accuracy
from classifiers.core import Classifier


class KNN(Classifier):

    """k plus proches voisins (multi-classes)"""

    def __init__(
        self,
        k=3,
        distance="manhattan",
        vote="uniforme",
        regle_egalite="plus_petite_classe",
        epsilon=1e-9,
    ):

        self.k = int(k)
        self.distance = distance
        self.vote = vote
        self.regle_egalite = regle_egalite
        self.epsilon = float(epsilon)

        self.X_train_ = None
        self.y_train_ = None

    def train(self, X, y):

        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y).astype(int)
        if len(self.X_train_) != len(self.y_train_):
            raise ValueError("KNN.train: X et y doivent avoir la même longueur.")
        
        return self

    def _calculer_distances(self, x):

        if self.distance == "euclidienne":
            diff = self.X_train_ - x

            return np.sqrt((diff * diff).sum(axis=1))

        elif self.distance == "manhattan":

            return np.abs(self.X_train_ - x).sum(axis=1)
        else:
            raise ValueError("distance doit être 'euclidienne' ou 'manhattan'")

    def _choisir_label(self, labels_voisins, distances_voisins):

        if self.vote == "uniforme":

            valeurs, comptes = np.unique(labels_voisins, return_counts=True)
            max_c = np.max(comptes)
            labels_max = valeurs[comptes == max_c]

            if len(labels_max) == 1:

                return int(labels_max[0])

            # Égalité (tie)
            if self.regle_egalite == "plus_petite_classe":
                return int(np.min(labels_max))

            if self.regle_egalite == "plus_proche_voisin":
                # parmi les classes à égalité on choisit celle dont le voisin le plus proche est le plus proche
                meilleur_label = None
                meilleure_distance = None

                for lab in labels_max:

                    d_min = np.min(distances_voisins[labels_voisins == lab])

                    if (meilleure_distance is None) or (d_min < meilleure_distance) or (
                        d_min == meilleure_distance and lab < meilleur_label
                    ):
                        meilleure_distance = d_min
                        meilleur_label = lab

                return int(meilleur_label)

            raise ValueError("regle_egalite doit être plus_petite_classe ou plus_proche_voisin")

        elif self.vote == "inverse_distance":
            # poids = 1/(d+eps)
            poids = 1.0 / (distances_voisins + self.epsilon)

            # somme des poids par classe
            scores = {}
            for lab, w in zip(labels_voisins, poids):
                scores[lab] = scores.get(lab, 0.0) + float(w)

            # meilleure classe (avec tie-break)
            meilleur_score = max(scores.values())
            labels_max = [lab for lab, sc in scores.items() if sc == meilleur_score]

            if len(labels_max) == 1:
                return int(labels_max[0])

            if self.regle_egalite == "plus_petite_classe":
                return int(min(labels_max))

            if self.regle_egalite == "plus_proche_voisin":
                meilleur_label = None
                meilleure_distance = None

                for lab in labels_max:
                    d_min = np.min(distances_voisins[labels_voisins == lab])

                    if (meilleure_distance is None) or (d_min < meilleure_distance) or (
                        d_min == meilleure_distance and lab < meilleur_label
                    ):
                        meilleure_distance = d_min
                        meilleur_label = lab

                return int(meilleur_label)

            raise ValueError("regle_egalite doit être plus_petite_classe ou plus_proche_voisin")

        else:
            raise ValueError("vote doit être uniforme ou inverse_distance")

    def predict(self, X):

        if self.X_train_ is None:
            raise ValueError("KNN non entraîné, faire train() avant predict()")

        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        predictions = []

        n_train = self.X_train_.shape[0]
        k_utilise = min(self.k, n_train)

        for x in X:

            distances = self._calculer_distances(x)
            idx_voisins = np.argsort(distances)[:k_utilise]

            distances_voisins = distances[idx_voisins]
            labels_voisins = self.y_train_[idx_voisins]

            predictions.append(self._choisir_label(labels_voisins, distances_voisins))

        return np.array(predictions, dtype=int)

    def score(self, X, y):

        return accuracy(y, self.predict(X))


class ClassifierKNN_MC(Classifier):

    """K plus proches voisins multi-classes (distance euclidienne)"""

    def __init__(self, input_dimension, k):

        self.dimension = int(input_dimension)
        self.k = int(k)
        self.train_data = None
        self.labels = None

    def train(self, desc_set, label_set):

        self.train_data = np.asarray(desc_set, dtype=float)
        self.labels = np.asarray(label_set)
        return self

    def _score_point(self, x):

        dists = np.linalg.norm(x - self.train_data, axis=1)
        idx = np.argsort(dists)[: self.k]
        labs = self.labels[idx]
        vals, counts = np.unique(labs, return_counts=True)
        return vals[np.argmax(counts)]

    def predict(self, X):

        X = np.asarray(X, dtype=float)
        return np.array([self._score_point(x) for x in X])


class ClassifierKNN_MC_bin(Classifier):

    """KNN multi-classes avec distance de Manhattan"""

    def __init__(self, input_dimension, k, C=None):

        self.dimension = int(input_dimension)
        self.k = int(k)
        self.C = C  # non utilisé mais gardé pour compat
        self.train_data = None
        self.labels = None

    def train(self, desc_set, label_set):

        self.train_data = np.asarray(desc_set, dtype=float)
        self.labels = np.asarray(label_set)
        
        return self

    def _score_point(self, x):

        dists = np.sum(np.abs(x - self.train_data), axis=1)
        idx = np.argsort(dists)[: self.k]
        labs = self.labels[idx]
        vals, counts = np.unique(labs, return_counts=True)

        return vals[np.argmax(counts)]

    def predict(self, X):

        X = np.asarray(X, dtype=float)
        return np.array([self._score_point(x) for x in X])
