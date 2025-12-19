import numpy as np
from utils import accuracy

"""Wrapper One-vs-All (OAA) pour passer d'un classifieur binaire au multi-classe"""
class OneVsAll:

    def __init__(self, base_clf_factory):

        self.base_clf_factory = base_clf_factory
        self.classifiers_ = []
        self.classes_ = None

    def train(self, X, y):

        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.classifiers_ = []

        for c in self.classes_:
            
            clf = self.base_clf_factory()
            y_bin = np.where(y == c, 1, 0)
            clf.train(X, y_bin)
            self.classifiers_.append(clf)

        return self

    def _scores(self, clf, X):
        # Utilise decision_function si disponibl sinon fallback sur predict (0/1 ou -1/+1)

        if hasattr(clf, "decision_function"):
            return np.asarray(clf.decision_function(X), dtype=float).reshape(-1)

        preds = np.asarray(clf.predict(X))

        # map -1/+1 -> 0/1 si besoin

        if set(np.unique(preds)).issubset({-1, 1}):
            preds = (preds > 0).astype(float)

        return preds.astype(float)

    def predict(self, X):

        if not self.classifiers_:
            raise ValueError("OneVsAll non entraîné, faire train() avant predict()")

        X = np.asarray(X)

        # empile les scores des classifieurs (nb_samples, nb_classes)

        scores = [self._scores(clf, X) for clf in self.classifiers_]
        scores = np.vstack(scores).T  # shape (n, C)

        # argmax, tie-break sur l'ordre des classes (classes_ est trié par np.unique)
        best_idx = np.argmax(scores, axis=1)
        return np.array([self.classes_[i] for i in best_idx], dtype=self.classes_.dtype)

    def score(self, X, y):
        
        return accuracy(y, self.predict(X))


