import abc
from utils import accuracy


class Classifier(abc.ABC):
    """Interface simple pour les classifieurs (train, predict, score)."""

    @abc.abstractmethod
    def train(self, desc_set, label_set):
        """Entraîne le modèle."""
        raise NotImplementedError

    @abc.abstractmethod
    def predict(self, X):
        """Prédit des labels pour X."""
        raise NotImplementedError

    def score(self, X, y):
        """Accuracy par défaut."""
        
        return accuracy(y, self.predict(X))


