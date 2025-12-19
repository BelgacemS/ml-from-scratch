import numpy as np
from classifiers.core import Classifier
from utils import entropie, classe_majoritaire, discretise, partitionne, echantillonLS


class NoeudCategoriel:

    def __init__(self, majoritaire, num_att=-1, nom=""):
        self.attribut = num_att
        self.nom_attribut = nom if nom else f"att_{num_att}"
        self.Les_fils = None
        self.majoritaire = majoritaire
        self.classe = None

    def est_feuille(self):

        return self.Les_fils is None

    def ajoute_fils(self, valeur, fils):

        if self.Les_fils is None:
            self.Les_fils = {}

        self.Les_fils[valeur] = fils

    def ajoute_feuille(self, classe):

        self.classe = classe
        self.Les_fils = None

    def classifie(self, exemple):

        if self.est_feuille():
            return self.classe

        val = exemple[self.attribut]

        if val in self.Les_fils:
            return self.Les_fils[val].classifie(exemple)

        return self.majoritaire

    def compte_feuilles(self):

        if self.est_feuille():
            return 1

        return sum(f.compte_feuilles() for f in self.Les_fils.values())


class NoeudNumerique:

    def __init__(self, num_att=-1, nom=""):

        self.attribut = num_att
        self.nom_attribut = nom if nom else f"att_{num_att}"
        self.seuil = None
        self.Les_fils = None  # dict {'inf': fils_inf, 'sup': fils_sup}
        self.classe = None

    def est_feuille(self):

        return self.Les_fils is None

    def ajoute_fils(self, val_seuil, fils_inf, fils_sup):

        self.seuil = val_seuil
        self.Les_fils = {"inf": fils_inf, "sup": fils_sup}

    def ajoute_feuille(self, classe):

        self.classe = classe
        self.Les_fils = None

    def classifie(self, exemple):

        if self.est_feuille():
            return self.classe

        val = exemple[self.attribut]

        if val <= self.seuil:
            return self.Les_fils["inf"].classifie(exemple)

        return self.Les_fils["sup"].classifie(exemple)

    def compte_feuilles(self):

        if self.est_feuille():
            return 1

        return self.Les_fils["inf"].compte_feuilles() + self.Les_fils["sup"].compte_feuilles()


class NoeudGenerique(NoeudCategoriel):

    """Noeud générique : se comporte comme un catégoriel avec un seuil"""

    def __init__(self, majoritaire, num_att=-1, nom=""):

        super().__init__(majoritaire, num_att, nom)
        self.seuil = None


# --- Construction d'arbres ---


def construit_AD(X, Y, majoritaire, epsilon, LNoms=None):

    """Arbre catégoriel"""

    LNoms = LNoms or []
    H = entropie(Y)

    if H <= epsilon or len(X) == 0:
        noeud = NoeudCategoriel(-1, "Label")
        noeud.ajoute_feuille(classe_majoritaire(Y))
        return noeud

    min_ent = float("inf")
    i_best = -1
    valeurs_best = None

    for i in range(X.shape[1]):
        vals = np.unique(X[:, i])
        Hs = 0.0

        for v in vals:
            labels_v = Y[X[:, i] == v]
            p = len(labels_v) / len(X)
            Hs += p * entropie(labels_v)

        if Hs < min_ent:
            min_ent = Hs
            i_best = i
            valeurs_best = vals

    nom = LNoms[i_best] if LNoms else f"att_{i_best}"
    noeud = NoeudCategoriel(majoritaire, i_best, nom)

    for v in valeurs_best:
        labels_v = Y[X[:, i_best] == v]
        maj_v = classe_majoritaire(labels_v)
        noeud.ajoute_fils(v, construit_AD(X[X[:, i_best] == v], labels_v, maj_v, epsilon, LNoms))
        
    return noeud


def construit_AD_num(X, Y, epsilon, LNoms=None):
    """Arbre pour variables numériques"""

    LNoms = LNoms or []
    (nb_lig, nb_col) = X.shape
    H_classe = entropie(Y)

    if H_classe <= epsilon or nb_lig <= 1:

        noeud = NoeudNumerique(-1, "Label")
        noeud.ajoute_feuille(classe_majoritaire(Y))
        return noeud

    gain_max = 0.0
    i_best = -1
    tuple_best = None
    seuil_best = None


    for i in range(nb_col):
        (seuil, Hs), _ = discretise(X, Y, i)

        if seuil is None:
            continue

        gain = H_classe - Hs

        if gain > gain_max:
            gain_max = gain
            i_best = i
            seuil_best = seuil
            tuple_best = partitionne(X, Y, i, seuil)

    if i_best == -1:

        noeud = NoeudNumerique(-1, "Label")
        noeud.ajoute_feuille(classe_majoritaire(Y))
        return noeud

    nom = LNoms[i_best] if LNoms else f"att_{i_best}"
    noeud = NoeudNumerique(i_best, nom)
    (left_data, left_class), (right_data, right_class) = tuple_best

    noeud.ajoute_fils(
        seuil_best,
        construit_AD_num(left_data, left_class, epsilon, LNoms),
        construit_AD_num(right_data, right_class, epsilon, LNoms),
    )
    return noeud


# --- Classifiers ---


class ClassifierArbreDecision(Classifier):

    def __init__(self, input_dimension, epsilon, LNoms=None):
        self.dimension = int(input_dimension)
        self.epsilon = float(epsilon)
        self.LNoms = LNoms or []
        self.racine = None

    def train(self, desc_set, label_set):

        maj = classe_majoritaire(label_set)
        self.racine = construit_AD(np.asarray(desc_set), np.asarray(label_set), maj, self.epsilon, self.LNoms)

        return self

    def predict(self, X):
        
        X = np.asarray(X)
        return np.array([self.racine.classifie(x) for x in X])

    def number_leaves(self):

        return self.racine.compte_feuilles()


class ClassifierArbreNumerique(Classifier):

    def __init__(self, input_dimension, epsilon, LNoms=None):

        self.dimension = int(input_dimension)
        self.epsilon = float(epsilon)
        self.LNoms = LNoms or []
        self.racine = None

    def train(self, desc_set, label_set):

        self.racine = construit_AD_num(np.asarray(desc_set), np.asarray(label_set), self.epsilon, self.LNoms)
        return self

    def predict(self, X):

        X = np.asarray(X)
        return np.array([self.racine.classifie(x) for x in X])

    def number_leaves(self):

        return self.racine.compte_feuilles()


class ClassifierBaggingTree(Classifier):

    def __init__(self, input_dimensions, B, p, entropy=True, avecRemise=True, seed=0):

        self.dimension = int(input_dimensions)
        self.B = int(B)
        self.p = float(p)
        self.entropy = entropy  # non utilisé, compat
        self.avecRemise = avecRemise
        self.seed = int(seed)
        self.arbres = []

    def train(self, X, Y):

        X = np.asarray(X)
        Y = np.asarray(Y)
        self.arbres = []
        self._mode_labels_ = None  # "01" ou "pm1"

        if self.B <= 0:
            raise ValueError("BaggingTree: B doit être >= 1.")

        if not (0.0 < self.p <= 1.0):
            raise ValueError("BaggingTree: p doit être dans (0,1].")

        if len(X) == 0:
            raise ValueError("BaggingTree: X est vide.")

        valeurs = set(np.unique(Y).tolist())

        if valeurs.issubset({0, 1}):
            self._mode_labels_ = "01"

        elif valeurs.issubset({-1, 1}):
            self._mode_labels_ = "pm1"
            
        else:
            raise ValueError("BaggingTree: labels attendus dans {0,1} ou {-1,+1}.")

        rng = np.random.default_rng(self.seed)

        for b in range(self.B):

            seed_b = rng.integers(0, 1_000_000_000)
            n_boot = max(1, int(self.p * len(X)))
            Xs, Ys = echantillonLS((X, Y), n_boot, self.avecRemise, seed=seed_b)
            arbre = ClassifierArbreNumerique(self.dimension, epsilon=0.0)
            arbre.train(Xs, Ys)

            self.arbres.append(arbre)

        return self

    def _score(self, x):
        if not self.arbres:
            raise ValueError("BaggingTree: non entraîné (arbres vides).")
        preds = np.array([a.predict(np.asarray([x]))[0] for a in self.arbres])

        # Moyenne des votes (on gère les 2 conventions)
        if self._mode_labels_ == "pm1":
            # moyenne dans [-1,1]
            return float(np.mean(preds))

        # mode {0,1} : moyenne dans [0,1]
        return float(np.mean(preds))

    def predict(self, X):

        X = np.asarray(X)
        res = []

        for x in X:
            s = self._score(x)

            if self._mode_labels_ == "pm1":
                res.append(1 if s >= 0 else -1)
            else:
                # labels {0,1} : seuil naturel à 0.5
                res.append(1 if s >= 0.5 else 0)
            
        return np.array(res)


