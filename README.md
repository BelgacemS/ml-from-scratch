# ML from scratch
Personal project reimplementing core ML building blocks in Python. Everything is written without sklearn for the learning code, relying mainly on numpy/matplotlib.

## Contents
- **Classifiers** (`classifiers/` + `utils.py`)
  - Binary perceptron (bias, shuffle, eps, seed)
  - Multi-class KNN (euclidean / manhattan)
  - One-vs-All wrapper for binary classifiers
  - Decision tree (categorical / numeric) and bagging of trees
- **Clustering** (`clustering/`)
  - k-means (random init, inertia, eps / max_iter stop)
  - HAC (single/complete/average/centroid), merges available
- **Text** (`textproc/`)
  - Unicode preprocessing (cleaning, tokens, optional stopwords)
  - Binary BoW vectorizer
- **Utils** (`utils.py`)
  - Synthetic data (uniform, gaussian, XOR), min-max scaling
  - Metrics (accuracy, precision/recall/F1), entropy/discretization/partition, split, sampling

## Data generation helpers (utils.py)
- **For classification (X, y)**:
  - `genere_dataset_uniform_binaire(n_par_classe, dim, ...)`
  - `genere_dataset_gaussian_binaire(n_par_classe, centre_positif, sigma_positif, centre_negatif, sigma_negatif, ...)`
  - `genere_dataset_xor_total(n_total, var, ...)` or `genere_dataset_xor_binaire(n_par_nuage, var, ...)`
- **For clustering (X only)**:
  - `genere_points_uniform(n, dim, ...)`
  - `genere_points_gaussien(n, dim, ...)`

## Quick setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run
 Project modules live at the repository root:
  - `classifiers/` (perceptron, KNN, arbres, bagging, OAA)
  - `clustering/` (k-means, HAC)
  - `textproc/` (preprocessing Unicode, BoW binaire)
  - `utils.py` (métriques, entropie/discrétisation, jeux synthétiques, min–max, split)


