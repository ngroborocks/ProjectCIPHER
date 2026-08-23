"""Module 9 — classical classifiers (the set the paper's Methods describe)."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from . import config as C


def make(name, n_classes=10):
    sc = StandardScaler()
    if name == "lda":
        return make_pipeline(sc, LDA(solver="lsqr", shrinkage="auto"))
    if name == "lda9+svm":     # the paper's "9 discriminant components -> SVM"
        return make_pipeline(sc, LDA(n_components=min(9, n_classes - 1)), SVC(kernel="rbf", C=1.0, gamma="scale"))
    if name == "svm_linear":
        return make_pipeline(sc, GridSearchCV(SVC(kernel="linear"), {"C": [0.1, 1, 10]}, cv=3))
    if name == "svm_rbf":
        return make_pipeline(sc, GridSearchCV(SVC(kernel="rbf"), {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.001]}, cv=3))
    if name == "rf":
        return make_pipeline(sc, RandomForestClassifier(500, max_features="sqrt", random_state=C.SEED, n_jobs=-1))
    if name == "mlp":
        return make_pipeline(sc, MLPClassifier((128, 64), early_stopping=True, max_iter=500, random_state=C.SEED))
    if name == "logreg":
        return make_pipeline(sc, LogisticRegression(max_iter=3000, C=1.0))
    if name == "ensemble":
        return make_pipeline(sc, VotingClassifier([
            ("lda", LDA(solver="lsqr", shrinkage="auto")),
            ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True)),
            ("rf", RandomForestClassifier(300, random_state=C.SEED, n_jobs=-1))], voting="soft"))
    raise ValueError(name)


MODELS = ["lda", "lda9+svm", "svm_linear", "svm_rbf", "rf", "mlp", "logreg", "ensemble"]
